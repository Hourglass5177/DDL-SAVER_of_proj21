"""SAVER OffloadingSpec built on vLLM's supported connector boundary."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any

import torch
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    LoadStoreSpec,
    OffloadingManager,
)
from vllm.v1.kv_offload.cpu.gpu_worker import CpuGpuOffloadingHandlers
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.worker.worker import OffloadingHandler

from ..preemption import create_request_preemption_policy
from .manager import SAVERPrimaryTierOffloadingManager, SAVERTieringOffloadingManager
from .metrics import OffloadMetrics
from .policy import SAVERPolicyCoordinator
from .ssd_tier import SAVERSSDSecondaryTier, ssd_backing_capacity_bytes

logger = logging.getLogger(__name__)


def _create_saver_mmap_region(
    *,
    instance_id: str,
    num_blocks: int,
    rank: int | None,
    kv_bytes_per_block: int,
    cpu_page_size: int,
) -> SharedOffloadRegion:
    """Create SAVER's CPU region without eager tmpfs page population."""
    return SharedOffloadRegion(
        instance_id=instance_id,
        num_blocks=num_blocks,
        rank=rank,
        kv_bytes_per_block=kv_bytes_per_block,
        cpu_page_size=cpu_page_size,
        populate_write=False,
    )


class SAVEROffloadingSpec(CPUOffloadingSpec):
    """CPU primary tier plus SAVER's SSD staging and promotion paths."""

    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT

    def __init__(self, vllm_config, kv_cache_config) -> None:
        super().__init__(vllm_config, kv_cache_config)
        self._manager: OffloadingManager | None = None
        self._scheduler_mmap: SharedOffloadRegion | None = None
        self._worker_handlers: Any | None = None
        self._worker_metrics: OffloadMetrics | None = None
        self.active_kv_streaming = bool(
            self.extra_config.get("active_kv_streaming", False)
        )
        self.active_kv_scratch_blocks = int(
            self.extra_config.get(
                "active_kv_scratch_blocks",
                64 if self.active_kv_streaming else 0,
            )
        )
        self.prefix_closure_mode = str(
            self.extra_config.get("prefix_closure_mode", "off")
        ).lower()
        if self.prefix_closure_mode not in {"off", "shadow", "online"}:
            raise ValueError("prefix_closure_mode must be off, shadow or online")
        self.request_preemption_policy = str(
            self.extra_config.get("request_preemption_policy", "native")
        ).lower()
        if self.active_kv_streaming and self.active_kv_scratch_blocks != 64:
            raise ValueError("active_kv_scratch_blocks must be 64")
        if not self.active_kv_streaming and self.active_kv_scratch_blocks != 0:
            raise ValueError(
                "active_kv_scratch_blocks must be 0 when streaming is disabled"
            )
        if self.num_blocks < 1:
            raise ValueError("cpu_bytes_to_use cannot hold one complete KV block")

        self.ssd_bytes = int(self.extra_config.get("ssd_bytes_to_use", 0))
        self.ssd_root = str(self.extra_config.get("ssd_root", "tmp/saver_offload_ssd"))
        self.ssd_last_copy_admission = bool(
            self.extra_config.get("ssd_last_copy_admission", False)
        )
        self.promotion_destructive_threshold_blocks = int(
            self.extra_config.get("promotion_destructive_threshold_blocks", 0)
        )
        if self.promotion_destructive_threshold_blocks < 0:
            raise ValueError(
                "promotion_destructive_threshold_blocks cannot be negative"
            )
        if self.ssd_bytes < 0:
            raise ValueError("ssd_bytes_to_use cannot be negative")
        if self.eviction_policy != "lru":
            raise ValueError("eviction_policy must be lru")
        self.policy_mode = str(
            self.extra_config.get("policy_mode", "chain")
        ).lower()
        configured_regret2_experts = self.extra_config.get("regret2_experts")
        self.regret2_experts = (
            None
            if configured_regret2_experts is None
            else tuple(configured_regret2_experts)
        )
        self.regret2_selection_semantics = str(
            self.extra_config.get("regret2_selection_semantics", "v2")
        ).lower()
        self.regret2_loss_semantics = str(
            self.extra_config.get(
                "regret2_loss_semantics", "recovery_cost_v2"
            )
        ).lower()
        if self.regret2_loss_semantics not in {
            "recovery_cost_v2",
            "physical_hit_cost_v3",
            "continuous_prefix_v1",
        }:
            raise ValueError(
                "regret2_loss_semantics must be recovery_cost_v2, "
                "physical_hit_cost_v3 or continuous_prefix_v1"
            )
        if (
            self.regret2_loss_semantics == "physical_hit_cost_v3"
            and self.regret2_selection_semantics != "v2"
        ):
            raise ValueError(
                "physical_hit_cost_v3 requires regret2_selection_semantics=v2"
            )
        raw_third_expert_prior = self.extra_config.get(
            "regret2_third_expert_prior", 0.0
        )
        if isinstance(raw_third_expert_prior, bool) or not isinstance(
            raw_third_expert_prior, (int, float)
        ):
            raise TypeError("regret2_third_expert_prior must be numeric")
        self.regret2_third_expert_prior = float(raw_third_expert_prior)
        if (
            not math.isfinite(self.regret2_third_expert_prior)
            or not 0.0 <= self.regret2_third_expert_prior <= 8.0
        ):
            raise ValueError("regret2_third_expert_prior must be in [0, 8]")
        self.regret2_hot_path_profiling = bool(
            self.extra_config.get("regret2_hot_path_profiling", False)
        )
        legacy_shadow = bool(
            self.extra_config.get("expected_recovery_shadow", False)
        )
        configured_recovery_mode = self.extra_config.get(
            "expected_recovery_mode"
        )
        self.expected_recovery_mode = str(
            configured_recovery_mode
            if configured_recovery_mode is not None
            else "shadow" if legacy_shadow else "off"
        ).lower()
        if self.expected_recovery_mode not in {
            "off",
            "shadow",
            "plan_only",
            "online",
            "direct",
        }:
            raise ValueError(
                "expected_recovery_mode must be off, shadow, plan_only, online or direct"
            )
        configured_direct_tiers = self.extra_config.get(
            "expected_recovery_direct_tiers", ()
        )
        if configured_direct_tiers is None:
            configured_direct_tiers = ()
        if isinstance(configured_direct_tiers, str):
            raise TypeError("expected_recovery_direct_tiers must be a sequence")
        self.expected_recovery_direct_tiers = frozenset(
            str(tier).lower() for tier in configured_direct_tiers
        )
        invalid_direct_tiers = self.expected_recovery_direct_tiers.difference(
            {"gpu", "cpu", "ssd"}
        )
        if invalid_direct_tiers:
            raise ValueError(
                "expected_recovery_direct_tiers must contain only gpu, cpu or ssd"
            )
        if (
            self.expected_recovery_direct_tiers
            and self.expected_recovery_mode != "direct"
        ):
            raise ValueError(
                "expected_recovery_direct_tiers requires expected_recovery_mode=direct"
            )
        self.expected_recovery_direct_pareto = bool(
            self.extra_config.get("expected_recovery_direct_pareto", False)
        )
        if (
            self.expected_recovery_direct_pareto
            and self.expected_recovery_mode != "direct"
        ):
            raise ValueError(
                "expected_recovery_direct_pareto requires "
                "expected_recovery_mode=direct"
            )
        if (
            self.expected_recovery_direct_pareto
            and "gpu" in self.expected_recovery_direct_tiers
        ):
            raise ValueError(
                "expected_recovery_direct_pareto does not support an explicit "
                "gpu direct tier"
            )
        if (
            configured_recovery_mode is not None
            and legacy_shadow
            and self.expected_recovery_mode != "shadow"
        ):
            raise ValueError(
                "expected_recovery_shadow conflicts with expected_recovery_mode"
            )
        if self.expected_recovery_mode in {"plan_only", "online", "direct"} and (
            self.policy_mode != "regret2"
            or self.regret2_selection_semantics != "v2"
        ):
            raise ValueError(
                "expected recovery active modes require regret2 v2"
            )
        self.expected_recovery_shadow = self.expected_recovery_mode == "shadow"
        raw_online_risk_budget = self.extra_config.get(
            "expected_recovery_online_risk_budget", 0.0
        )
        if isinstance(raw_online_risk_budget, bool) or not isinstance(
            raw_online_risk_budget, (int, float)
        ):
            raise TypeError(
                "expected_recovery_online_risk_budget must be numeric"
            )
        self.expected_recovery_online_risk_budget = float(
            raw_online_risk_budget
        )
        if (
            not math.isfinite(self.expected_recovery_online_risk_budget)
            or not 0.0 <= self.expected_recovery_online_risk_budget <= 0.25
        ):
            raise ValueError(
                "expected_recovery_online_risk_budget must be in [0, 0.25]"
            )
        if (
            self.expected_recovery_online_risk_budget != 0.0
            and self.expected_recovery_mode != "online"
        ):
            raise ValueError(
                "expected_recovery_online_risk_budget requires "
                "expected_recovery_mode=online"
            )
        self.expected_recovery_online_planner = str(
            self.extra_config.get("expected_recovery_online_planner", "exact")
        ).lower()
        if self.expected_recovery_online_planner not in {"exact", "greedy"}:
            raise ValueError(
                "expected_recovery_online_planner must be exact or greedy"
            )
        if (
            self.expected_recovery_online_planner != "exact"
            and self.expected_recovery_online_risk_budget <= 0.0
        ):
            raise ValueError(
                "expected_recovery_online_planner=greedy requires a positive "
                "expected_recovery_online_risk_budget"
            )
        if self.policy_mode not in {"chain", "lru", "regret2"}:
            raise ValueError("policy_mode must be chain, lru or regret2")
        self.promotion_max_owners = int(
            self.extra_config.get("promotion_max_owners", 2)
        )
        if self.promotion_max_owners <= 0:
            raise ValueError("promotion_max_owners must be positive")
        self.promotion_stall_timeout_s = float(
            self.extra_config.get("promotion_stall_timeout_s", 30.0)
        )
        if self.promotion_stall_timeout_s <= 0:
            raise ValueError("promotion_stall_timeout_s must be positive")
        self.ssd_backing_mode = str(
            self.extra_config.get("ssd_backing_mode", "deferred")
        ).lower()
        if self.ssd_backing_mode not in {"eager", "deferred"}:
            raise ValueError("ssd_backing_mode must be eager or deferred")
        self.ssd_backing_high_watermark = float(
            self.extra_config.get("ssd_backing_high_watermark", 0.80)
        )
        self.ssd_backing_low_watermark = float(
            self.extra_config.get("ssd_backing_low_watermark", 0.70)
        )
        if not (
            0.0
            <= self.ssd_backing_low_watermark
            < self.ssd_backing_high_watermark
            <= 1.0
        ):
            raise ValueError("SSD backing watermarks must satisfy 0 <= low < high <= 1")
        self.ssd_backing_reserve_ratio = float(
            self.extra_config.get("ssd_backing_reserve_ratio", 0.05)
        )
        if not 0.0 < self.ssd_backing_reserve_ratio <= 1.0:
            raise ValueError("ssd_backing_reserve_ratio must satisfy 0 < ratio <= 1")
        cpu_capacity_bytes = self.num_blocks * self.kv_bytes_per_offloaded_block
        default_step_bytes = min(64 * 1024**2, max(1, cpu_capacity_bytes // 10))
        self.ssd_backing_step_bytes = int(
            self.extra_config.get("ssd_backing_step_bytes", default_step_bytes)
        )
        self.ssd_backing_retry_limit = int(
            self.extra_config.get("ssd_backing_retry_limit", 2)
        )
        if self.ssd_backing_step_bytes <= 0 or self.ssd_backing_retry_limit <= 0:
            raise ValueError("SSD backing step bytes and retry limit must be positive")
        default_admission_mode = (
            "all"
            if self.ssd_backing_mode == "eager"
            else "adaptive"
        )
        self.store_admission_mode = str(
            self.extra_config.get("store_admission_mode", default_admission_mode)
        ).lower()
        if self.store_admission_mode not in {"adaptive", "all"}:
            raise ValueError("store_admission_mode must be adaptive or all")
        raw_store_probation_tokens = self.extra_config.get(
            "store_probation_tokens"
        )
        if isinstance(raw_store_probation_tokens, bool):
            raise TypeError("store_probation_tokens must be an integer")
        self.store_probation_requested_tokens = (
            None
            if raw_store_probation_tokens is None
            else int(raw_store_probation_tokens)
        )
        if (
            self.store_probation_requested_tokens is not None
            and self.store_probation_requested_tokens <= 0
        ):
            raise ValueError("store_probation_tokens must be positive")
        self.store_probation_default_blocks = (
            64
            if (
                self.store_admission_mode == "adaptive"
                and self.ssd_backing_mode == "deferred"
            )
            else 16
        )
        self.store_probation_default_tokens = (
            self.hash_block_size * self.store_probation_default_blocks
        )
        resolved_store_probation_tokens = (
            self.store_probation_default_tokens
            if self.store_probation_requested_tokens is None
            else self.store_probation_requested_tokens
        )
        self.store_probation_tokens = max(
            self.hash_block_size,
            resolved_store_probation_tokens,
        )
        self.store_probation_effective_tokens = self.store_probation_tokens
        self.store_probation_requested_blocks = (
            None
            if self.store_probation_requested_tokens is None
            else (
                self.store_probation_requested_tokens + self.hash_block_size - 1
            )
            // self.hash_block_size
        )
        self.store_probation_effective_blocks = (
            self.store_probation_tokens + self.hash_block_size - 1
        ) // self.hash_block_size
        self.store_probation_default_mode = (
            "performance"
            if self.store_probation_default_blocks == 64
            else "legacy"
        )
        raw_frontier_growth_factor = self.extra_config.get(
            "store_frontier_growth_factor"
        )
        if raw_frontier_growth_factor is None:
            raw_frontier_growth_factor = (
                4
                if (
                    self.store_admission_mode == "adaptive"
                    and self.ssd_backing_mode == "deferred"
                )
                else 1
        )
        if isinstance(raw_frontier_growth_factor, bool):
            raise TypeError("store_frontier_growth_factor must be an integer")
        self.store_frontier_growth_factor = int(raw_frontier_growth_factor)
        if self.store_frontier_growth_factor <= 0:
            raise ValueError("store_frontier_growth_factor must be positive")
        self.store_frontier_mode = (
            "all"
            if self.store_admission_mode == "all"
            else (
                "linear"
                if self.store_frontier_growth_factor == 1
                else "geometric"
            )
        )
        configured_frontier_mode = self.extra_config.get("store_frontier_mode")
        if (
            configured_frontier_mode is not None
            and str(configured_frontier_mode).lower() != self.store_frontier_mode
        ):
            raise ValueError(
                "store_frontier_mode disagrees with admission mode or growth factor"
            )
        self.ssd_backing_max_active_requests = int(
            self.extra_config.get("ssd_backing_max_active_requests", 0)
        )
        self.ssd_backing_max_inflight_jobs = int(
            self.extra_config.get("ssd_backing_max_inflight_jobs", 1)
        )
        if self.ssd_backing_max_active_requests < 0:
            raise ValueError("ssd_backing_max_active_requests cannot be negative")
        if self.ssd_backing_max_inflight_jobs <= 0:
            raise ValueError("ssd_backing_max_inflight_jobs must be positive")

    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager

        mmap_region = _create_saver_mmap_region(
            instance_id=self.vllm_config.instance_id,
            num_blocks=self.num_blocks,
            rank=None,
            kv_bytes_per_block=self.kv_bytes_per_offloaded_block,
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        self._scheduler_mmap = mmap_region
        kv_events = self.vllm_config.kv_events_config
        enable_events = bool(kv_events is not None and kv_events.enable_kv_cache_events)
        metrics_dir = str(
            self.extra_config.get("metrics_dir", "tmp/saver_offload_metrics")
        )
        metrics_run_id = str(self.extra_config.get("metrics_run_id", "unscoped"))
        policy_metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
        )
        coordinator = SAVERPolicyCoordinator(
            block_tokens=self.hash_block_size,
            policy_mode=self.policy_mode,
            metrics=policy_metrics,
            ssd_enabled=bool(self.ssd_bytes),
            backing_mode=self.ssd_backing_mode,
            backing_retry_limit=self.ssd_backing_retry_limit,
            store_admission_mode=self.store_admission_mode,
            store_probation_tokens=self.store_probation_tokens,
            store_frontier_growth_factor=self.store_frontier_growth_factor,
            expected_kv_groups=len(self.kv_cache_config.kv_cache_groups),
            regret2_selection_semantics=self.regret2_selection_semantics,
            regret2_loss_semantics=self.regret2_loss_semantics,
            regret2_third_expert_prior=self.regret2_third_expert_prior,
            regret2_experts=self.regret2_experts,
            regret2_hot_path_profiling=self.regret2_hot_path_profiling,
            expected_recovery_mode=self.expected_recovery_mode,
            expected_recovery_shadow=self.expected_recovery_shadow,
            expected_recovery_direct_tiers=(
                self.expected_recovery_direct_tiers
            ),
            expected_recovery_direct_pareto=(
                self.expected_recovery_direct_pareto
            ),
            expected_recovery_online_risk_budget=(
                self.expected_recovery_online_risk_budget
            ),
            expected_recovery_online_planner=(
                self.expected_recovery_online_planner
            ),
            prefix_closure_mode=self.prefix_closure_mode,
            logical_group_bytes=(
                self.kv_bytes_per_offloaded_block
                * len(self.kv_cache_config.kv_cache_groups)
            ),
        )
        primary = SAVERPrimaryTierOffloadingManager(
            num_blocks=self.num_blocks,
            enable_events=enable_events,
            mmap_region=mmap_region,
            hash_block_size=self.hash_block_size,
            policy_mode=self.policy_mode,
            admission_enabled=bool(self.extra_config.get("admission_enabled", True)),
            metrics_dir=metrics_dir,
            metrics_run_id=metrics_run_id,
            coordinator=coordinator,
        )
        last_copy_enabled = bool(self.ssd_last_copy_admission)
        secondary = []
        if self.ssd_bytes:
            secondary.append(
                SAVERSSDSecondaryTier(
                    self,
                    primary.get_kv_memoryview(),
                    root_dir=self.ssd_root,
                    capacity_bytes=ssd_backing_capacity_bytes(
                        self.ssd_bytes,
                        self.kv_bytes_per_offloaded_block,
                    ),
                    n_read_threads=int(self.extra_config.get("ssd_read_threads", 0)),
                    n_write_threads=int(self.extra_config.get("ssd_write_threads", 0)),
                    max_pending_jobs=(
                        int(self.extra_config["ssd_max_pending_jobs"])
                        if "ssd_max_pending_jobs" in self.extra_config
                        else None
                    ),
                    max_pending_read_jobs=(
                        int(self.extra_config["ssd_max_pending_read_jobs"])
                        if "ssd_max_pending_read_jobs" in self.extra_config
                        else None
                    ),
                    max_pending_write_jobs=(
                        int(self.extra_config["ssd_max_pending_write_jobs"])
                        if "ssd_max_pending_write_jobs" in self.extra_config
                        else None
                    ),
                    max_pending_write_bytes=(
                        int(self.extra_config["ssd_max_pending_write_bytes"])
                        if "ssd_max_pending_write_bytes" in self.extra_config
                        else None
                    ),
                    last_copy_admission_enabled=last_copy_enabled,
                    coordinator=coordinator,
                )
            )
            coordinator.update_ssd_stats(secondary[-1].stats())
        self._manager = SAVERTieringOffloadingManager(
            primary_tier=primary,
            secondary_tiers=secondary,
            enable_events=enable_events,
            metrics_dir=metrics_dir,
            metrics_run_id=metrics_run_id,
            hash_block_size=self.hash_block_size,
            promotion_stall_timeout_s=self.promotion_stall_timeout_s,
            promotion_max_owners=self.promotion_max_owners,
            backing_mode=self.ssd_backing_mode,
            backing_high_watermark=self.ssd_backing_high_watermark,
            backing_low_watermark=self.ssd_backing_low_watermark,
            backing_reserve_ratio=self.ssd_backing_reserve_ratio,
            backing_step_bytes=self.ssd_backing_step_bytes,
            backing_block_bytes=self.kv_bytes_per_offloaded_block,
            backing_max_active_requests=self.ssd_backing_max_active_requests,
            backing_max_inflight_jobs=self.ssd_backing_max_inflight_jobs,
            ssd_last_copy_admission_enabled=last_copy_enabled,
            promotion_destructive_threshold_blocks=(
                self.promotion_destructive_threshold_blocks
            ),
            coordinator=coordinator,
            request_preemption_policy=create_request_preemption_policy(
                self.request_preemption_policy
            ),
        )
        logger.info(
            "SAVER offloading manager: cpu_blocks=%d, ssd_bytes=%d, "
            "store_admission=%s, store_frontier=%s, "
            "store_growth_factor=%d, store_probation_requested_tokens=%s, "
            "store_probation_requested_blocks=%s, "
            "store_probation_effective_tokens=%d, "
            "store_probation_effective_blocks=%d, "
            "store_probation_default_tokens=%d, "
            "store_probation_default_blocks=%d, store_probation_default_mode=%s",
            self.num_blocks,
            self.ssd_bytes,
            self.store_admission_mode,
            self.store_frontier_mode,
            self.store_frontier_growth_factor,
            self.store_probation_requested_tokens,
            self.store_probation_requested_blocks,
            self.store_probation_effective_tokens,
            self.store_probation_effective_blocks,
            self.store_probation_default_tokens,
            self.store_probation_default_blocks,
            self.store_probation_default_mode,
        )
        return self._manager

    def create_handlers(self, kv_caches: CanonicalKVCaches) -> CpuGpuOffloadingHandlers:
        rank = torch.accelerator.current_device_index()
        world_size = int(self.vllm_config.parallel_config.world_size)
        self._worker_metrics = OffloadMetrics(
            str(self.extra_config.get("metrics_dir", "tmp/saver_offload_metrics")),
            str(self.extra_config.get("metrics_run_id", "unscoped")),
            f"worker-r{rank}",
            process_role="worker",
            process_rank=rank,
            process_world_size=world_size,
        )
        mmap_region = _create_saver_mmap_region(
            instance_id=self.vllm_config.instance_id,
            num_blocks=self.num_blocks,
            rank=rank,
            kv_bytes_per_block=self.kv_bytes_per_offloaded_block,
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        return CpuGpuOffloadingHandlers(
            kv_caches=kv_caches,
            block_size_factor=self.block_size_factor,
            num_cpu_blocks=self.num_blocks,
            mmap_region=mmap_region,
        )

    def get_handlers(
        self, kv_caches: CanonicalKVCaches
    ) -> Iterator[tuple[type[LoadStoreSpec], type[LoadStoreSpec], OffloadingHandler]]:
        if self._worker_handlers is None:
            self._worker_handlers = self.create_handlers(kv_caches)
        handlers = self._worker_handlers
        from vllm.v1.kv_offload.base import GPULoadStoreSpec
        from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

        yield GPULoadStoreSpec, CPULoadStoreSpec, handlers.gpu_to_cpu_handler
        yield CPULoadStoreSpec, GPULoadStoreSpec, handlers.cpu_to_gpu_handler
