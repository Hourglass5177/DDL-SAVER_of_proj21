"""SAVER OffloadingSpec built on vLLM's supported connector boundary."""

from __future__ import annotations

import importlib.metadata
import hashlib
import json
import logging
import os
import platform
from typing import Any, Iterator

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

from .ssd_tier import SAVERSSDSecondaryTier, SSDFaultInjector
from .manager import SAVERPrimaryTierOffloadingManager
from .manager import SAVERTieringOffloadingManager
from .metrics import OffloadMetrics
from .policy import SAVERPolicyCoordinator, _validate_ghost_clock_config

logger = logging.getLogger(__name__)


_ALLOWED_EXTRA_CONFIG = {
    "spec_name",
    "spec_module_path",
    "cpu_bytes_to_use",
    "ssd_bytes_to_use",
    "ssd_root",
    "ssd_persistence_mode",
    "eviction_policy",
    "offload_prompt_only",
    "block_size",
    "mlt_mode",
    "native_cpu_ops",
    "mlt_staging_pool_bytes",
    "ssd_read_threads",
    "ssd_write_threads",
    "ssd_max_pending_jobs",
    "ssd_max_pending_read_jobs",
    "ssd_max_pending_read_bytes",
    "ssd_max_pending_write_jobs",
    "ssd_max_pending_write_bytes",
    "ssd_io_stripe_bytes",
    "ssd_backing_mode",
    "ssd_backing_high_watermark",
    "ssd_backing_low_watermark",
    "ssd_backing_reserve_ratio",
    "ssd_backing_step_bytes",
    "ssd_backing_retry_limit",
    "ssd_backing_max_active_requests",
    "ssd_backing_max_inflight_jobs",
    "store_admission_mode",
    "store_probation_tokens",
    "store_frontier_growth_factor",
    "store_frontier_mode",
    "promotion_stall_timeout_s",
    "promotion_queue_hard_timeout_s",
    "promotion_queue_safety_factor",
    "promotion_max_waiters",
    "promotion_max_owners",
    "promotion_reserve_ratio",
    "metrics_dir",
    "metrics_run_id",
    "metrics_mode",
    "policy_mode",
    "ghost_clock_mode",
    "ghost_clock_ab",
    "admission_enabled",
    "model_fingerprint",
    "ssd_fault_mode",
    "diagnostic_gate_mode",
    "diagnostic_probe_nonce",
    "diagnostic_pair_nonce",
    "diagnostic_pair_index",
    "diagnostic_expected_gpu_local_tokens",
    "capacity_run_nonce",
    "diagnostic_force_ssd_backing",
}


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _validate_persistence_config(
    mode: str, python_hash_seed: str | None
) -> tuple[str, str]:
    normalized = str(mode).lower()
    if normalized not in {"run", "restart"}:
        raise ValueError("ssd_persistence_mode must be run or restart")
    if normalized == "restart" and (
        not python_hash_seed or python_hash_seed.lower() == "random"
    ):
        raise ValueError(
            "restart-persistent SSD requires a stable PYTHONHASHSEED before "
            "the vLLM process starts"
        )
    return normalized, python_hash_seed or "random-process"


def _validate_promotion_queue_config(
    hard_timeout_s: float,
    safety_factor: float,
    max_waiters: int,
) -> tuple[float, float, int]:
    """Validate the bounded fail-open queue separately from I/O watchdogs."""
    hard_timeout_s = float(hard_timeout_s)
    safety_factor = float(safety_factor)
    max_waiters = int(max_waiters)
    if hard_timeout_s <= 0.0:
        raise ValueError("promotion_queue_hard_timeout_s must be positive")
    if safety_factor <= 0.0:
        raise ValueError("promotion_queue_safety_factor must be positive")
    if max_waiters <= 0:
        raise ValueError("promotion_max_waiters must be positive")
    return hard_timeout_s, safety_factor, max_waiters


def _validate_diagnostic_force_ssd_backing(
    enabled: Any,
    *,
    diagnostic_gate_mode: Any,
    persistence_mode: str,
    backing_mode: str,
    store_admission_mode: str,
    metrics_mode: Any,
    ssd_bytes: int,
) -> bool:
    """Allow forced backing only for the isolated capacity qualification path."""
    if not isinstance(enabled, bool):
        raise ValueError("diagnostic_force_ssd_backing must be boolean")
    if not enabled:
        return False
    valid = (
        diagnostic_gate_mode == "capacity-boundary-v1"
        and persistence_mode == "run"
        and backing_mode == "eager"
        and store_admission_mode == "all"
        and metrics_mode == "diagnostic"
        and ssd_bytes > 0
    )
    if not valid:
        raise ValueError(
            "diagnostic_force_ssd_backing requires capacity-boundary-v1, "
            "run persistence, eager backing, all admission, diagnostic "
            "metrics, and positive SSD capacity"
        )
    return True


class SAVEROffloadingSpec(CPUOffloadingSpec):
    """CPU primary tier plus SAVER's persistent SSD and MLT handlers."""

    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT

    def __init__(self, vllm_config, kv_cache_config) -> None:
        super().__init__(vllm_config, kv_cache_config)
        unknown = set(self.extra_config) - _ALLOWED_EXTRA_CONFIG
        if unknown:
            raise ValueError(f"Unknown SAVER offloading config fields: {sorted(unknown)}")

        self._manager: OffloadingManager | None = None
        self._scheduler_mmap: SharedOffloadRegion | None = None
        self._worker_handlers: Any | None = None
        self.mlt_mode = str(self.extra_config.get("mlt_mode", "auto")).lower()
        if self.mlt_mode not in {"auto", "on", "off"}:
            raise ValueError("mlt_mode must be one of: auto, on, off")
        if self.num_blocks < 1:
            raise ValueError("cpu_bytes_to_use cannot hold one complete KV block")

        self.ssd_bytes = int(self.extra_config.get("ssd_bytes_to_use", 0))
        self.ssd_root = str(self.extra_config.get("ssd_root", "tmp/saver_offload_ssd"))
        self.ssd_persistence_mode, self.python_hash_seed = (
            _validate_persistence_config(
                str(self.extra_config.get("ssd_persistence_mode", "run")),
                os.environ.get("PYTHONHASHSEED"),
            )
        )
        if self.ssd_bytes < 0:
            raise ValueError("ssd_bytes_to_use cannot be negative")
        if self.eviction_policy not in {"lru", "arc"}:
            raise ValueError("eviction_policy must be lru or arc")
        self.policy_mode = str(
            self.extra_config.get("policy_mode", "saver")
        ).lower()
        if self.policy_mode == "ghost-pace":
            self.policy_mode = "pace"
        if self.policy_mode not in {"saver", "pace", "chain", "lru", "arc"}:
            raise ValueError(
                "policy_mode must be saver, pace, chain, lru, or arc"
            )
        self.metrics_mode = str(
            self.extra_config.get("metrics_mode", "diagnostic")
        ).lower()
        self.ghost_clock_mode = _validate_ghost_clock_config(
            self.extra_config.get("ghost_clock_mode", "scheduler"),
            policy_mode=self.policy_mode,
            metrics_mode=self.metrics_mode,
            ghost_clock_ab=self.extra_config.get("ghost_clock_ab", False),
        )
        self.ghost_clock_ab = self.extra_config.get("ghost_clock_ab", False)
        self.promotion_stall_timeout_s = float(
            self.extra_config.get("promotion_stall_timeout_s", 30.0)
        )
        if self.promotion_stall_timeout_s <= 0:
            raise ValueError("promotion_stall_timeout_s must be positive")
        (
            self.promotion_queue_hard_timeout_s,
            self.promotion_queue_safety_factor,
            self.promotion_max_waiters,
        ) = _validate_promotion_queue_config(
            self.extra_config.get("promotion_queue_hard_timeout_s", 1.0),
            self.extra_config.get("promotion_queue_safety_factor", 2.0),
            self.extra_config.get("promotion_max_waiters", 64),
        )
        self.promotion_max_owners = int(
            self.extra_config.get("promotion_max_owners", 2)
        )
        self.promotion_reserve_ratio = float(
            self.extra_config.get("promotion_reserve_ratio", 1.0)
        )
        if self.promotion_max_owners <= 0:
            raise ValueError("promotion_max_owners must be positive")
        if not 0.0 < self.promotion_reserve_ratio <= 1.0:
            raise ValueError(
                "promotion_reserve_ratio must satisfy 0 < ratio <= 1"
            )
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
        if self.ssd_backing_mode == "deferred" and self.policy_mode == "arc":
            raise ValueError(
                "deferred SSD backing requires saver or lru policy ownership"
            )
        default_admission_mode = (
            "all"
            if self.ssd_persistence_mode == "restart"
            or self.ssd_backing_mode == "eager"
            else "adaptive"
        )
        self.store_admission_mode = str(
            self.extra_config.get("store_admission_mode", default_admission_mode)
        ).lower()
        if self.store_admission_mode not in {"adaptive", "all"}:
            raise ValueError("store_admission_mode must be adaptive or all")
        self.diagnostic_force_ssd_backing = _validate_diagnostic_force_ssd_backing(
            self.extra_config.get("diagnostic_force_ssd_backing", False),
            diagnostic_gate_mode=self.extra_config.get("diagnostic_gate_mode"),
            persistence_mode=self.ssd_persistence_mode,
            backing_mode=self.ssd_backing_mode,
            store_admission_mode=self.store_admission_mode,
            metrics_mode=str(self.extra_config.get("metrics_mode", "diagnostic")),
            ssd_bytes=self.ssd_bytes,
        )
        raw_store_probation_tokens = self.extra_config.get(
            "store_probation_tokens"
        )
        if isinstance(raw_store_probation_tokens, bool):
            raise ValueError("store_probation_tokens must be positive")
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
                self.ssd_persistence_mode == "run"
                and self.store_admission_mode == "adaptive"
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
                    self.ssd_persistence_mode == "run"
                    and self.store_admission_mode == "adaptive"
                    and self.ssd_backing_mode == "deferred"
                )
                else 1
            )
        if isinstance(raw_frontier_growth_factor, bool):
            raise ValueError("store_frontier_growth_factor must be positive")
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

    def _namespace(self) -> dict[str, object]:
        model = self.vllm_config.model_config
        parallel = self.vllm_config.parallel_config
        cache = self.vllm_config.cache_config
        groups = [
            {
                "block_size": int(group.kv_cache_spec.block_size),
                "layers": list(group.layer_names),
                "spec": type(group.kv_cache_spec).__name__,
            }
            for group in self.kv_cache_config.kv_cache_groups
        ]
        hf_config = getattr(model, "hf_config", None)
        resolved_commit = getattr(hf_config, "_commit_hash", None)
        try:
            config_data = hf_config.to_dict() if hf_config is not None else {}
            config_digest = hashlib.sha256(
                json.dumps(config_data, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
        except (TypeError, ValueError, AttributeError):
            config_digest = "unavailable"
        return {
            "model": str(model.model),
            "model_revision": str(getattr(model, "revision", None) or "default"),
            "model_resolved_commit": str(resolved_commit or "unavailable"),
            "model_config_sha256": config_digest,
            "model_fingerprint": str(
                self.extra_config.get("model_fingerprint", "automatic")
            ),
            "tokenizer": str(getattr(model, "tokenizer", None) or model.model),
            "tokenizer_revision": str(
                getattr(model, "tokenizer_revision", None) or "default"
            ),
            "dtype": str(getattr(cache, "cache_dtype", "auto")),
            "prefix_caching_hash_algo": str(
                getattr(cache, "prefix_caching_hash_algo", "unknown")
            ),
            "python_hash_seed": self.python_hash_seed,
            "ssd_persistence_mode": self.ssd_persistence_mode,
            "rope_scaling": getattr(model, "rope_scaling", None),
            "hash_block_size": int(self.hash_block_size),
            "block_size_factor": int(self.block_size_factor),
            "kv_groups": groups,
            "tp": int(parallel.tensor_parallel_size),
            "pp": int(parallel.pipeline_parallel_size),
            "dcp": int(parallel.decode_context_parallel_size),
            "pcp": int(parallel.prefill_context_parallel_size),
            "world_size": int(parallel.world_size),
            "row_bytes": int(self.kv_bytes_per_offloaded_block),
            "representation": "vllm-canonical-v1",
            "vllm": _package_version("vllm"),
            "lmcache": _package_version("lmcache"),
        }

    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager

        mmap_region = SharedOffloadRegion(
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
        metrics_mode = self.metrics_mode
        policy_metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
            mode=metrics_mode,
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
            diagnostic_force_ssd_backing=self.diagnostic_force_ssd_backing,
            metrics_mode=metrics_mode,
            ghost_clock_mode=self.ghost_clock_mode,
            ghost_clock_ab=self.ghost_clock_ab,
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
            metrics_mode=metrics_mode,
            coordinator=coordinator,
        )
        secondary = []
        if self.ssd_bytes:
            secondary.append(
                SAVERSSDSecondaryTier(
                    self,
                    primary.get_kv_memoryview(),
                    root_dir=self.ssd_root,
                    capacity_bytes=self.ssd_bytes,
                    namespace=self._namespace(),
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
                    persistence_mode=self.ssd_persistence_mode,
                    coordinator=coordinator,
                    fault_injector=SSDFaultInjector(
                        str(self.extra_config.get("ssd_fault_mode", "none"))
                    ),
                )
            )
            coordinator.update_ssd_stats(secondary[-1].stats())
        self._manager = SAVERTieringOffloadingManager(
            primary_tier=primary,
            secondary_tiers=secondary,
            enable_events=enable_events,
            metrics_dir=metrics_dir,
            metrics_run_id=metrics_run_id,
            metrics_mode=metrics_mode,
            hash_block_size=self.hash_block_size,
            promotion_stall_timeout_s=self.promotion_stall_timeout_s,
            promotion_queue_hard_timeout_s=self.promotion_queue_hard_timeout_s,
            promotion_queue_safety_factor=self.promotion_queue_safety_factor,
            promotion_max_waiters=self.promotion_max_waiters,
            promotion_max_owners=self.promotion_max_owners,
            promotion_reserve_ratio=self.promotion_reserve_ratio,
            promotion_partial_enabled=(
                len(self.kv_cache_config.kv_cache_groups) == 1
                and self.block_size_factor == 1
            ),
            backing_mode=self.ssd_backing_mode,
            backing_high_watermark=self.ssd_backing_high_watermark,
            backing_low_watermark=self.ssd_backing_low_watermark,
            backing_reserve_ratio=self.ssd_backing_reserve_ratio,
            backing_step_bytes=self.ssd_backing_step_bytes,
            backing_block_bytes=self.kv_bytes_per_offloaded_block,
            backing_max_active_requests=self.ssd_backing_max_active_requests,
            backing_max_inflight_jobs=self.ssd_backing_max_inflight_jobs,
            coordinator=coordinator,
        )
        logger.info(
            "SAVER offloading manager: cpu_blocks=%d, ssd_bytes=%d, "
            "mlt_mode=%s, store_admission=%s, store_frontier=%s, "
            "store_growth_factor=%d, store_probation_requested_tokens=%s, "
            "store_probation_requested_blocks=%s, "
            "store_probation_effective_tokens=%d, "
            "store_probation_effective_blocks=%d, "
            "store_probation_default_tokens=%d, "
            "store_probation_default_blocks=%d, store_probation_default_mode=%s",
            self.num_blocks,
            self.ssd_bytes,
            self.mlt_mode,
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
        mmap_region = SharedOffloadRegion(
            instance_id=self.vllm_config.instance_id,
            num_blocks=self.num_blocks,
            rank=rank,
            kv_bytes_per_block=self.kv_bytes_per_offloaded_block,
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        native = CpuGpuOffloadingHandlers(
            kv_caches=kv_caches,
            block_size_factor=self.block_size_factor,
            num_cpu_blocks=self.num_blocks,
            mmap_region=mmap_region,
        )
        if self.mlt_mode == "off":
            from .mlt_handler import wrap_native_with_metrics

            return wrap_native_with_metrics(
                native=native,
                spec=self,
                requested="off",
                reason="disabled_by_configuration",
            )
        from .mlt_handler import maybe_wrap_with_mlt

        return maybe_wrap_with_mlt(
            native=native,
            kv_caches=kv_caches,
            spec=self,
            mode=self.mlt_mode,
            is_wsl="microsoft" in platform.release().lower(),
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
