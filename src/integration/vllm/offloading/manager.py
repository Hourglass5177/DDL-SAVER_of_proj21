"""SAVER scheduler-side primary manager."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

import numpy as np
from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.base import JobMetadata
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

from ..preemption import (
    InstrumentedRequestPreemptionHook,
    RequestPreemptionPolicy,
)
from .metrics import OffloadMetrics
from .policy import (
    PromotionSourceSlotOffer,
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from .ssd_tier import SAVERSSDSecondaryTier


@dataclass
class _PromotionScan:
    req_context: ReqContext
    logical_position_base: int = 0
    initial_prefill: bool = False
    keys: list[OffloadKey] = field(default_factory=list)
    key_set: set[OffloadKey] = field(default_factory=set)
    ready_keys: set[OffloadKey] = field(default_factory=set)
    missing_by_tier: dict[Any, list[OffloadKey]] = field(default_factory=dict)
    pending_keys: set[OffloadKey] = field(default_factory=set)
    terminated: bool = False
    terminal_key: OffloadKey | None = None


@dataclass
class _PromotionPlan:
    req_context: ReqContext
    initial_prefill: bool
    prefix_keys: set[OffloadKey]
    pinned_keys: set[OffloadKey]
    pending_keys: set[OffloadKey]
    secondary_keys: set[OffloadKey]
    logical_position_by_key: dict[OffloadKey, int]
    allocated_keys: tuple[OffloadKey, ...]
    last_progress_ns: int
    job_ids: set[int] = field(default_factory=set)
    ready_source_jobs: dict[OffloadKey, tuple[int, int]] = field(
        default_factory=dict
    )


@dataclass
class _ExternalGpuLoadAttribution:
    source_by_key: dict[OffloadKey, dict[str, Any]]
    logical_position_by_key: dict[OffloadKey, int]
    position_basis: str
    initial_prefill: bool
    prepared_ns: int | None = None


@dataclass
class _PromotionJobToken:
    req_id: str
    keys: tuple[OffloadKey, ...]
    tier: Any
    consumers: set[str] = field(default_factory=set)
    flight_generation: int = 0
    source_slot_offer: PromotionSourceSlotOffer | None = None
    exchange_blocks: int = 0


def _key_id(key: OffloadKey) -> str:
    return f"{get_offload_block_hash(key).hex()}:g{int(get_offload_group_idx(key))}"


class SAVERPrimaryTierOffloadingManager(CPUPrimaryTierOffloadingManager):
    """Uses SAVER ranking while preserving vLLM allocation/refcount invariants."""

    def __init__(
        self,
        *args,
        hash_block_size: int,
        policy_mode: str,
        admission_enabled: bool,
        metrics_dir: str,
        metrics_run_id: str,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, cache_policy="lru", **kwargs)
        self._hash_block_size = int(hash_block_size)
        self._policy_mode = policy_mode
        self._admission_enabled = admission_enabled
        self._coordinator = coordinator
        self._metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
        )
        if policy_mode in {"chain", "lru", "regret2"}:
            self._policy = SAVERAdvisoryCachePolicy(
                cache_capacity=self._num_blocks,
                coordinator=coordinator,
            )
        else:
            raise ValueError("policy_mode must be chain, lru or regret2")
        self._recent_store_blocks = 0
        self._backing_burst_ewma = 0.0
        self._backing_group_defer_signature: tuple[str, int, int] | None = None
        self._promotion_source_slot_offer: PromotionSourceSlotOffer | None = None

    def _prepare_cpu_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        plan: PromotionSourceSlotOffer | None = None,
        promotion: bool = False,
        destructive_promotion: bool = False,
    ) -> PrepareStoreOutput | None:
        self._policy.stage_eviction_once(
            req_context.req_id,
            plan,
            promotion=promotion,
            destructive_promotion=destructive_promotion,
        )
        try:
            return super().prepare_store(keys, req_context)
        finally:
            self._policy.discard_staged_eviction()

    def _apply_chain_admission_veto(
        self,
        key_list: list[OffloadKey],
        *,
        req_id: str,
    ) -> list[OffloadKey]:
        if not (
            self._policy_mode == "chain"
            and self._coordinator.store_admission_mode == "adaptive"
            and self._coordinator.backing_mode == "deferred"
            and self._coordinator.ssd_enabled
            and self._get_num_free_blocks() == 0
            and self._coordinator.placement_takeover_active(req_id=req_id)
        ):
            return key_list

        expected = self._coordinator.expected_kv_groups
        incoming_by_content: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in key_list:
            incoming_by_content.setdefault(
                self._coordinator.content_id(key), []
            ).append(key)
        overflow_content = None
        overflow_keys: tuple[OffloadKey, ...] = ()
        for content, group_keys in incoming_by_content.items():
            keys = tuple(group_keys)
            if (
                len(keys) == expected
                and {int(get_offload_group_idx(key)) for key in keys}
                == set(range(expected))
                and all(self._policy.get(key) is None for key in keys)
            ):
                overflow_content = content
                overflow_keys = keys
                break
        if overflow_content is None:
            return key_list

        reference = self._policy.first_admission_reference(
            key_list,
            req_id=req_id,
        )
        if reference is None:
            return key_list
        _resident_keys, resident_priority = reference
        incoming_priority = self._coordinator.placement_priority(
            overflow_keys[0], req_id=req_id
        )
        if incoming_priority >= resident_priority:
            return key_list

        reject = False
        rejected_contents: set[bytes] = set()
        for content, group_keys in incoming_by_content.items():
            if content == overflow_content:
                reject = True
            if reject and all(self._policy.get(key) is None for key in group_keys):
                rejected_contents.add(content)
        accepted = [
            key
            for key in key_list
            if self._coordinator.content_id(key) not in rejected_contents
        ]
        self._metrics.record(
            "chain_admission_veto",
            request_id=req_id,
            comparisons=1,
            incoming_rejections=1,
            rejected_blocks=len(key_list) - len(accepted),
            rejected_groups=len(rejected_contents),
        )
        return accepted

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        key_list = list(keys)
        self._coordinator.observe_request(
            key_list,
            req_context.req_id,
            self._hash_block_size,
        )
        raw_blocks = len(key_list)
        raw_groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in key_list:
            raw_groups.setdefault(self._coordinator.content_id(key), []).append(key)
        cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
        self._coordinator.update_cpu_pressure(cpu_pressure)
        decisions = self._coordinator.decide_store_prefix(
            key_list,
            req_id=req_context.req_id,
        )
        original_blocks = raw_blocks
        logical_content_blocks = len(raw_groups)
        existing_cpu_blocks: int | None = None
        admission_batches: dict[tuple[bool, str, str, str], int] = {}
        if self._admission_enabled:
            filtered: list[OffloadKey] = []
            existing_cpu_blocks = 0
            for key in key_list:
                if self._policy.get(key) is not None:
                    existing_cpu_blocks += 1
                    filtered.append(key)
                    continue
                decision = decisions[key]
                target_tier = (
                    decision.target_tier.name if decision.target_tier else "none"
                )
                backing_tier = (
                    decision.backing_tier.name if decision.backing_tier else "none"
                )
                batch_key = (
                    decision.admit,
                    decision.reason,
                    target_tier,
                    backing_tier,
                )
                admission_batches[batch_key] = admission_batches.get(batch_key, 0) + 1
                if decision.admit:
                    filtered.append(key)
            key_list = filtered
        key_list = self._apply_chain_admission_veto(
            key_list,
            req_id=req_context.req_id,
        )
        for (accepted, reason, target_tier, backing_tier), count in (
            admission_batches.items()
        ):
            self._metrics.record(
                "admission",
                request_id=req_context.req_id,
                accepted=accepted,
                reason=reason,
                target_tier=target_tier,
                backing_tier=backing_tier,
                decision_count=count,
                blocks=count,
                batched=count > 1,
            )
        requested_backing_blocks = sum(
            decisions[key].backing_tier is not None for key in key_list
        )
        self._metrics.record(
            "store_prefix_admission",
            success=True,
            request_id=req_context.req_id,
            admission_enabled=self._admission_enabled,
            logical_content_blocks=logical_content_blocks,
            physical_blocks=original_blocks,
            existing_cpu_blocks=existing_cpu_blocks,
            admitted_blocks=len(key_list),
            rejected_blocks=original_blocks - len(key_list),
            requested_backing_blocks=requested_backing_blocks,
            cpu_pressure=cpu_pressure,
        )
        result = self._prepare_cpu_store(key_list, req_context)
        if result is not None and result.keys_to_store:
            self._recent_store_blocks = len(result.keys_to_store)
            self._backing_burst_ewma = max(
                self._backing_burst_ewma * 0.75,
                self._recent_store_blocks * 0.5,
            )
        return result

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        key_list = list(keys)
        super().complete_store(key_list, req_context, success)
        self._coordinator.complete_cpu_store(key_list)

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        super().touch(keys, req_context)
        ready_keys = []
        for key in keys:
            block = self._policy.get(key)
            if block is not None and block.is_ready:
                ready_keys.append(key)
        self._coordinator.touch(ready_keys, req_context.req_id)
        self._coordinator.upgrade_backing_for_reuse(
            ready_keys,
            req_context.req_id,
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._coordinator.finish_request(req_context.req_id)
        super().on_request_finished(req_context)

    def finish_request_policy(
        self,
        req_id: str,
        *,
        commit_allowed: bool,
    ) -> None:
        self._coordinator.finish_request(
            req_id,
            commit_allowed=commit_allowed,
        )

    def cpu_ready_prefix_blocks(
        self,
        keys: Collection[OffloadKey],
    ) -> int:
        """Return the ready CPU prefix without changing policy recency."""
        ready = 0
        for key in keys:
            block = self._policy.get(key)
            if block is None or not block.is_ready:
                break
            ready += 1
        return ready

    def reset_cache(self) -> None:
        super().reset_cache()
        if self.counts is not None:
            self.counts.clear()
        if self.events is not None:
            self.events.clear()
        self._recent_store_blocks = 0
        self._backing_burst_ewma = 0.0
        self._backing_group_defer_signature = None
        self._promotion_source_slot_offer = None
        if not isinstance(self._policy, SAVERAdvisoryCachePolicy):
            self._coordinator.reset()

    def cpu_pressure(self) -> float:
        return 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)

    def backing_reserve_target(self, ratio: float) -> int:
        proportional = max(1, math.ceil(self._num_blocks * ratio))
        burst = float(
            getattr(self, "_backing_burst_ewma", self._recent_store_blocks)
        )
        capped_burst = min(
            math.ceil(burst),
            max(proportional, math.ceil(self._num_blocks * 0.25)),
        )
        return max(proportional, capped_burst)

    @property
    def capacity_blocks(self) -> int:
        return self._num_blocks

    def has_inflight_blocks(self) -> bool:
        return any(block.ref_cnt != 0 for block in self._policy.blocks.values())

    def reserve_promotion(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """Atomically allocate a complete promotion working set.

        Promotion is a restore operation, not a new-cache admission decision.
        Calling the upstream primary implementation directly preserves its
        all-or-nothing eviction/allocation behavior without re-running SAVER's
        store-admission policy on data already accepted into SSD.
        """
        cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
        self._coordinator.update_cpu_pressure(cpu_pressure)
        self._policy.pop_eviction_shortfall()
        self._policy.pop_promotion_eviction_action()
        self._policy.pop_promotion_source_slot_offer()
        self._promotion_source_slot_offer = None
        result = self._prepare_cpu_store(keys, req_context, promotion=True)
        shortfall = self._policy.pop_eviction_shortfall()
        action = self._policy.pop_promotion_eviction_action()
        offer = self._policy.pop_promotion_source_slot_offer()
        self._promotion_source_slot_offer = offer
        if result is not None and action is not None:
            self._metrics.record(
                "promotion_backing_aware_eviction",
                request_id=req_context.req_id,
                required_evictions=action["required_evictions"],
                initial_safe_blocks=action["initial_safe_blocks"],
                selected_ssd_backed_blocks=action[
                    "selected_ssd_backed_blocks"
                ],
                success=True,
            )
        if result is None and shortfall is not None and offer is None:
            self._metrics.record(
                "promotion_exchange_shadow",
                request_id=req_context.req_id,
                failure_class=shortfall["failure_class"],
                required_evictions=shortfall["required_evictions"],
                eligible_eviction_blocks=shortfall["eligible_eviction_blocks"],
                safe_candidate_blocks=shortfall["safe_candidate_blocks"],
                unsafe_shortfall_blocks=shortfall["unsafe_shortfall_blocks"],
                global_safe_eligible_blocks=shortfall[
                    "global_safe_eligible_blocks"
                ],
                ssd_backed_safe_candidate_blocks=shortfall[
                    "ssd_backed_safe_candidate_blocks"
                ],
                global_ssd_backed_safe_eligible_blocks=shortfall[
                    "global_ssd_backed_safe_eligible_blocks"
                ],
                droppable_safe_candidate_blocks=shortfall[
                    "droppable_safe_candidate_blocks"
                ],
                global_droppable_safe_eligible_blocks=shortfall[
                    "global_droppable_safe_eligible_blocks"
                ],
                retry_exhausted_safe_candidate_blocks=shortfall[
                    "retry_exhausted_safe_candidate_blocks"
                ],
                global_retry_exhausted_safe_eligible_blocks=shortfall[
                    "global_retry_exhausted_safe_eligible_blocks"
                ],
                exchangeable_complete_blocks=shortfall[
                    "exchangeable_complete_blocks"
                ],
                global_exchangeable_complete_blocks=shortfall[
                    "global_exchangeable_complete_blocks"
                ],
                success=True,
            )
        return result

    def pop_promotion_source_slot_offer(
        self,
    ) -> PromotionSourceSlotOffer | None:
        offer = self._promotion_source_slot_offer
        self._promotion_source_slot_offer = None
        return offer

    def reserve_promotion_exact(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        offer: PromotionSourceSlotOffer,
    ) -> PrepareStoreOutput | None:
        self._policy.pop_eviction_shortfall()
        self._policy.pop_promotion_eviction_action()
        self._policy.pop_promotion_source_slot_offer()
        return self._prepare_cpu_store(
            keys,
            req_context,
            plan=offer,
            promotion=True,
        )

    def reserve_promotion_destructive(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """Use the indexed Regret2 plan while permitting last-copy loss."""

        self._policy.pop_eviction_shortfall()
        self._policy.pop_promotion_eviction_action()
        self._policy.pop_promotion_source_slot_offer()
        return self._prepare_cpu_store(
            keys,
            req_context,
            promotion=True,
            destructive_promotion=True,
        )

    def deferred_backing_candidates(
        self,
        *,
        max_blocks: int,
        urgent: Collection[OffloadKey],
    ) -> list[OffloadKey]:
        blocks = getattr(self._policy, "blocks", {})
        groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in chain(urgent, blocks):
            content = bytes(key[:-4])
            if content in groups:
                continue
            complete_keys = self._coordinator.complete_content_keys(key)
            if complete_keys is None:
                signature = (content.hex(), 0, max_blocks)
                if signature != getattr(
                    self, "_backing_group_defer_signature", None
                ):
                    self._metrics.record(
                        "ssd_backing_group_deferred",
                        success=True,
                        reason="incomplete_kv_group_geometry",
                        content_id=signature[0],
                        expected_physical_blocks=(
                            self._coordinator.expected_kv_groups
                        ),
                        step_budget_blocks=max_blocks,
                    )
                    self._backing_group_defer_signature = signature
                continue
            groups[content] = list(complete_keys)
        selected: list[OffloadKey] = []
        for group_keys in groups.values():
            if not all(
                self._coordinator.should_persist(key) for key in group_keys
            ):
                continue
            needed: list[OffloadKey] = []
            blocked = False
            for key in group_keys:
                if self._coordinator.backing_is_satisfied(key):
                    continue
                block = self._policy.get(key)
                if (
                    block is None
                    or not block.is_ready
                    or block.ref_cnt != 0
                    or not self._coordinator.should_schedule_backing(key)
                ):
                    blocked = True
                    break
                needed.append(key)
            if blocked or not needed:
                continue
            if len(selected) + len(needed) > max_blocks:
                signature = (
                    self._coordinator.content_id(needed[0]).hex(),
                    len(needed),
                    max_blocks,
                )
                if signature != getattr(
                    self, "_backing_group_defer_signature", None
                ):
                    self._metrics.record(
                        "ssd_backing_group_deferred",
                        success=True,
                        reason="logical_group_exceeds_step_budget",
                        content_id=signature[0],
                        physical_blocks=signature[1],
                        step_budget_blocks=signature[2],
                    )
                    self._backing_group_defer_signature = signature
                continue
            # A logical block may span several KV groups.  Keep the configured
            # physical-byte bound hard and defer the whole group when it cannot
            # fit; never publish only a subset as recoverable backing.
            selected.extend(needed)
            self._backing_group_defer_signature = None
            if len(selected) >= max_blocks:
                break
        return selected

    def actionable_urgent_backing_blocks(self, max_blocks: int) -> int:
        urgent = self._coordinator.urgent_backing_keys()
        if not urgent:
            return 0
        groups: OrderedDict[bytes, tuple[OffloadKey, ...]] = OrderedDict()
        stale: list[OffloadKey] = []
        for key in urgent:
            content = self._coordinator.content_id(key)
            if content in groups:
                continue
            complete = self._coordinator.complete_content_keys(key)
            if complete is None:
                stale.extend(
                    candidate
                    for candidate in urgent
                    if self._coordinator.content_id(candidate) == content
                )
                continue
            groups[content] = complete

        actionable = 0
        for group_keys in groups.values():
            needed: list[OffloadKey] = []
            blocked = False
            invalid = False
            for key in group_keys:
                if self._coordinator.backing_is_satisfied(key):
                    continue
                block = self._policy.get(key)
                if (
                    block is None
                    or not self._coordinator.should_schedule_backing(key)
                ):
                    invalid = True
                    break
                if not block.is_ready or block.ref_cnt != 0:
                    blocked = True
                    break
                needed.append(key)
            if invalid:
                stale.extend(group_keys)
                continue
            if blocked or not needed:
                continue
            if len(needed) > max_blocks:
                stale.extend(group_keys)
                continue
            if actionable + len(needed) > max_blocks:
                continue
            actionable += len(needed)

        self._coordinator.consume_urgent_backing(stale)
        return actionable


class SAVERTieringOffloadingManager(TieringOffloadingManager):
    """Request-level prefix assembly over vLLM's supported tiering boundary."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        hash_block_size: int,
        promotion_stall_timeout_s: float,
        promotion_max_owners: int,
        backing_mode: str,
        backing_high_watermark: float,
        backing_low_watermark: float,
        backing_reserve_ratio: float,
        backing_step_bytes: int,
        backing_block_bytes: int,
        backing_max_active_requests: int,
        backing_max_inflight_jobs: int,
        ssd_last_copy_admission_enabled: bool,
        promotion_destructive_threshold_blocks: int,
        coordinator: SAVERPolicyCoordinator,
        request_preemption_policy: RequestPreemptionPolicy,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
        )
        self._saver_hash_block_size = int(hash_block_size)
        self._coordinator = coordinator
        self._promotion_stall_timeout_ns = max(
            1, int(float(promotion_stall_timeout_s) * 1_000_000_000)
        )
        self._promotion_max_owners = max(1, int(promotion_max_owners))
        self._promotion_plans: dict[str, _PromotionPlan] = {}
        self._promotion_scans: dict[str, _PromotionScan] = {}
        self._external_lookup_position_bases: dict[str, int] = {}
        self._external_lookup_initial_prefills: dict[str, bool] = {}
        self._external_lookup_verified_positions: dict[
            str, tuple[OffloadKey, int]
        ] = {}
        self._external_lookup_batch_positions: dict[
            str, dict[OffloadKey, int | None]
        ] = {}
        self._direct_ready_prefix_positions: dict[
            str, tuple[dict[OffloadKey, int], bool]
        ] = {}
        self._promotion_bypass: set[str] = set()
        self._promotion_reserved_refs: dict[OffloadKey, int] = {}
        self._promotion_job_tokens: dict[int, _PromotionJobToken] = {}
        self._promotion_key_jobs: dict[OffloadKey, int] = {}
        self._next_promotion_flight_generation = 0
        self._external_gpu_load_attributions: dict[
            str, _ExternalGpuLoadAttribution
        ] = {}
        self._external_lookup_summary = {
            "lookups": 0,
            "ready_blocks": 0,
            "ready_tokens": 0,
            "pending": 0,
        }
        self._backing_mode = str(backing_mode).lower()
        self._backing_high_watermark = float(backing_high_watermark)
        self._backing_low_watermark = float(backing_low_watermark)
        self._backing_reserve_ratio = float(backing_reserve_ratio)
        self._backing_step_bytes = max(1, int(backing_step_bytes))
        self._backing_block_bytes = max(1, int(backing_block_bytes))
        self._backing_max_active_requests = max(
            0, int(backing_max_active_requests)
        )
        self._backing_max_inflight_jobs = max(1, int(backing_max_inflight_jobs))
        self._ssd_last_copy_admission_enabled = bool(
            ssd_last_copy_admission_enabled
        )
        self._promotion_destructive_threshold_blocks = max(
            0, int(promotion_destructive_threshold_blocks)
        )
        self._backing_pressure_active = False
        self._backing_pressure_episode = 0
        self._backing_pressure_credit_blocks = 0
        self._backing_pressure_initial_deficit = 0
        self._backing_pressure_best_deficit = 0
        self._backing_context = ReqContext("__saver_deferred_backing__")
        self._backing_defer_reason: str | None = None
        self._active_kv_scratch_block_ids: tuple[int, ...] = ()
        self._native_run_quiescent = False
        self._request_preemption_hook = InstrumentedRequestPreemptionHook(
            request_preemption_policy,
            self._saver_metrics,
        )

    @property
    def ssd_last_copy_admission_enabled(self) -> bool:
        return self._ssd_last_copy_admission_enabled

    def get_request_preemption_hook(self) -> InstrumentedRequestPreemptionHook:
        return self._request_preemption_hook

    def set_request_preemption_cpu_provider(
        self,
        provider: Callable[[str], tuple[int, int]] | None,
    ) -> None:
        self._request_preemption_hook.set_cpu_backed_prefix_provider(provider)

    def cpu_ready_prefix_stats(
        self,
        key_groups: Sequence[Collection[OffloadKey]],
    ) -> tuple[int, int]:
        """Count only the complete continuous CPU prefix across KV groups."""
        groups = tuple(tuple(keys) for keys in key_groups)
        if not groups:
            return 0, 0
        total_blocks = min(len(keys) for keys in groups)
        ready_blocks = min(
            self.primary_tier.cpu_ready_prefix_blocks(keys) for keys in groups
        )
        return ready_blocks, total_blocks

    @property
    def gpu_apc_hook(self) -> SAVERPolicyCoordinator | None:
        if self._coordinator.expected_kv_groups != 1:
            return None
        return self._coordinator

    @property
    def external_position_tracking_enabled(self) -> bool:
        engine = getattr(self._coordinator, "regret2_engine", None)
        return self._coordinator.prefix_closure_enabled or bool(
            engine is not None
            and getattr(engine, "cost_feedback_enabled", False)
        )

    @property
    def active_kv_scratch_block_ids(self) -> tuple[int, ...]:
        return self._active_kv_scratch_block_ids

    def set_active_kv_scratch_block_ids(
        self, block_ids: Collection[int]
    ) -> None:
        self._active_kv_scratch_block_ids = tuple(int(i) for i in block_ids)

    def lookup_active_kv_primary(
        self, key: OffloadKey, req_context: ReqContext
    ) -> bool | None:
        """Lookup only the CPU primary tier for active-KV streaming."""
        return self.primary_tier.lookup(key, req_context)

    def prepare_active_kv_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Pin a CPU-primary prefix without creating a GPU load job."""
        return self.primary_tier.prepare_load(keys, req_context)

    def complete_active_kv_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        self.primary_tier.complete_load(keys, req_context)

    def record_active_kv_completed(
        self,
        req_id: str,
        *,
        source_blocks: int,
        completed_layers: int,
        h2d_bytes: int,
    ) -> None:
        self._saver_metrics.record(
            "active_kv_streaming_completed",
            request_id=req_id,
            source_blocks=source_blocks,
            completed_layers=completed_layers,
            h2d_bytes=h2d_bytes,
            success=completed_layers > 0 and h2d_bytes > 0,
        )

    def set_gpu_residency_probe(
        self,
        probe: Callable[[OffloadKey], bool] | None,
    ) -> None:
        self._coordinator.set_gpu_residency_probe(probe)

    def finish_request_policy(
        self,
        req_id: str,
        *,
        commit_allowed: bool,
    ) -> None:
        self.primary_tier.finish_request_policy(
            req_id,
            commit_allowed=commit_allowed,
        )

    def touch(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self.primary_tier.touch(keys, req_context)

    def record_cache_geometry(self, gpu_blocks: int) -> None:
        expected_groups = int(self._coordinator.expected_kv_groups)
        cpu_physical_blocks = int(self.primary_tier.capacity_blocks)
        secondary_stats = [tier.stats() for tier in self.secondary_tiers]
        ssd_physical_blocks = sum(
            int(stats["capacity_blocks"]) for stats in secondary_stats
        )
        self._saver_metrics.record(
            "cache_geometry",
            success=True,
            block_tokens=self._saver_hash_block_size,
            expected_kv_groups=expected_groups,
            gpu_logical_blocks=int(gpu_blocks),
            cpu_logical_blocks=cpu_physical_blocks // expected_groups,
            ssd_logical_blocks=ssd_physical_blocks // expected_groups,
            cpu_physical_key_blocks=cpu_physical_blocks,
            ssd_physical_key_blocks=ssd_physical_blocks,
            physical_key_block_bytes=self._backing_block_bytes,
            logical_block_bytes=self._backing_block_bytes * expected_groups,
            cpu_bytes=cpu_physical_blocks * self._backing_block_bytes,
            ssd_bytes=sum(int(stats["capacity_bytes"]) for stats in secondary_stats),
        )

    def _next_flight_generation(self) -> int:
        """Return a manager-local generation for one physical promotion flight.

        Job IDs are already unique within the vLLM tier manager, but a separate
        monotonically increasing generation binds the completed source event
        without participating in policy keys or resource ownership.
        """
        generation = int(getattr(self, "_next_promotion_flight_generation", 0)) + 1
        self._next_promotion_flight_generation = generation
        return generation


    def _release_promotion_plan(self, req_id: str, reason: str) -> None:
        plan = self._promotion_plans.pop(req_id, None)
        if plan is None:
            return
        for job_id in tuple(plan.job_ids):
            token = self._promotion_job_tokens.get(job_id)
            if token is None:
                continue
            token.consumers.discard(req_id)
            if not token.consumers:
                cancel_load = getattr(token.tier, "cancel_load", None)
                if cancel_load is not None:
                    cancel_load(job_id)
        self._release_reserved_keys(plan.prefix_keys)
        if plan.pinned_keys:
            self.primary_tier.complete_read(plan.pinned_keys, plan.req_context)
        self._saver_metrics.record(
            "promotion_plan_released",
            success=True,
            request_id=req_id,
            reason=reason,
            prefix_blocks=len(plan.prefix_keys),
        )


    def _fail_promotion_plan(self, req_id: str, reason: str) -> None:
        self._release_promotion_plan(req_id, reason)
        self._mark_promotion_bypass(req_id, reason)

    def _hold_reserved_keys(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            self._promotion_reserved_refs[key] = (
                self._promotion_reserved_refs.get(key, 0) + 1
            )

    def _release_reserved_keys(self, keys: Collection[OffloadKey]) -> None:
        for key in keys:
            count = self._promotion_reserved_refs.get(key, 0)
            if count <= 1:
                self._promotion_reserved_refs.pop(key, None)
            else:
                self._promotion_reserved_refs[key] = count - 1

    def _mark_promotion_bypass(self, req_id: str, reason: str) -> None:
        self._promotion_bypass.add(req_id)
        self._promotion_scans.pop(req_id, None)
        self._external_lookup_position_bases.pop(req_id, None)
        self._external_lookup_initial_prefills.pop(req_id, None)
        self._external_lookup_verified_positions.pop(req_id, None)
        self._external_lookup_batch_positions.pop(req_id, None)
        self._direct_ready_prefix_positions.pop(req_id, None)
        self._saver_metrics.record(
            "promotion_fallback", success=True, request_id=req_id, reason=reason
        )

    def _scan_for(self, req_context: ReqContext) -> _PromotionScan:
        req_id = req_context.req_id
        scan = self._promotion_scans.get(req_id)
        if scan is None:
            scan = _PromotionScan(
                req_context=req_context,
                logical_position_base=self._external_lookup_position_bases.get(
                    req_id, 0
                ),
                initial_prefill=self._external_lookup_initial_prefills.get(
                    req_id, False
                ),
            )
            self._promotion_scans[req_id] = scan
        return scan

    def set_external_lookup_position_base(
        self,
        req_id: str,
        logical_block_position: int,
        *,
        initial_prefill: bool,
    ) -> None:
        if self.external_position_tracking_enabled:
            if (
                isinstance(logical_block_position, bool)
                or not isinstance(logical_block_position, int)
                or logical_block_position < 0
            ):
                raise ValueError(
                    "external lookup logical position base must be a "
                    "non-negative integer"
                )
            position = logical_block_position
        else:
            position = int(logical_block_position)
        self._external_lookup_position_bases[req_id] = position
        self._external_lookup_initial_prefills[req_id] = bool(initial_prefill)
        if initial_prefill:
            self._coordinator.record_initial_gpu_prefix(req_id, position)
        if self.external_position_tracking_enabled:
            self._external_lookup_verified_positions.pop(req_id, None)
            self._external_lookup_batch_positions[req_id] = {}

    def set_external_lookup_position(
        self,
        req_id: str,
        key: OffloadKey,
        relative_position: int,
    ) -> None:
        """Accept one upstream-provided offset for the immediately next lookup."""
        if not self.external_position_tracking_enabled:
            return
        base = self._external_lookup_position_bases.get(req_id)
        if (
            base is None
            or isinstance(relative_position, bool)
            or not isinstance(relative_position, int)
            or relative_position < 0
            or req_id in self._external_lookup_verified_positions
        ):
            if self._coordinator.prefix_closure_enabled:
                self._coordinator.censor_prefix_request(
                    req_id,
                    reason="external_position_unverified",
                    source="external_lookup",
                )
            self._external_lookup_verified_positions.pop(req_id, None)
            return
        self._external_lookup_verified_positions[req_id] = (
            key,
            base + relative_position,
        )

    def _consume_external_lookup_position(
        self,
        req_id: str,
        key: OffloadKey,
    ) -> int | None:
        verified = self._external_lookup_verified_positions.pop(
            req_id, None
        )
        if verified is None or verified[0] != key:
            if self._coordinator.prefix_closure_enabled:
                self._coordinator.censor_prefix_request(
                    req_id,
                    reason="external_position_unverified",
                    source="external_lookup",
                )
            return None
        logical_position = verified[1]
        positions = self._external_lookup_batch_positions.setdefault(req_id, {})
        prior = positions.get(key)
        if prior is not None and prior != logical_position:
            if self._coordinator.prefix_closure_enabled:
                self._coordinator.censor_prefix_request(
                    req_id,
                    reason="external_position_conflict",
                    source="external_lookup",
                )
            positions[key] = None
        elif key not in positions:
            positions[key] = logical_position
        return logical_position

    @staticmethod
    def _append_scan_key(scan: _PromotionScan, key: OffloadKey) -> None:
        if key in scan.key_set:
            return
        scan.key_set.add(key)
        scan.keys.append(key)

    def _finish_promotion_consumers(
        self,
        job_id: int,
        token: _PromotionJobToken,
        consumers: tuple[str, ...],
        published: bool,
    ) -> None:
        for req_id in consumers:
            plan = self._promotion_plans.get(req_id)
            if plan is None or job_id not in plan.job_ids:
                continue
            plan.job_ids.discard(job_id)
            plan.last_progress_ns = time.monotonic_ns()
            if not published:
                self._fail_promotion_plan(req_id, "ssd_load_failed")
                continue
            ready = [
                key
                for key in token.keys
                if key in plan.prefix_keys and key not in plan.pinned_keys
            ]
            if ready:
                self.primary_tier.prepare_read(ready, plan.req_context)
                plan.pinned_keys.update(ready)
                plan.pending_keys.difference_update(ready)
                plan.ready_source_jobs.update(
                    {key: (job_id, token.flight_generation) for key in ready}
                )
        self._saver_metrics.record(
            "promotion_flight_completed",
            success=published,
            job_id=job_id,
            blocks=len(token.keys),
            consumer_count=len(consumers),
        )

    def _process_finished_jobs(self) -> None:
        """Publish completed SSD reads and pin them for shared consumers."""
        for tier in self.secondary_tiers:
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                metadata = self._transfer_jobs.pop(job_id, None)
                if metadata is None:
                    continue
                if not metadata.is_promotion:
                    self.primary_tier.complete_read(metadata.keys, metadata.req_context)
                    continue
                token = self._promotion_job_tokens.pop(job_id, None)
                if token is None:
                    self.primary_tier.complete_write(
                        metadata.keys, metadata.req_context, False
                    )
                    continue
                for key in token.keys:
                    if self._promotion_key_jobs.get(key) == job_id:
                        self._promotion_key_jobs.pop(key, None)
                self._release_reserved_keys(token.keys)
                consumers = tuple(token.consumers)
                if token.source_slot_offer is not None:
                    status = token.tier.source_slot_exchange_status(job_id)
                    self.primary_tier.complete_read(
                        token.source_slot_offer.victim_keys,
                        metadata.req_context,
                    )
                    published = bool(completed_job.success and consumers)
                    reserve = None
                    cpu_reserve_path = None
                    promotion_block_ids: list[int] | None = None
                    if published:
                        cpu_reserve_path = "exact"
                        reserve = self.primary_tier.reserve_promotion_exact(
                            token.keys,
                            metadata.req_context,
                            token.source_slot_offer,
                        )
                        if reserve is None:
                            cpu_reserve_path = "safe_retry"
                            reserve = self.primary_tier.reserve_promotion(
                                token.keys,
                                metadata.req_context,
                            )
                            if reserve is None:
                                self.primary_tier.pop_promotion_source_slot_offer()
                        published = reserve is not None
                    if published and reserve is not None:
                        allocated = list(reserve.keys_to_store)
                        block_ids = list(reserve.store_spec.block_ids)
                        if (
                            len(allocated) != len(token.keys)
                            or len(block_ids) != len(allocated)
                            or set(allocated) != set(token.keys)
                        ):
                            self.primary_tier.complete_write(
                                allocated,
                                metadata.req_context,
                                False,
                            )
                            published = False
                        else:
                            block_id_by_key = dict(zip(allocated, block_ids))
                            promotion_block_ids = [
                                int(block_id_by_key[key]) for key in token.keys
                            ]
                    actual_evicted = (
                        len(reserve.evicted_keys) if reserve is not None else 0
                    )
                    if not published:
                        token.tier.rollback_source_slot_exchange(job_id)
                        failure_code = (
                            str(status["failure_code"])
                            if not completed_job.success
                            else "no_consumers"
                            if not consumers
                            else "cpu_reserve_failed"
                        )
                        self._record_source_slot_exchange(
                            token,
                            actual_evicted_blocks=actual_evicted,
                            success=False,
                            failure_code=failure_code,
                            cpu_reserve_path=cpu_reserve_path,
                        )
                        for consumer_id in consumers:
                            plan = self._promotion_plans.get(consumer_id)
                            if plan is not None:
                                plan.job_ids.discard(job_id)
                                self._fail_promotion_plan(
                                    consumer_id,
                                    "ssd_exchange_failed"
                                    if not completed_job.success
                                    else "cpu_allocation_unavailable",
                                )
                        continue
                    token.tier.complete_source_slot_exchange(
                        job_id,
                        promotion_block_ids,
                    )
                    self.primary_tier.complete_write(
                        token.keys,
                        metadata.req_context,
                        True,
                    )
                    self._record_source_slot_exchange(
                        token,
                        actual_evicted_blocks=actual_evicted,
                        success=True,
                        failure_code="",
                        cpu_reserve_path=cpu_reserve_path,
                    )
                    self._finish_promotion_consumers(
                        job_id, token, consumers, True
                    )
                    continue
                published = bool(completed_job.success and consumers)
                self.primary_tier.complete_write(
                    metadata.keys, metadata.req_context, published
                )
                self._finish_promotion_consumers(
                    job_id, token, consumers, published
                )

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        req_id = req_context.req_id
        if self.external_position_tracking_enabled:
            logical_position = self._consume_external_lookup_position(
                req_id, key
            )
            if (
                logical_position is not None
                and self._coordinator.prefix_closure_enabled
            ):
                self._coordinator.observe_prefix_lookup(
                    key,
                    req_id,
                    logical_position=logical_position,
                )
        self._coordinator.observe_lookup(key, req_id)
        self._maybe_process_finished_jobs()
        if req_id in self._promotion_bypass:
            result: bool | None = False
        elif (plan := self._promotion_plans.get(req_id)) is not None:
            if (
                time.monotonic_ns() - plan.last_progress_ns
                >= getattr(self, "_promotion_stall_timeout_ns", 30_000_000_000)
            ):
                self._fail_promotion_plan(req_id, "stall_fallback")
                result = False
            elif key not in plan.prefix_keys:
                result = False
            elif plan.job_ids or plan.pending_keys:
                result = None
            else:
                result = self.primary_tier.lookup(key, req_context)
        else:
            scan = self._promotion_scans.get(req_id)
            if scan is not None and scan.terminated:
                result = False
            else:
                result = self.primary_tier.lookup(key, req_context)
                if result is True:
                    scan = self._scan_for(req_context)
                    self._append_scan_key(scan, key)
                    scan.ready_keys.add(key)
                elif result is None:
                    self._mark_promotion_bypass(req_id, "cpu_pending")
                    result = False
                else:
                    found_tier = None
                    tier_pending = False
                    for tier in self.secondary_tiers:
                        lookup_for_plan = getattr(tier, "lookup_for_plan", tier.lookup)
                        tier_result = lookup_for_plan(key, req_context)
                        if tier_result is True:
                            found_tier = tier
                            break
                        tier_pending = tier_pending or tier_result is None
                    if found_tier is not None:
                        scan = self._scan_for(req_context)
                        self._append_scan_key(scan, key)
                        scan.missing_by_tier.setdefault(found_tier, []).append(key)
                        result = None
                    elif tier_pending:
                        self._mark_promotion_bypass(req_id, "ssd_pending")
                        result = False
                    else:
                        scan = self._promotion_scans.get(req_id)
                        if scan is not None:
                            scan.terminated = True
                            scan.terminal_key = key
                        result = False
        summary = self._external_lookup_summary
        summary["lookups"] += 1
        summary["ready_blocks"] += int(result is True)
        summary["ready_tokens"] += self._saver_hash_block_size if result is True else 0
        summary["pending"] += int(result is None)
        return result

    def _flush_external_lookup_summary(self) -> None:
        summary = getattr(self, "_external_lookup_summary", None)
        if summary is None:
            return
        if not summary["lookups"]:
            return
        self._saver_metrics.record(
            "external_lookup",
            event_count=summary["lookups"],
            ready=summary["ready_blocks"] > 0,
            pending=summary["pending"] > 0,
            tokens=summary["ready_tokens"],
            blocks=summary["ready_blocks"],
        )
        summary.update(
            {"lookups": 0, "ready_blocks": 0, "ready_tokens": 0, "pending": 0}
        )

    def _reserved_prefix_keys(self) -> set[OffloadKey]:
        return set(self._promotion_reserved_refs)

    def _tier_read_slot_available(self, tier: Any) -> bool:
        stats = tier.stats() if hasattr(tier, "stats") else {}
        pending = int(stats.get("pending_read_jobs", 0) or 0)
        maximum = int(stats.get("max_pending_read_jobs", self._promotion_max_owners))
        return pending < max(1, maximum)

    @staticmethod
    def _logical_position_by_key(
        keys: Collection[OffloadKey],
        base: int = 0,
    ) -> dict[OffloadKey, int]:
        """Map canonical KV-group keys to their vLLM prefix lookup position."""
        positions: dict[OffloadKey, int] = {}
        content_positions: dict[bytes, int] = {}
        for key in keys:
            content = bytes(key[:-4])
            position = content_positions.setdefault(
                content, int(base) + len(content_positions)
            )
            positions[key] = position
        return positions

    def _external_gpu_load_groups(
        self,
        keys: Collection[OffloadKey],
        logical_position_by_key: dict[OffloadKey, int] | None = None,
    ) -> tuple[
        dict[OffloadKey, int],
        OrderedDict[int, list[OffloadKey]],
        int | None,
        list[dict[str, Any]],
    ]:
        """Group CPU-to-GPU keys into the GPU blocks vLLM actually transfers."""
        key_list = list(keys)
        if logical_position_by_key is not None and all(
            key in logical_position_by_key for key in key_list
        ):
            positions = {
                key: logical_position_by_key[key] for key in key_list
            }
        else:
            positions = self._logical_position_by_key(key_list)
        groups: OrderedDict[int, list[OffloadKey]] = OrderedDict()
        for key in key_list:
            groups.setdefault(positions[key], []).append(key)
        expected_raw = getattr(self._coordinator, "expected_kv_groups", None)
        expected_groups: int | None
        if isinstance(expected_raw, bool):
            expected_groups = None
        else:
            try:
                expected_groups = int(expected_raw)
            except (TypeError, ValueError):
                expected_groups = None
        if expected_groups is not None and expected_groups <= 0:
            expected_groups = None
        evidence = [
            {
                "logical_position": position,
                "key_count": len(group_keys),
                "group_indices": sorted(
                    int(get_offload_group_idx(key)) for key in group_keys
                ),
            }
            for position, group_keys in groups.items()
        ]
        return positions, groups, expected_groups, evidence

    @staticmethod
    def _complete_logical_positions(
        groups: OrderedDict[int, list[OffloadKey]],
        expected_groups: int | None,
    ) -> list[int]:
        if expected_groups is None:
            return []
        expected_indices = set(range(expected_groups))
        return [
            position
            for position, group_keys in groups.items()
            if len(group_keys) == expected_groups
            and {
                int(get_offload_group_idx(key)) for key in group_keys
            }
            == expected_indices
        ]

    def _external_gpu_load_fields(
        self,
        req_id: str,
        keys: Collection[OffloadKey],
        source_by_key: dict[OffloadKey, dict[str, Any]] | None = None,
        logical_position_by_key: dict[OffloadKey, int] | None = None,
        position_basis: str = "prepare_key_order",
        external_kv_access_batch_latency_us: float | None = None,
        external_kv_access_latency_us: float | None = None,
        initial_prefill: bool = False,
    ) -> dict[str, Any]:
        """Build one CPU-to-GPU source-attribution batch for a lifecycle edge."""
        key_list = list(keys)
        positions, groups, expected_groups, group_evidence = (
            self._external_gpu_load_groups(key_list, logical_position_by_key)
        )
        logical_positions = self._complete_logical_positions(
            groups,
            expected_groups,
        )
        physical_key_blocks = len(key_list)
        logical_blocks = len(logical_positions)
        fields: dict[str, Any] = {
            "request_id": req_id,
            # Retained compatibility aliases use complete logical GPU blocks;
            # physical KV-group transfer units are explicit below.
            "blocks": logical_blocks,
            "tokens": logical_blocks
            * self._saver_hash_block_size,
            "block_tokens": self._saver_hash_block_size,
            "physical_key_blocks": physical_key_blocks,
            "physical_key_tokens": physical_key_blocks
            * self._saver_hash_block_size,
            "logical_blocks": logical_blocks,
            "logical_tokens": logical_blocks
            * self._saver_hash_block_size,
            "key_ids": [_key_id(key) for key in key_list],
            "logical_positions": logical_positions,
            "position_basis": position_basis,
            "expected_kv_groups": expected_groups,
            "prefill_scope": (
                "initial" if initial_prefill else "post_preemption"
            ),
            "logical_group_evidence": group_evidence,
            "key_position_pairs": [
                {
                    "key_id": _key_id(key),
                    "group_index": int(get_offload_group_idx(key)),
                    "logical_position": positions[key],
                }
                for key in key_list
            ],
        }
        if source_by_key is None:
            return fields
        key_source_classes = [
            {
                "key_id": _key_id(key),
                "group_index": int(get_offload_group_idx(key)),
                "logical_position": positions[key],
                **source_by_key[key],
                **(
                    {
                        "external_kv_access_latency_us": (
                            external_kv_access_latency_us
                        )
                    }
                    if external_kv_access_latency_us is not None
                    else {}
                ),
            }
            for key in key_list
        ]
        cpu_primary_keys = [
            key
            for key in key_list
            if source_by_key[key]["source"] == "cpu_primary"
        ]
        ssd_promotion_keys = [
            key
            for key in key_list
            if source_by_key[key]["source"] == "ssd_promotion"
        ]
        cpu_primary_positions = [
            position
            for position, group_keys in groups.items()
            if position in logical_positions
            and source_by_key[group_keys[0]]["source"] == "cpu_primary"
        ]
        ssd_promotion_positions = [
            position
            for position, group_keys in groups.items()
            if position in logical_positions
            and source_by_key[group_keys[0]]["source"] == "ssd_promotion"
        ]
        fields.update(
            key_source_classes=key_source_classes,
            cpu_primary_physical_key_blocks=len(cpu_primary_keys),
            cpu_primary_physical_key_tokens=len(cpu_primary_keys)
            * self._saver_hash_block_size,
            cpu_primary_logical_blocks=len(cpu_primary_positions),
            cpu_primary_logical_tokens=len(cpu_primary_positions)
            * self._saver_hash_block_size,
            cpu_primary_blocks=len(cpu_primary_positions),
            cpu_primary_tokens=len(cpu_primary_positions)
            * self._saver_hash_block_size,
            ssd_promotion_physical_key_blocks=len(ssd_promotion_keys),
            ssd_promotion_physical_key_tokens=len(ssd_promotion_keys)
            * self._saver_hash_block_size,
            ssd_promotion_logical_blocks=len(ssd_promotion_positions),
            ssd_promotion_logical_tokens=len(ssd_promotion_positions)
            * self._saver_hash_block_size,
            ssd_promotion_blocks=len(ssd_promotion_positions),
            ssd_promotion_tokens=len(ssd_promotion_positions)
            * self._saver_hash_block_size,
        )
        if (
            external_kv_access_batch_latency_us is not None
            and external_kv_access_latency_us is not None
        ):
            fields.update(
                external_kv_access_batch_latency_us=(
                    external_kv_access_batch_latency_us
                ),
                external_kv_access_latency_us=external_kv_access_latency_us,
            )
        return fields

    def _record_external_gpu_load(
        self,
        event: str,
        req_id: str,
        keys: Collection[OffloadKey],
        source_by_key: dict[OffloadKey, dict[str, Any]],
        logical_position_by_key: dict[OffloadKey, int] | None = None,
        position_basis: str = "prepare_key_order",
        external_kv_access_batch_latency_us: float | None = None,
        external_kv_access_latency_us: float | None = None,
        *,
        initial_prefill: bool,
    ) -> bool:
        """Record a physical batch only when every completed key is sourced."""
        key_list = list(keys)
        missing_keys = []
        for key in key_list:
            source = source_by_key.get(key)
            if source is None or source.get("source") not in {
                "cpu_primary",
                "ssd_promotion",
            }:
                missing_keys.append(key)
                continue
            if source["source"] == "ssd_promotion" and (
                source.get("job_id") is None
                or source.get("flight_generation") is None
            ):
                missing_keys.append(key)
        if missing_keys:
            self._saver_metrics.record(
                event,
                success=False,
                failure_code="source_attribution_incomplete",
                missing_source_key_ids=[_key_id(key) for key in missing_keys],
                **self._external_gpu_load_fields(
                    req_id,
                    key_list,
                    logical_position_by_key=logical_position_by_key,
                    position_basis=position_basis,
                    external_kv_access_batch_latency_us=(
                        external_kv_access_batch_latency_us
                    ),
                    external_kv_access_latency_us=(
                        external_kv_access_latency_us
                    ),
                    initial_prefill=initial_prefill,
                ),
            )
            return False
        _positions, groups, expected_groups, _group_evidence = (
            self._external_gpu_load_groups(
                key_list,
                logical_position_by_key,
            )
        )
        incomplete_positions: list[int] = []
        inconsistent_source_positions: list[int] = []
        expected_indices = (
            set(range(expected_groups))
            if expected_groups is not None
            else None
        )
        for position, group_keys in groups.items():
            group_indices = {
                int(get_offload_group_idx(key)) for key in group_keys
            }
            if (
                expected_indices is None
                or len(group_keys) != expected_groups
                or group_indices != expected_indices
            ):
                incomplete_positions.append(position)
                continue
            source_identities = {
                (
                    source_by_key[key]["source"],
                    source_by_key[key].get("job_id"),
                    source_by_key[key].get("flight_generation"),
                )
                for key in group_keys
            }
            if len(source_identities) != 1:
                inconsistent_source_positions.append(position)
        if incomplete_positions or inconsistent_source_positions:
            failure_code = (
                "kv_group_incomplete"
                if incomplete_positions
                else "source_attribution_inconsistent"
            )
            self._saver_metrics.record(
                event,
                success=False,
                failure_code=failure_code,
                incomplete_logical_positions=incomplete_positions,
                inconsistent_source_logical_positions=(
                    inconsistent_source_positions
                ),
                **self._external_gpu_load_fields(
                    req_id,
                    key_list,
                    logical_position_by_key=logical_position_by_key,
                    position_basis=position_basis,
                    external_kv_access_batch_latency_us=(
                        external_kv_access_batch_latency_us
                    ),
                    external_kv_access_latency_us=(
                        external_kv_access_latency_us
                    ),
                    initial_prefill=initial_prefill,
                ),
            )
            return False
        self._saver_metrics.record(
            event,
            success=True,
            **self._external_gpu_load_fields(
                req_id,
                key_list,
                source_by_key,
                logical_position_by_key,
                position_basis,
                external_kv_access_batch_latency_us,
                external_kv_access_latency_us,
                initial_prefill,
            ),
        )
        return True

    def _reclassify_promotion_prefix(
        self, scan: _PromotionScan
    ) -> tuple[
        set[OffloadKey], dict[Any, list[OffloadKey]],
        dict[int, list[OffloadKey]], set[OffloadKey], set[OffloadKey],
    ]:
        ready: set[OffloadKey] = set()
        missing: dict[Any, list[OffloadKey]] = {}
        dependencies: dict[int, list[OffloadKey]] = {}
        pending: set[OffloadKey] = set()
        absent: set[OffloadKey] = set()
        for key in scan.keys:
            primary_result = self.primary_tier.lookup(key, scan.req_context)
            if primary_result is True:
                ready.add(key)
                continue
            if (job_id := self._promotion_key_jobs.get(key)) is not None:
                dependencies.setdefault(job_id, []).append(key)
                continue
            if primary_result is None:
                pending.add(key)
                continue
            found = None
            tier_pending = False
            for tier in self.secondary_tiers:
                lookup_for_plan = getattr(tier, "lookup_for_plan", tier.lookup)
                result = lookup_for_plan(key, scan.req_context)
                if result is True:
                    found = tier
                    break
                tier_pending = tier_pending or result is None
            if found is not None:
                missing.setdefault(found, []).append(key)
            elif tier_pending:
                pending.add(key)
            else:
                absent.add(key)
        return ready, missing, dependencies, pending, absent

    def _record_source_slot_exchange(
        self,
        token: _PromotionJobToken,
        *,
        actual_evicted_blocks: int,
        success: bool,
        failure_code: str,
        cpu_reserve_path: str | None = None,
    ) -> None:
        offer = token.source_slot_offer
        if offer is None:
            return
        fields = {
            "request_id": token.req_id,
            "required_evictions": offer.required_victims,
            "initial_safe_blocks": offer.initial_safe_blocks,
            "exchange_blocks": token.exchange_blocks,
            "incoming_ssd_blocks": len(token.keys),
            "actual_evicted_blocks": actual_evicted_blocks,
            "read_bytes": len(token.keys) * self._backing_block_bytes,
            "rewrite_bytes": token.exchange_blocks * self._backing_block_bytes,
            "success": success,
            "failure_code": failure_code,
        }
        if cpu_reserve_path is not None:
            fields["cpu_reserve_path"] = cpu_reserve_path
        self._saver_metrics.record("promotion_source_slot_exchange", **fields)

    def _start_source_slot_exchange(
        self,
        scan: _PromotionScan,
        *,
        prefix_keys: set[OffloadKey],
        ready_keys: list[OffloadKey],
        load_keys: list[OffloadKey],
        missing_by_tier: dict[Any, list[OffloadKey]],
        dependencies: dict[int, list[OffloadKey]],
        offer: PromotionSourceSlotOffer,
        now_ns: int,
    ) -> None:
        req_id = scan.req_context.req_id
        plan = _PromotionPlan(
            req_context=scan.req_context,
            initial_prefill=scan.initial_prefill,
            prefix_keys=prefix_keys,
            pinned_keys=set(ready_keys),
            pending_keys=set(load_keys),
            secondary_keys=set(load_keys),
            logical_position_by_key=self._logical_position_by_key(
                scan.keys, scan.logical_position_base
            ),
            allocated_keys=(),
            last_progress_ns=now_ns,
        )
        self._promotion_plans[req_id] = plan
        self._hold_reserved_keys(prefix_keys)
        for dependency_id in dependencies:
            dependency = self._promotion_job_tokens.get(dependency_id)
            if dependency is None:
                self._fail_promotion_plan(req_id, "shared_flight_lost")
                return
            dependency.consumers.add(req_id)
            plan.job_ids.add(dependency_id)

        tier, tier_keys = next(iter(missing_by_tier.items()))
        victim_spec = self.primary_tier.prepare_read(
            offer.victim_keys,
            scan.req_context,
        )
        job_id = self._next_job_id()
        metadata = JobMetadata(
            job_id=job_id,
            keys=tier_keys,
            block_ids=np.asarray([], dtype=np.int64),
            is_promotion=True,
            req_context=scan.req_context,
        )
        token = _PromotionJobToken(
            req_id=req_id,
            keys=tuple(tier_keys),
            tier=tier,
            consumers={req_id},
            flight_generation=self._next_flight_generation(),
            source_slot_offer=offer,
        )
        self._transfer_jobs[job_id] = metadata
        self._promotion_job_tokens[job_id] = token
        plan.job_ids.add(job_id)
        self._hold_reserved_keys(token.keys)
        for key in tier_keys:
            self._promotion_key_jobs[key] = job_id
        try:
            token.exchange_blocks = tier.submit_source_slot_exchange(
                metadata,
                offer.victim_keys,
                victim_spec.block_ids,
            )
        except Exception:
            self._transfer_jobs.pop(job_id, None)
            self._promotion_job_tokens.pop(job_id, None)
            plan.job_ids.discard(job_id)
            self._release_reserved_keys(token.keys)
            for key in tier_keys:
                self._promotion_key_jobs.pop(key, None)
            self.primary_tier.complete_read(offer.victim_keys, scan.req_context)
            self._record_source_slot_exchange(
                token,
                actual_evicted_blocks=0,
                success=False,
                failure_code="submission_failed",
            )
            self._fail_promotion_plan(req_id, "ssd_exchange_submit_failed")
            raise
        self._saver_metrics.record(
            "promotion_plan_reserved",
            success=True,
            request_id=req_id,
            prefix_blocks=len(prefix_keys),
            fresh_physical_blocks=len(tier_keys),
            coalesced_blocks=sum(len(keys) for keys in dependencies.values()),
        )

    def _reserve_scan(
        self,
        scan: _PromotionScan,
        now_ns: int | None = None,
        retained_scans: int = 0,
    ) -> bool:
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        req_id = scan.req_context.req_id
        if req_id in self._promotion_plans or req_id in self._promotion_bypass:
            return True
        prefix_keys = set(scan.keys)
        if not prefix_keys:
            return True
        capacity = int(getattr(self.primary_tier, "capacity_blocks", 0))
        if len(prefix_keys) > capacity:
            self._mark_promotion_bypass(req_id, "prefix_exceeds_cpu_capacity")
            return True
        ready, missing_by_tier, dependencies, pending, absent = (
            self._reclassify_promotion_prefix(scan)
        )
        if pending or absent:
            self._mark_promotion_bypass(req_id, "source_unavailable")
            return True
        missing_keys = list(dict.fromkeys(
            key for keys in missing_by_tier.values() for key in keys
        ))
        dependency_keys = list(dict.fromkeys(
            key for keys in dependencies.values() for key in keys
        ))
        load_keys = list(dict.fromkeys([*missing_keys, *dependency_keys]))
        if not load_keys:
            self._direct_ready_prefix_positions[req_id] = (
                self._logical_position_by_key(
                    scan.keys, scan.logical_position_base
                ),
                scan.initial_prefill,
            )
            return True
        self._direct_ready_prefix_positions.pop(req_id, None)
        dependency_tiers = {
            self._promotion_job_tokens[job_id].tier
            for job_id in dependencies if job_id in self._promotion_job_tokens
        }
        if len(set(missing_by_tier) | dependency_tiers) != 1:
            self._mark_promotion_bypass(req_id, "mixed_secondary_tiers")
            return True
        decision = self._coordinator.decide_load(
            load_keys[0],
            saved_tokens=len({bytes(key[:-4]) for key in prefix_keys})
            * self._saver_hash_block_size,
            req_id=req_id,
            physical_blocks=len(load_keys),
        )
        if not decision.admit:
            self._mark_promotion_bypass(req_id, f"policy_{decision.reason}")
            return True
        if (
            len(self._promotion_plans) + retained_scans
            >= self._promotion_max_owners
        ):
            self._mark_promotion_bypass(req_id, "owner_unavailable")
            return True
        if any(not self._tier_read_slot_available(tier) for tier in missing_by_tier):
            self._mark_promotion_bypass(req_id, "ssd_read_unavailable")
            return True
        ready_keys = [key for key in scan.keys if key in ready]
        if ready_keys:
            self.primary_tier.prepare_read(ready_keys, scan.req_context)
        reserve = None
        if missing_keys:
            reserve = (
                self.primary_tier.reserve_promotion(missing_keys, scan.req_context)
                if isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager)
                else self.primary_tier.prepare_write(missing_keys, scan.req_context)
            )
        if missing_keys and reserve is None:
            offer = (
                self.primary_tier.pop_promotion_source_slot_offer()
                if isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager)
                else None
            )
            destructive = bool(
                offer is not None
                and self._promotion_destructive_threshold_blocks
                and offer.initial_safe_blocks == 0
                and len(offer.exchange_keys) > 0
                and len(offer.exchange_keys) == offer.required_victims
            )
            if destructive:
                reserve = self.primary_tier.reserve_promotion_destructive(
                    missing_keys,
                    scan.req_context,
                )
                if reserve is not None:
                    self._saver_metrics.record(
                        "promotion_destructive_reservation",
                        success=True,
                        request_id=req_id,
                        incoming_ssd_blocks=len(missing_keys),
                        evicted_cpu_blocks=len(reserve.evicted_keys),
                        required_victims=offer.required_victims,
                        exchange_blocks_avoided=len(offer.exchange_keys),
                        selection_guard="cold_one_shot_reuse_prefix",
                        threshold_blocks=(
                            self._promotion_destructive_threshold_blocks
                        ),
                    )
            if (
                reserve is None
                and offer is not None
                and len(missing_by_tier) == 1
            ):
                self._start_source_slot_exchange(
                    scan,
                    prefix_keys=prefix_keys,
                    ready_keys=ready_keys,
                    load_keys=load_keys,
                    missing_by_tier=missing_by_tier,
                    dependencies=dependencies,
                    offer=offer,
                    now_ns=now_ns,
                )
                return True
            if reserve is None:
                if ready_keys:
                    self.primary_tier.complete_read(
                        ready_keys, scan.req_context
                    )
                # Existing promotion jobs cannot create capacity for this
                # unrelated request without first allowing scheduler progress.
                # Retaining the scan here convoyed recompute-capable requests
                # behind another owner's CPU/SSD transfer.
                self._mark_promotion_bypass(req_id, "cpu_allocation_busy")
                return True
        allocated = list(reserve.keys_to_store) if reserve is not None else []
        if set(allocated) != set(missing_keys):
            if allocated:
                self.primary_tier.complete_write(allocated, scan.req_context, False)
            if ready_keys:
                self.primary_tier.complete_read(ready_keys, scan.req_context)
            self._mark_promotion_bypass(req_id, "cpu_allocation_incomplete")
            return True
        block_ids = (
            dict(zip(allocated, reserve.store_spec.block_ids))
            if reserve is not None else {}
        )
        plan = _PromotionPlan(
            req_context=scan.req_context,
            initial_prefill=scan.initial_prefill,
            prefix_keys=prefix_keys,
            pinned_keys=set(ready_keys),
            pending_keys=set(load_keys),
            secondary_keys=set(load_keys),
            logical_position_by_key=self._logical_position_by_key(
                scan.keys, scan.logical_position_base
            ),
            allocated_keys=tuple(allocated),
            last_progress_ns=now_ns,
        )
        self._promotion_plans[req_id] = plan
        self._hold_reserved_keys(prefix_keys)
        for job_id in dependencies:
            token = self._promotion_job_tokens.get(job_id)
            if token is None:
                self._fail_promotion_plan(req_id, "shared_flight_lost")
                return True
            token.consumers.add(req_id)
            plan.job_ids.add(job_id)
        for tier, tier_keys in missing_by_tier.items():
            job_id = self._next_job_id()
            metadata = JobMetadata(
                job_id=job_id,
                keys=tier_keys,
                block_ids=np.asarray(
                    [block_ids[key] for key in tier_keys], dtype=np.int64
                ),
                is_promotion=True,
                req_context=scan.req_context,
            )
            token = _PromotionJobToken(
                req_id=req_id, keys=tuple(tier_keys), tier=tier,
                consumers={req_id},
                flight_generation=self._next_flight_generation(),
            )
            self._transfer_jobs[job_id] = metadata
            self._promotion_job_tokens[job_id] = token
            plan.job_ids.add(job_id)
            self._hold_reserved_keys(token.keys)
            for key in tier_keys:
                self._promotion_key_jobs[key] = job_id
            try:
                tier.submit_load(metadata)
            except Exception:
                self._transfer_jobs.pop(job_id, None)
                self._promotion_job_tokens.pop(job_id, None)
                plan.job_ids.discard(job_id)
                self._release_reserved_keys(token.keys)
                for key in token.keys:
                    self._promotion_key_jobs.pop(key, None)
                self.primary_tier.complete_write(token.keys, plan.req_context, False)
                self._fail_promotion_plan(req_id, "ssd_load_submit_failed")
                raise
        self._saver_metrics.record(
            "promotion_plan_reserved", success=True, request_id=req_id,
            prefix_blocks=len(prefix_keys), fresh_physical_blocks=len(missing_keys),
            coalesced_blocks=len(dependency_keys),
        )
        return True

    def _finalize_promotion_scans(self) -> None:
        retained_scans = 0
        for req_id, scan in tuple(self._promotion_scans.items()):
            if self._reserve_scan(scan, retained_scans=retained_scans):
                self._promotion_scans.pop(req_id, None)
            else:
                retained_scans += 1

    def _native_run_work_state(self) -> dict[str, int]:
        """Return the complete scheduler-owned asynchronous work state."""
        tier_pending_jobs = sum(
            int(tier.stats().get("pending_jobs", 0) or 0)
            for tier in self.secondary_tiers
        )
        active_requests = self._coordinator.active_request_count()
        transfer_jobs = len(self._transfer_jobs)
        primary_inflight_blocks = int(self.primary_tier.has_inflight_blocks())
        promotion_work = sum(
            len(value)
            for value in (
                self._promotion_plans,
                self._promotion_scans,
                self._promotion_job_tokens,
                getattr(self, "_promotion_key_jobs", {}),
                getattr(self, "_promotion_reserved_refs", {}),
            )
        )
        deferred_backing_blocks = 0
        if (
            getattr(self, "_backing_mode", "eager") == "deferred"
            and isinstance(
                self.primary_tier, SAVERPrimaryTierOffloadingManager
            )
        ):
            step_limit = max(
                1, self._backing_step_bytes // self._backing_block_bytes
            )
            deferred_backing_blocks = (
                self.primary_tier.actionable_urgent_backing_blocks(step_limit)
            )
        return {
            "active_requests": active_requests,
            "transfer_jobs": transfer_jobs,
            "tier_pending_jobs": tier_pending_jobs,
            "primary_inflight_blocks": primary_inflight_blocks,
            "promotion_work": promotion_work,
            "deferred_backing_blocks": deferred_backing_blocks,
        }

    def has_pending_work(self) -> bool:
        """Keep vLLM stepping until the final connector work is drained."""

        return any(self._native_run_work_state().values())

    def _maybe_record_native_run_quiescence(self) -> None:
        """Publish one barrier after all request-scoped async work is quiet."""

        work = self._native_run_work_state()
        quiet = not any(work.values())
        if not quiet:
            self._native_run_quiescent = False
            return
        if self._native_run_quiescent:
            return
        self._saver_metrics.record(
            "native_run_quiescent",
            success=True,
            **work,
            **self._coordinator.native_run_telemetry_summary(),
        )
        self._native_run_quiescent = True

    def on_schedule_end(self) -> None:
        self._maybe_process_finished_jobs()
        now_ns = time.monotonic_ns()
        for req_id, plan in tuple(self._promotion_plans.items()):
            if now_ns - plan.last_progress_ns >= self._promotion_stall_timeout_ns:
                self._fail_promotion_plan(req_id, "stall_fallback")
        self._finalize_promotion_scans()
        self._processed_jobs_this_step = False
        self._flush_pending_promotions()
        for tier in self.secondary_tiers:
            tier.on_schedule_end()
        self._submit_deferred_backing()
        self._flush_external_lookup_summary()
        self._coordinator.advance_step()
        self._maybe_record_native_run_quiescence()

    def on_new_request(self, req_context: ReqContext):
        self._native_run_quiescent = False
        created = self._coordinator.begin_request(req_context.req_id)
        profile_existed = self._coordinator.has_recompute_profile(
            req_context.req_id
        )
        try:
            self._coordinator.observe_recompute_profile(
                req_context.req_id,
                req_context.kv_transfer_params,
            )
            return super().on_new_request(req_context)
        except BaseException:
            self._coordinator.rollback_request_start(
                req_context.req_id,
                created=created,
                profile_existed=profile_existed,
            )
            raise

    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        key_list = list(keys)
        prepare_started_ns = time.perf_counter_ns() if key_list else None
        scan = self._promotion_scans.pop(req_context.req_id, None)
        direct_ready = self._direct_ready_prefix_positions.pop(
            req_context.req_id, None
        )
        verified_positions = self._external_lookup_batch_positions.pop(
            req_context.req_id, None
        )
        verified_initial_prefill = self._external_lookup_initial_prefills.get(
            req_context.req_id, False
        )
        direct_positions = None if direct_ready is None else direct_ready[0]
        initial_prefill = False if direct_ready is None else direct_ready[1]
        if direct_positions is None and scan is not None:
            direct_positions = self._logical_position_by_key(
                scan.keys, scan.logical_position_base
            )
            initial_prefill = scan.initial_prefill
        lookup_position_base = self._external_lookup_position_bases.pop(
            req_context.req_id, None
        )
        self._external_lookup_initial_prefills.pop(req_context.req_id, None)
        self._external_lookup_verified_positions.pop(
            req_context.req_id, None
        )
        try:
            spec = super().prepare_load(key_list, req_context)
        except Exception:
            self._release_promotion_plan(req_context.req_id, "gpu_load_prepare_failed")
            raise
        plan = self._promotion_plans.get(req_context.req_id)
        positions = self._logical_position_by_key(key_list)
        position_basis = "prepare_key_order"
        verified_complete = (
            verified_positions is not None
            and all(
                isinstance(verified_positions.get(key), int)
                for key in key_list
            )
        )
        if verified_complete:
            positions = {
                key: int(verified_positions[key]) for key in key_list
            }
            position_basis = "verified_lookup_prefix"
            initial_prefill = verified_initial_prefill
        elif verified_positions is not None:
            # Upstream positions are authoritative.  An incomplete or
            # conflicting observed batch must not regain full-prefix status
            # through promotion bookkeeping derived from scan order.
            pass
        elif (
            plan is not None
            and all(key in plan.logical_position_by_key for key in key_list)
        ):
            positions = {
                key: plan.logical_position_by_key[key] for key in key_list
            }
            position_basis = "promotion_plan_prefix"
            initial_prefill = plan.initial_prefill
        elif (
            direct_positions is not None
            and all(key in direct_positions for key in key_list)
        ):
            positions = {key: direct_positions[key] for key in key_list}
            position_basis = "direct_ready_lookup_prefix"
        elif lookup_position_base is not None:
            positions = self._logical_position_by_key(
                key_list, lookup_position_base
            )
            position_basis = "lookup_prefix_base"
            initial_prefill = verified_initial_prefill
        source_by_key: dict[OffloadKey, dict[str, Any]] = {}
        cost_feedback_enabled = bool(
            getattr(
                getattr(self._coordinator, "regret2_engine", None),
                "cost_feedback_enabled",
                False,
            )
        )
        for key in key_list:
            if plan is not None and key in plan.secondary_keys:
                source = plan.ready_source_jobs.get(key)
                if source is not None:
                    source_by_key[key] = {
                        "source": "ssd_promotion",
                        "job_id": source[0],
                        "flight_generation": source[1],
                    }
                    if cost_feedback_enabled:
                        source_by_key[key]["residency_epoch"] = (
                            self._coordinator.resident_epoch("ssd", key)
                        )
            else:
                source_by_key[key] = {"source": "cpu_primary"}
                if cost_feedback_enabled:
                    source_by_key[key]["residency_epoch"] = (
                        self._coordinator.resident_epoch("cpu", key)
                    )
        if key_list:
            self._external_gpu_load_attributions[req_context.req_id] = (
                _ExternalGpuLoadAttribution(
                    source_by_key=source_by_key,
                    logical_position_by_key=positions,
                    position_basis=position_basis,
                    initial_prefill=initial_prefill,
                    prepared_ns=prepare_started_ns,
                )
            )
        self._release_promotion_plan(req_context.req_id, "gpu_load_prepared")
        return spec

    def _commit_completed_ssd_recency(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        attribution: _ExternalGpuLoadAttribution,
    ) -> None:
        groups: dict[int, list[tuple[OffloadKey, dict[str, Any]]]] = {}
        for key in keys:
            if (
                key not in attribution.logical_position_by_key
                or key not in attribution.source_by_key
            ):
                continue
            position = attribution.logical_position_by_key[key]
            groups.setdefault(position, []).append(
                (key, attribution.source_by_key[key])
            )

        expected_groups = int(self._coordinator.expected_kv_groups)
        expected_indices = set(range(expected_groups))
        committed: list[OffloadKey] = []
        for position in sorted(groups, reverse=True):
            group = groups[position]
            if (
                len(group) != expected_groups
                or {int(get_offload_group_idx(key)) for key, _source in group}
                != expected_indices
            ):
                continue
            source_identities = {
                (
                    source.get("source"),
                    source.get("job_id"),
                    source.get("flight_generation"),
                )
                for _key, source in group
            }
            if len(source_identities) != 1:
                continue
            source, job_id, flight_generation = next(iter(source_identities))
            if (
                source != "ssd_promotion"
                or job_id is None
                or flight_generation is None
            ):
                continue
            committed.extend(
                key
                for key, _source in sorted(
                    group,
                    key=lambda item: int(get_offload_group_idx(item[0])),
                )
            )

        if committed:
            applied = self.secondary_tiers[0].touch(committed, req_context)
            if applied:
                self._saver_metrics.record(
                    "ssd_recency_committed",
                    success=True,
                    request_id=req_context.req_id,
                    blocks=applied,
                    logical_blocks=applied // expected_groups,
                )

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        key_list = list(keys)
        super().complete_load(key_list, req_context)
        completed_ns = time.perf_counter_ns()
        attribution = self._external_gpu_load_attributions.pop(
            req_context.req_id, None
        )
        cost_feedback_enabled = bool(
            getattr(
                getattr(self._coordinator, "regret2_engine", None),
                "cost_feedback_enabled",
                False,
            )
        )
        batch_latency_us: float | None = None
        per_physical_key_block_latency_us: float | None = None
        if (
            attribution is not None
            and attribution.prepared_ns is not None
            and key_list
        ):
            batch_latency_us = (
                completed_ns - attribution.prepared_ns
            ) / 1_000.0
            per_physical_key_block_latency_us = (
                batch_latency_us / len(key_list)
            )
        if (
            cost_feedback_enabled
            and per_physical_key_block_latency_us is not None
            and per_physical_key_block_latency_us >= 0
        ):
            cost_by_source: dict[str, float] = {}
            for source in attribution.source_by_key.values():
                source_name = str(source.get("source", ""))
                recovery_cost = cost_by_source.get(source_name)
                if recovery_cost is None:
                    recovery_cost = self._coordinator.record_external_gpu_load_cost(
                        source_name, per_physical_key_block_latency_us
                    )
                    cost_by_source[source_name] = recovery_cost
                source["recovery_cost_us"] = recovery_cost
        if attribution is not None:
            self._commit_completed_ssd_recency(
                key_list,
                req_context,
                attribution,
            )
        if key_list:
            recorded = self._record_external_gpu_load(
                "external_gpu_load_completed",
                req_context.req_id,
                key_list,
                {} if attribution is None else attribution.source_by_key,
                None if attribution is None else attribution.logical_position_by_key,
                "prepare_key_order" if attribution is None else attribution.position_basis,
                batch_latency_us,
                per_physical_key_block_latency_us,
                initial_prefill=(
                    False if attribution is None else attribution.initial_prefill
                ),
            )
            if (
                recorded
                and attribution is not None
                and getattr(self._coordinator, "regret2_engine", None)
                is not None
            ):
                self._coordinator.observe_external_load_feedback(
                    key_list,
                    req_context.req_id,
                    attribution.source_by_key,
                    (
                        None
                        if attribution.position_basis == "prepare_key_order"
                        else attribution.logical_position_by_key
                    ),
                )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        key_list = list(keys)
        if self._backing_mode == "eager" or not self.secondary_tiers:
            super().complete_store(key_list, req_context, success)
        else:
            self.primary_tier.complete_store(key_list, req_context, success)
        if self.secondary_tiers:
            key_ids = [_key_id(key) for key in key_list]
            self._saver_metrics.record(
                "cpu_store_complete",
                request_id=req_context.req_id,
                success=success,
                attempted_blocks=len(key_ids),
                completed_blocks=len(key_ids) if success else 0,
                blocks=len(key_ids) if success else 0,
                attempted_key_ids=key_ids,
                completed_key_ids=key_ids if success else [],
                expected_kv_groups=int(self._coordinator.expected_kv_groups),
            )


    def _submit_deferred_backing(self) -> None:
        if self._backing_mode != "deferred" or not self.secondary_tiers:
            return
        if not isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager):
            return
        promotion_plans = getattr(self, "_promotion_plans", {})
        if promotion_plans:
            self._record_backing_deferred(
                "foreground_read_priority",
                pending_reads=0,
                active_promotions=len(promotion_plans),
            )
            return
        pressure = self.primary_tier.cpu_pressure()
        urgent = self._coordinator.urgent_backing_keys()
        if pressure <= self._backing_low_watermark:
            self._backing_pressure_active = False
            self._backing_pressure_credit_blocks = 0
            self._backing_pressure_initial_deficit = 0
            self._backing_pressure_best_deficit = 0
            if not urgent:
                return
        elif (
            not urgent
            and pressure < self._backing_high_watermark
            and not self._backing_pressure_active
        ):
            return
        active_requests = self._coordinator.active_request_count()
        if not urgent and active_requests > self._backing_max_active_requests:
            self._record_backing_deferred(
                "foreground_request_budget",
                active_requests=active_requests,
                limit=self._backing_max_active_requests,
            )
            return
        tier_stats = [
            tier.stats() if hasattr(tier, "stats") else {}
            for tier in self.secondary_tiers
        ]
        for stats in tier_stats:
            self._coordinator.update_ssd_stats(stats)
        pending_reads = sum(
            int(stats.get("pending_read_jobs", 0) or 0) for stats in tier_stats
        )
        pending_writes = sum(
            int(stats.get("pending_write_jobs", 0) or 0) for stats in tier_stats
        )
        pending_writes = max(
            pending_writes,
            sum(
                not metadata.is_promotion
                for metadata in self._transfer_jobs.values()
            ),
        )
        if pending_reads:
            self._record_backing_deferred(
                "foreground_read_priority",
                pending_reads=pending_reads,
                active_promotions=0,
            )
            return
        if pending_writes >= self._backing_max_inflight_jobs:
            self._record_backing_deferred(
                "write_job_budget",
                pending_writes=pending_writes,
                limit=self._backing_max_inflight_jobs,
            )
            return
        entered_pressure_episode = (
            pressure >= self._backing_high_watermark
            and not self._backing_pressure_active
        )
        if pressure >= self._backing_high_watermark:
            self._backing_pressure_active = True
        resident, inflight = self._coordinator.backing_reserve_counts()
        target = self.primary_tier.backing_reserve_target(
            self._backing_reserve_ratio
        )
        reported_ssd_capacity_blocks = sum(
            max(
                0,
                int(stats.get("capacity_blocks", 0) or 0)
                or (
                    max(0, int(stats.get("capacity_bytes", 0) or 0))
                    // self._backing_block_bytes
                ),
            )
            for stats in tier_stats
        )
        ssd_capacity_blocks = reported_ssd_capacity_blocks or target
        target = min(target, ssd_capacity_blocks)
        reserve_needed = max(0, target - resident - inflight)
        step_limit = max(1, self._backing_step_bytes // self._backing_block_bytes)
        if entered_pressure_episode:
            self._backing_pressure_episode += 1
            self._backing_pressure_initial_deficit = reserve_needed
            self._backing_pressure_best_deficit = reserve_needed
            self._backing_pressure_credit_blocks = min(
                reserve_needed,
                ssd_capacity_blocks,
                step_limit,
            )
            self._saver_metrics.record(
                "ssd_backing_pressure_episode",
                success=True,
                episode=self._backing_pressure_episode,
                credit_blocks=self._backing_pressure_credit_blocks,
                reserve_needed_blocks=reserve_needed,
                reserve_target_blocks=target,
                ssd_capacity_blocks=ssd_capacity_blocks,
            )
        elif self._backing_pressure_active:
            self._backing_pressure_best_deficit = min(
                self._backing_pressure_best_deficit,
                reserve_needed,
            )
        if not urgent and (
            not self._backing_pressure_active or reserve_needed == 0
        ):
            return
        if not urgent and self._backing_pressure_credit_blocks <= 0:
            no_net_gain = (
                reserve_needed > 0
                and self._backing_pressure_best_deficit
                >= self._backing_pressure_initial_deficit
            )
            self._record_backing_deferred(
                (
                    "ssd_reserve_no_net_gain"
                    if no_net_gain
                    else "pressure_episode_budget"
                ),
                episode=self._backing_pressure_episode,
                reserve_needed_blocks=reserve_needed,
                reserve_target_blocks=target,
            )
            return
        max_blocks = min(
            step_limit,
            max(len(urgent), reserve_needed)
            if urgent
            else min(reserve_needed, self._backing_pressure_credit_blocks),
        )
        keys = self.primary_tier.deferred_backing_candidates(
            max_blocks=max_blocks,
            urgent=urgent,
        )
        if not keys:
            return
        submitted: list[OffloadKey] = []
        for tier in self.secondary_tiers:
            primary_spec = self.primary_tier.prepare_read(
                keys,
                self._backing_context,
            )
            job_id = self._next_job_id()
            metadata = JobMetadata(
                job_id=job_id,
                keys=keys,
                block_ids=np.asarray(primary_spec.block_ids, dtype=np.int64),
                is_promotion=False,
                req_context=self._backing_context,
            )
            self._transfer_jobs[job_id] = metadata
            try:
                tier.submit_store(metadata)
            except Exception:
                self._transfer_jobs.pop(job_id, None)
                self.primary_tier.complete_read(keys, self._backing_context)
                for key in keys:
                    self._coordinator.mark_ssd_result(key, success=False)
                raise
            submitted.extend(keys)
        if not urgent:
            self._backing_pressure_credit_blocks = max(
                0,
                self._backing_pressure_credit_blocks - len(submitted),
            )
        self._backing_defer_reason = None
        self._saver_metrics.record(
            "ssd_backing_submitted",
            success=True,
            blocks=len(submitted),
            bytes=len(submitted) * self._backing_block_bytes,
            reason="urgent" if urgent else "high_watermark",
            cpu_pressure=pressure,
            reserve_resident_blocks=resident,
            reserve_inflight_blocks=inflight,
            reserve_target_blocks=target,
            active_requests=active_requests,
            pending_write_jobs=pending_writes,
            pressure_episode=self._backing_pressure_episode,
            pressure_credit_remaining_blocks=self._backing_pressure_credit_blocks,
        )

    def _record_backing_deferred(self, reason: str, **fields: Any) -> None:
        if self._backing_defer_reason == reason:
            return
        self._backing_defer_reason = reason
        self._saver_metrics.record(
            "ssd_backing_deferred",
            success=True,
            reason=reason,
            **fields,
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        req_id = req_context.req_id
        self._release_promotion_plan(req_id, "request_finished")
        super().on_request_finished(req_context)
        self._promotion_bypass.discard(req_id)
        self._promotion_scans.pop(req_id, None)
        self._external_lookup_position_bases.pop(req_id, None)
        self._external_lookup_initial_prefills.pop(req_id, None)
        self._external_lookup_verified_positions.pop(req_id, None)
        self._external_lookup_batch_positions.pop(req_id, None)
        self._direct_ready_prefix_positions.pop(req_id, None)
        self._external_gpu_load_attributions.pop(req_id, None)
        self._maybe_record_native_run_quiescence()

    def _clear_pending_load_submissions(self) -> None:
        for pending_by_request in self._pending_load_submissions.values():
            for pending in pending_by_request.values():
                self.primary_tier.complete_write(
                    pending.keys,
                    pending.req_context,
                    False,
                )
        self._pending_load_submissions.clear()

    def _clear_transfer_state(self) -> None:
        """Release manager-owned references after a tier has stopped."""
        for job_id, metadata in tuple(self._transfer_jobs.items()):
            if metadata.is_promotion:
                token = self._promotion_job_tokens.pop(job_id, None)
                if token is not None:
                    self._release_reserved_keys(token.keys)
                    for key in token.keys:
                        if self._promotion_key_jobs.get(key) == job_id:
                            self._promotion_key_jobs.pop(key, None)
                    if token.source_slot_offer is not None:
                        self.primary_tier.complete_read(
                            token.source_slot_offer.victim_keys,
                            metadata.req_context,
                        )
                    else:
                        self.primary_tier.complete_write(
                            metadata.keys,
                            metadata.req_context,
                            False,
                        )
                else:
                    self.primary_tier.complete_write(
                        metadata.keys,
                        metadata.req_context,
                        False,
                    )
            else:
                self.primary_tier.complete_read(
                    metadata.keys,
                    metadata.req_context,
                )
            self._transfer_jobs.pop(job_id, None)

    @staticmethod
    def _reopened_ssd_tier(
        tier: SAVERSSDSecondaryTier,
        primary_kv_view: memoryview,
        coordinator: SAVERPolicyCoordinator,
    ) -> SAVERSSDSecondaryTier:
        """Reopen one run-scoped SSD tier after its existing shutdown primitive."""
        spec = tier._offloading_spec
        extra = getattr(spec, "extra_config", {})
        slab_path = tier._slab_path
        return SAVERSSDSecondaryTier(
            spec,
            primary_kv_view,
            tier_type=tier.tier_type,
            root_dir=str(slab_path.parent),
            capacity_bytes=int(tier._capacity_bytes),
            n_read_threads=int(extra.get("ssd_read_threads", 0)),
            n_write_threads=int(extra.get("ssd_write_threads", 0)),
            max_pending_read_jobs=int(tier._max_pending_read_jobs),
            max_pending_write_jobs=int(tier._max_pending_write_jobs),
            max_pending_write_bytes=int(tier._max_pending_write_bytes),
            last_copy_admission_enabled=bool(
                tier._last_copy_admission_enabled
            ),
            coordinator=coordinator,
        )

    def reset_cache(self) -> None:
        """Reset CPU/SSD state while leaving GPU reset to native vLLM."""
        for req_id in tuple(self._promotion_plans):
            self._release_promotion_plan(req_id, "external_reset")
        self._clear_pending_load_submissions()

        old_tiers = tuple(self.secondary_tiers)
        for tier in old_tiers:
            if not isinstance(tier, SAVERSSDSecondaryTier):
                raise RuntimeError("SAVER external reset requires the SAVER SSD tier")
            tier.shutdown()
        self._clear_transfer_state()

        self.primary_tier.reset_cache()
        self._promotion_plans.clear()
        self._promotion_scans.clear()
        self._external_lookup_position_bases.clear()
        self._external_lookup_initial_prefills.clear()
        self._external_lookup_verified_positions.clear()
        self._external_lookup_batch_positions.clear()
        self._direct_ready_prefix_positions.clear()
        self._promotion_bypass.clear()
        self._promotion_reserved_refs.clear()
        self._promotion_job_tokens.clear()
        self._promotion_key_jobs.clear()
        self._external_gpu_load_attributions.clear()
        self._external_lookup_summary = {
            "lookups": 0,
            "ready_blocks": 0,
            "ready_tokens": 0,
            "pending": 0,
        }
        self._job_id_counter = 0
        self._next_promotion_flight_generation = 0
        self._processed_jobs_this_step = False
        self._request_level_tiers.clear()
        self._backing_pressure_active = False
        self._backing_pressure_episode = 0
        self._backing_pressure_credit_blocks = 0
        self._backing_pressure_initial_deficit = 0
        self._backing_pressure_best_deficit = 0
        self._backing_defer_reason = None
        self._native_run_quiescent = False
        if self.events is not None:
            self.events.clear()

        self.secondary_tiers = [
            self._reopened_ssd_tier(
                tier,
                self.primary_tier.get_kv_memoryview(),
                self._coordinator,
            )
            for tier in old_tiers
        ]

    def shutdown(self) -> None:
        for req_id in tuple(self._promotion_plans):
            self._release_promotion_plan(req_id, "shutdown")
        self._clear_pending_load_submissions()
        for tier in self.secondary_tiers:
            tier.shutdown()
        self._clear_transfer_state()
        self._promotion_plans.clear()
        self._promotion_scans.clear()
        self._external_lookup_position_bases.clear()
        self._external_lookup_initial_prefills.clear()
        self._external_lookup_verified_positions.clear()
        self._external_lookup_batch_positions.clear()
        self._direct_ready_prefix_positions.clear()
        self._promotion_bypass.clear()
        self._promotion_reserved_refs.clear()
        self._promotion_job_tokens.clear()
        self._promotion_key_jobs.clear()
        self._external_gpu_load_attributions.clear()
        self._flush_external_lookup_summary()
        self._coordinator.emit_feature_summary()
        self.primary_tier.shutdown()
        self._saver_metrics.flush()
