"""SAVER scheduler-side primary manager."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from itertools import chain, islice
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
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import JobMetadata
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

from src.saver.engine.tier_joint import (
    TIER_JOINT_CHAIN_SURVIVAL_IDENTITY,
    TierJointIncomingGroup,
    TierJointPlan,
    TierJointPriority,
    TierJointResidentGroup,
    plan_tier_joint_store,
)
from src.saver.engine.tier_exchange import (
    TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY,
    TierExchangeIncomingGroup,
    TierExchangePlan,
    TierExchangeResidentGroup,
    plan_tier_exchange_store,
)

from .policy import SAVERAdvisoryCachePolicy, SAVERPolicyCoordinator
from .metrics import OffloadMetrics


_TIER_JOINT_CANDIDATE_WINDOW_BLOCKS = 64
_TIER_EXCHANGE_CANDIDATE_WINDOW_BLOCKS = 64


@dataclass
class _PromotionScan:
    req_context: ReqContext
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
    prefix_keys: set[OffloadKey]
    pinned_keys: set[OffloadKey]
    pending_keys: set[OffloadKey]
    secondary_keys: set[OffloadKey]
    logical_position_by_key: dict[OffloadKey, int]
    allocated_keys: tuple[OffloadKey, ...]
    started_ns: int
    last_progress_ns: int
    max_ready_blocks: int = 0
    job_ids: set[int] = field(default_factory=set)
    canceled: bool = False
    cancel_reason: str = ""
    ownership_released: bool = False
    job_failed: bool = False
    diagnostic_receipts: dict[Any, Any] = field(default_factory=dict)
    # Source physical flights for CPU-ready keys.  This is transient
    # scheduler-owned attribution only; it neither changes allocation nor
    # makes a CPU-ready key an external GPU hit.
    ready_source_jobs: dict[OffloadKey, tuple[int, int]] = field(
        default_factory=dict
    )
    # Explicit keys that were observed immediately after this selected prefix.
    # They are the only safe evidence that a later scheduler step started
    # beyond the plan because vLLM had already covered the prefix locally.
    supersession_keys: set[OffloadKey] = field(default_factory=set)
    any_lookup_seen_this_step: bool = False


@dataclass
class _DiagnosticCandidateBinding:
    request_id: str
    schema: str
    probe_nonce: str
    pair_nonce: str
    pair_index: int
    gpu_local_tokens: int
    require_gpu_local_absent: bool
    bound_ns: int
    failed_reason: str = ""
    preload_gate_passed: bool = False


@dataclass
class _CapacityProbeBinding:
    request_id: str
    schema: str
    run_nonce: str
    prefix_index: int
    capacity_role: str
    prompt_tokens: int
    prompt_token_ids_sha256: str
    gpu_local_tokens: int
    bound_ns: int
    failed_reason: str = ""
    progress_tick_recorded: bool = False


@dataclass
class _CapacityPreparedLoad:
    request_id: str
    key_set: set[OffloadKey]
    evidence_fields: dict[str, Any]
    failure_code: str = ""


@dataclass
class _ExternalGpuLoadAttribution:
    source_by_key: dict[OffloadKey, dict[str, Any]]
    logical_position_by_key: dict[OffloadKey, int]
    position_basis: str


@dataclass(frozen=True)
class _CapacityStoreManifest:
    request_id: str
    requested_key_ids: tuple[str, ...]
    selected_key_ids: tuple[str, ...]
    failure_code: str = ""


@dataclass
class _PromotionWaitState:
    """Immutable-deadline state for a request waiting to reserve promotion CPU.

    This is deliberately separate from ``_PromotionPlan``: a queued request has
    not acquired allocator, read, or temporary-ready-pin ownership yet.  The
    deadline can only move earlier after a reason changes, so queue retries
    cannot turn into an unbounded deferred state.
    """

    entered_ns: int
    deadline_ns: int
    budget_ns: int | None = None
    recompute_cost_us: float | None = None
    load_cost_us: float | None = None
    predicted_wait_us: float | None = None
    attempt: int = 0
    queue_position: int = 0
    reason: str = "queue_entered"
    last_recorded_reason: str | None = None
    terminal_reason: str | None = None
    policy_load_admit: bool | None = None
    policy_load_reason: str | None = None
    # Shadow-only observations, kept per bounded waiter rather than as a
    # process-wide key history.
    last_resource_blocked_reason: str | None = None
    shadow_zero_increment_recorded: bool = False


@dataclass
class _ReadyPrefixFallback:
    """CPU-ready prefix preserved when promotion fails before any I/O starts."""

    req_context: ReqContext
    keys: tuple[OffloadKey, ...]
    key_set: set[OffloadKey]
    pinned_keys: tuple[OffloadKey, ...]
    pins_released: bool = False
    invalidated: bool = False


@dataclass
class _PromotionJobToken:
    req_id: str
    keys: tuple[OffloadKey, ...]
    tier: Any
    consumers: set[str] = field(default_factory=set)
    state: str = "running"
    cancel_reason: str = ""
    flight_generation: int = 0


def _key_id(key: OffloadKey) -> str:
    return f"{get_offload_block_hash(key).hex()}:g{int(get_offload_group_idx(key))}"


@dataclass(frozen=True)
class _TierJointStoreProposal:
    plan: TierJointPlan | None
    incoming_keys: tuple[OffloadKey, ...]
    incoming_groups: tuple[dict[str, Any], ...]
    baseline_accepted_keys: tuple[OffloadKey, ...]
    baseline_victim_keys: tuple[OffloadKey, ...]
    candidate_window_entries: int
    candidate_window_truncated: bool
    fallback_reason: str | None = None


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
        metrics_mode: str,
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
            mode=metrics_mode,
        )
        if policy_mode in {"saver", "pace", "chain", "lru"}:
            self._policy = SAVERAdvisoryCachePolicy(
                cache_capacity=self._num_blocks,
                coordinator=coordinator,
            )
        elif policy_mode != "arc":
            raise ValueError("policy_mode must be saver, pace, chain, lru, or arc")
        else:
            from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy

            self._policy = ARCCachePolicy(cache_capacity=self._num_blocks)
        self._recent_store_blocks = 0
        self._backing_burst_ewma = 0.0
        self._backing_group_defer_signature: tuple[str, int, int] | None = None
        self._tier_joint_plan_seq = 0

    def _tier_exchange_enabled(self) -> bool:
        return bool(
            self._policy_mode == "chain"
            and self._coordinator.ssd_enabled
            and self._coordinator.backing_mode == "deferred"
            and self._coordinator.store_admission_mode == "adaptive"
            and isinstance(self._policy, SAVERAdvisoryCachePolicy)
        )

    @staticmethod
    def _tier_exchange_protected(signals: Iterable[Any]) -> bool:
        return any(
            int(item.request_seen_count) >= 2
            or int(item.reuse_count) > 0
            or bool(item.ssd_resident)
            for item in signals
        )

    def _plan_tier_exchange_store(
        self, key_list: list[OffloadKey]
    ) -> TierExchangePlan:
        expected_groups = int(self._coordinator.expected_kv_groups)
        incoming_by_content: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in key_list:
            incoming_by_content.setdefault(
                self._coordinator.content_id(key), []
            ).append(key)

        incoming_rows: list[
            tuple[bool, bool, tuple[OffloadKey, ...], list[Any]]
        ] = []
        for group_keys in incoming_by_content.values():
            ordered = tuple(
                sorted(group_keys, key=lambda key: int(get_offload_group_idx(key)))
            )
            snapshots = [self._coordinator.snapshot(key) for key in ordered]
            complete = (
                len(ordered) == expected_groups
                and {int(get_offload_group_idx(key)) for key in ordered}
                == set(range(expected_groups))
            )
            resident_count = sum(self._policy.get(key) is not None for key in ordered)
            mixed_residency = resident_count not in {0, expected_groups}
            incoming_rows.append(
                (
                    complete,
                    mixed_residency,
                    ordered,
                    snapshots,
                )
            )

        incoming: list[TierExchangeIncomingGroup] = []
        for complete, mixed, keys, snapshots in incoming_rows:
            if not complete or mixed:
                break
            resident = all(self._policy.get(key) is not None for key in keys)
            incoming.append(
                TierExchangeIncomingGroup(
                    keys=keys,
                    new_keys=() if resident else keys,
                    protected=self._tier_exchange_protected(snapshots),
                )
            )

        offered = set(key_list)
        resident_window = tuple(
            islice(
                self._policy.blocks.items(),
                _TIER_EXCHANGE_CANDIDATE_WINDOW_BLOCKS,
            )
        )
        residents_by_content: OrderedDict[
            bytes, list[tuple[OffloadKey, Any]]
        ] = OrderedDict()
        for key, block in resident_window:
            residents_by_content.setdefault(
                self._coordinator.content_id(key), []
            ).append((key, block))

        residents: list[TierExchangeResidentGroup] = []
        for entries in residents_by_content.values():
            ordered_entries = sorted(
                entries,
                key=lambda item: int(get_offload_group_idx(item[0])),
            )
            keys = tuple(key for key, _block in ordered_entries)
            if (
                len(keys) != expected_groups
                or {int(get_offload_group_idx(key)) for key in keys}
                != set(range(expected_groups))
                or any(block.ref_cnt != 0 for _key, block in ordered_entries)
                or any(key in offered for key in keys)
            ):
                continue
            snapshots = [
                self._coordinator.snapshot(key, ref_count=block.ref_cnt)
                for key, block in ordered_entries
            ]
            residents.append(
                TierExchangeResidentGroup(
                    keys=keys,
                    protected=self._tier_exchange_protected(snapshots),
                    ssd_backed=all(item.ssd_resident for item in snapshots),
                )
            )

        return plan_tier_exchange_store(
            incoming=tuple(incoming),
            residents_lru=tuple(residents),
            free_blocks=self._get_num_free_blocks(),
            expected_group_size=expected_groups,
        )

    @staticmethod
    def _tier_joint_priority(signals: Any) -> TierJointPriority:
        return TierJointPriority(
            reuse_count=max(0, int(signals.reuse_count)),
            request_seen_count=max(0, int(signals.request_seen_count)),
            access_count=max(0, int(signals.access_count)),
            dependent_count=max(0, int(signals.dependent_count)),
        )

    def _plan_tier_joint_store(
        self, key_list: list[OffloadKey]
    ) -> _TierJointStoreProposal:
        if not isinstance(self._policy, SAVERAdvisoryCachePolicy):
            return _TierJointStoreProposal(
                plan=None,
                incoming_keys=tuple(key_list),
                incoming_groups=(),
                baseline_accepted_keys=(),
                baseline_victim_keys=(),
                candidate_window_entries=0,
                candidate_window_truncated=False,
                fallback_reason="advisory_policy_unavailable",
            )
        expected_groups = int(self._coordinator.expected_kv_groups)
        incoming_by_content: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in key_list:
            incoming_by_content.setdefault(
                self._coordinator.content_id(key), []
            ).append(key)

        incoming: list[TierJointIncomingGroup] = []
        incoming_rows: list[dict[str, Any]] = []
        fallback_reason: str | None = None
        for group_keys in incoming_by_content.values():
            ordered_keys = tuple(
                sorted(group_keys, key=lambda key: int(get_offload_group_idx(key)))
            )
            complete = (
                len(ordered_keys) == expected_groups
                and {
                    int(get_offload_group_idx(key)) for key in ordered_keys
                }
                == set(range(expected_groups))
            )
            resident = tuple(
                key for key in ordered_keys if self._policy.get(key) is not None
            )
            snapshots = [self._coordinator.snapshot(key) for key in ordered_keys]
            token_start = min(
                (signals.token_start for signals in snapshots), default=0
            )
            incoming_rows.append(
                {
                    "token_start": token_start,
                    "complete": complete,
                    "keys": ordered_keys,
                }
            )
            if not complete:
                fallback_reason = fallback_reason or "incomplete_incoming_group"
                continue
            if resident and len(resident) != expected_groups:
                fallback_reason = fallback_reason or "mixed_residency_group"
                continue
            priority = min(
                self._tier_joint_priority(signals) for signals in snapshots
            )
            incoming.append(
                TierJointIncomingGroup(
                    keys=ordered_keys,
                    new_keys=() if resident else ordered_keys,
                    token_start=token_start,
                    priority=priority,
                )
            )
        incoming.sort(key=lambda group: group.token_start)
        incoming_rows.sort(key=lambda row: int(row["token_start"]))

        protected = set(key_list)
        resident_window = tuple(
            islice(
                self._policy.blocks.items(),
                _TIER_JOINT_CANDIDATE_WINDOW_BLOCKS,
            )
        )
        baseline_new_keys = tuple(
            key for key in key_list if self._policy.get(key) is None
        )
        baseline_required_victims = max(
            0,
            len(baseline_new_keys) - self._get_num_free_blocks(),
        )
        baseline_candidates = tuple(
            key
            for key, block in resident_window
            if block.ref_cnt == 0 and key not in protected
        )
        baseline_victims = baseline_candidates[:baseline_required_victims]
        baseline_accepted = (
            tuple(key_list)
            if len(baseline_victims) == baseline_required_victims
            else ()
        )
        residents_by_content: OrderedDict[
            bytes, list[tuple[OffloadKey, Any]]
        ] = OrderedDict()
        for key, block in resident_window:
            residents_by_content.setdefault(
                self._coordinator.content_id(key), []
            ).append((key, block))

        residents: list[TierJointResidentGroup] = []
        for group_entries in residents_by_content.values():
            ordered_entries = sorted(
                group_entries,
                key=lambda item: int(get_offload_group_idx(item[0])),
            )
            group_keys = tuple(key for key, _block in ordered_entries)
            complete = (
                len(group_keys) == expected_groups
                and {
                    int(get_offload_group_idx(key)) for key in group_keys
                }
                == set(range(expected_groups))
            )
            snapshots = [
                self._coordinator.snapshot(key, ref_count=block.ref_cnt)
                for key, block in ordered_entries
            ]
            residents.append(
                TierJointResidentGroup(
                    keys=group_keys,
                    ref_counts=tuple(
                        int(block.ref_cnt) for _key, block in ordered_entries
                    ),
                    protected=(
                        not complete or any(key in protected for key in group_keys)
                    ),
                    priority=(
                        min(
                            self._tier_joint_priority(signals)
                            for signals in snapshots
                        )
                        if snapshots
                        else TierJointPriority(0, 0, 0, 0)
                    ),
                )
            )

        plan = (
            None
            if fallback_reason is not None
            else plan_tier_joint_store(
                incoming=tuple(incoming),
                residents_lru=tuple(residents),
                free_blocks=self._get_num_free_blocks(),
                expected_group_size=expected_groups,
                block_tokens=self._hash_block_size,
                candidate_window_blocks=_TIER_JOINT_CANDIDATE_WINDOW_BLOCKS,
            )
        )
        if plan is None and fallback_reason is None:
            fallback_reason = "unsafe_planner_geometry"
        return _TierJointStoreProposal(
            plan=plan,
            incoming_keys=tuple(key_list),
            incoming_groups=tuple(incoming_rows),
            baseline_accepted_keys=baseline_accepted,
            baseline_victim_keys=baseline_victims,
            candidate_window_entries=len(resident_window),
            candidate_window_truncated=(
                len(self._policy.blocks) > len(resident_window)
            ),
            fallback_reason=fallback_reason,
        )

    def _next_tier_joint_plan_id(self) -> str:
        sequence = int(getattr(self, "_tier_joint_plan_seq", 0)) + 1
        self._tier_joint_plan_seq = sequence
        return f"tier-joint-{sequence:08d}"

    @staticmethod
    def _tier_joint_selected_prefix(
        proposal: _TierJointStoreProposal,
    ) -> tuple[OffloadKey, ...]:
        if proposal.plan is None:
            return proposal.baseline_accepted_keys
        accepted = set(proposal.plan.accepted_keys)
        return tuple(key for key in proposal.incoming_keys if key in accepted)

    def _record_tier_joint_plan(
        self,
        *,
        plan_id: str,
        request_id: str,
        proposal: _TierJointStoreProposal,
    ) -> None:
        accepted = self._tier_joint_selected_prefix(proposal)
        accepted_set = set(accepted)
        rejected = tuple(
            key for key in proposal.incoming_keys if key not in accepted_set
        )
        candidate_victims = (
            proposal.plan.victim_keys if proposal.plan is not None else ()
        )
        expected_groups = int(self._coordinator.expected_kv_groups)
        accepted_groups = len(accepted) // max(1, expected_groups)
        rejected_groups = len(rejected) // max(1, expected_groups)
        fields: dict[str, Any] = {
            "candidate_identity": TIER_JOINT_CHAIN_SURVIVAL_IDENTITY,
            "plan_id": plan_id,
            "request_id": request_id,
            "fallback": proposal.plan is None,
            "reason": proposal.fallback_reason or "joint_plan_selected",
            "expected_kv_groups": expected_groups,
            "incoming_blocks": len(proposal.incoming_keys),
            "incoming_group_count": len(proposal.incoming_groups),
            "baseline_accepted_blocks": len(proposal.baseline_accepted_keys),
            "baseline_victim_blocks": len(proposal.baseline_victim_keys),
            "accepted_blocks": len(accepted),
            "accepted_group_count": accepted_groups,
            "rejected_blocks": len(rejected),
            "rejected_group_count": rejected_groups,
            "admitted_group_count": accepted_groups,
            "dropped_group_count": rejected_groups,
            "candidate_victim_blocks": len(candidate_victims),
            "candidate_window_limit": _TIER_JOINT_CANDIDATE_WINDOW_BLOCKS,
            "candidate_window_entries": proposal.candidate_window_entries,
            "candidate_window_truncated": proposal.candidate_window_truncated,
        }
        if getattr(self._metrics, "mode", "summary") == "diagnostic":
            fields.update(
                {
                    "incoming_key_ids": [
                        _key_id(key) for key in proposal.incoming_keys
                    ],
                    "incoming_groups": [
                        {
                            "token_start": int(group["token_start"]),
                            "complete": bool(group["complete"]),
                            "key_ids": [
                                _key_id(key) for key in group["keys"]
                            ],
                        }
                        for group in proposal.incoming_groups
                    ],
                    "baseline_accepted_key_ids": [
                        _key_id(key) for key in proposal.baseline_accepted_keys
                    ],
                    "baseline_victim_key_ids": [
                        _key_id(key) for key in proposal.baseline_victim_keys
                    ],
                    "accepted_key_ids": [_key_id(key) for key in accepted],
                    "rejected_key_ids": [_key_id(key) for key in rejected],
                    "candidate_victim_key_ids": [
                        _key_id(key) for key in candidate_victims
                    ],
                }
            )
        self._metrics.record("tier_joint_store_plan", **fields)

    def _record_tier_joint_plan_closed(
        self,
        *,
        plan_id: str,
        request_id: str,
        proposal: _TierJointStoreProposal,
        selected: tuple[OffloadKey, ...],
        applied: tuple[OffloadKey, ...],
        stored: tuple[OffloadKey, ...],
        success: bool,
        reason: str,
    ) -> None:
        accepted = self._tier_joint_selected_prefix(proposal)
        rejected_blocks = len(proposal.incoming_keys) - len(accepted)
        expected_groups = max(1, int(self._coordinator.expected_kv_groups))
        fields: dict[str, Any] = {
            "candidate_identity": TIER_JOINT_CHAIN_SURVIVAL_IDENTITY,
            "plan_id": plan_id,
            "request_id": request_id,
            "fallback": proposal.plan is None,
            "reason": reason,
            "success": success,
            "accepted_blocks": len(accepted),
            "rejected_blocks": rejected_blocks,
            "admitted_group_count": len(accepted) // expected_groups,
            "dropped_group_count": rejected_blocks // expected_groups,
            "selected_blocks": len(selected),
            "applied_blocks": len(applied),
            "stored_blocks": len(stored),
        }
        if getattr(self._metrics, "mode", "summary") == "diagnostic":
            fields.update(
                {
                    "selected_key_ids": [_key_id(key) for key in selected],
                    "applied_key_ids": [_key_id(key) for key in applied],
                    "stored_key_ids": [_key_id(key) for key in stored],
                }
            )
        self._metrics.record("tier_joint_store_plan_closed", **fields)

    def _prepare_tier_exchange_store(
        self,
        *,
        plan: TierExchangePlan,
        key_list: list[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        if plan.demote_pending_keys:
            self._coordinator.request_tier_exchange_backing(
                plan.demote_pending_keys,
                req_id=req_context.req_id,
            )
        staged = bool(plan.victim_keys)
        if staged:
            self._policy.stage_tier_exchange_plan_once(plan)
        try:
            result = super().prepare_store(key_list, req_context)
        finally:
            if staged:
                self._policy.discard_tier_exchange_plan()

        actual_evicted = tuple(result.evicted_keys) if result is not None else ()
        applied = result is not None and actual_evicted == plan.victim_keys
        expected_groups = int(self._coordinator.expected_kv_groups)
        self._metrics.record(
            "tier_exchange_store",
            candidate_identity=TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY,
            request_id=req_context.req_id,
            success=bool(applied),
            keep_cpu_groups=plan.accepted_group_count,
            drop_incoming_groups=plan.drop_incoming_group_count,
            drop_resident_groups=(
                plan.drop_resident_group_count if applied else 0
            ),
            demote_pending_groups=plan.demote_pending_group_count,
            demote_applied_groups=(
                plan.demote_applied_group_count if applied else 0
            ),
            stored_groups=(
                len(result.keys_to_store) // expected_groups
                if result is not None
                else 0
            ),
        )
        return result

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
        if (
            self._admission_enabled
            and self._coordinator.store_frontier_mode == "geometric"
            and len(key_list) > self.capacity_blocks
        ):
            # vLLM's primary manager rejects an oversized input atomically.
            # Apply that bound only after admission has retained CPU residents
            # and accepted new keys.  The selected contents form logical
            # [0, K), and every retained content has a complete KV group.
            admitted_by_content: dict[bytes, list[OffloadKey]] = {}
            for key in key_list:
                admitted_by_content.setdefault(
                    self._coordinator.content_id(key), []
                ).append(key)
            admitted_groups = OrderedDict(
                (content_id, admitted_by_content[content_id])
                for content_id in raw_groups
                if content_id in admitted_by_content
            )
            selected_contents: set[bytes] = set()
            selected_blocks = 0
            selection_closed = False
            expected_groups = self._coordinator.expected_kv_groups
            for content_id, group_keys in admitted_groups.items():
                group_indices = {
                    int(get_offload_group_idx(key)) for key in group_keys
                }
                complete_group = (
                    len(group_keys) == expected_groups
                    and group_indices == set(range(expected_groups))
                )
                if (
                    selection_closed
                    or not complete_group
                    or selected_blocks + len(group_keys) > self.capacity_blocks
                ):
                    selection_closed = True
                    continue
                selected_contents.add(content_id)
                selected_blocks += len(group_keys)
            admitted_blocks = len(key_list)
            key_list = [
                key
                for key in key_list
                if self._coordinator.content_id(key) in selected_contents
            ]
            self._metrics.record(
                "store_frontier_capacity_clamp",
                success=True,
                request_id=req_context.req_id,
                reason=(
                    "capacity_too_small"
                    if not selected_contents
                    else "primary_capacity_leading_complete_groups"
                ),
                capacity_blocks=self.capacity_blocks,
                raw_logical_blocks=len(raw_groups),
                raw_physical_blocks=raw_blocks,
                admitted_before_clamp_logical_blocks=len(admitted_groups),
                admitted_before_clamp_physical_blocks=admitted_blocks,
                selected_logical_blocks=len(selected_contents),
                selected_physical_blocks=len(key_list),
                trailing_logical_blocks=(
                    len(admitted_groups) - len(selected_contents)
                ),
                trailing_physical_blocks=admitted_blocks - len(key_list),
                store_frontier_mode=self._coordinator.store_frontier_mode,
                store_frontier_growth_factor=(
                    self._coordinator.store_frontier_growth_factor
                ),
                batched=True,
            )
        tier_exchange_plan: TierExchangePlan | None = None
        tier_joint_proposal: _TierJointStoreProposal | None = None
        tier_joint_plan_id: str | None = None
        if self._tier_exchange_enabled():
            tier_exchange_plan = self._plan_tier_exchange_store(key_list)
            accepted_keys = set(tier_exchange_plan.accepted_keys)
            key_list = [key for key in key_list if key in accepted_keys]
        elif getattr(self, "_policy_mode", None) == "chain" and isinstance(
            self._policy, SAVERAdvisoryCachePolicy
        ):
            tier_joint_proposal = self._plan_tier_joint_store(key_list)
            tier_joint_plan_id = self._next_tier_joint_plan_id()
            self._record_tier_joint_plan(
                plan_id=tier_joint_plan_id,
                request_id=req_context.req_id,
                proposal=tier_joint_proposal,
            )
        if tier_joint_proposal is not None and tier_joint_proposal.plan is not None:
            accepted_keys = set(tier_joint_proposal.plan.accepted_keys)
            key_list = [key for key in key_list if key in accepted_keys]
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
        self._recent_store_blocks = sum(
            self._policy.get(key) is None
            and decisions.get(key) is not None
            and decisions[key].backing_tier is not None
            for key in key_list
        )
        self._backing_burst_ewma = max(
            self._backing_burst_ewma * 0.75,
            self._recent_store_blocks * 0.5,
        )
        if tier_exchange_plan is not None:
            return self._prepare_tier_exchange_store(
                plan=tier_exchange_plan,
                key_list=key_list,
                req_context=req_context,
            )
        if tier_joint_proposal is None:
            return super().prepare_store(key_list, req_context)
        assert tier_joint_plan_id is not None
        tier_joint_plan = tier_joint_proposal.plan
        expected_store_keys = [
            key for key in key_list if self._policy.get(key) is None
        ]
        staged_tier_joint = bool(
            tier_joint_plan is not None and tier_joint_plan.victim_keys
        )
        if staged_tier_joint:
            assert isinstance(self._policy, SAVERAdvisoryCachePolicy)
            assert tier_joint_plan is not None
            self._policy.stage_tier_joint_plan_once(
                tier_joint_plan,
                request_id=req_context.req_id,
            )
        try:
            result = super().prepare_store(key_list, req_context)
        except Exception as exc:
            self._record_tier_joint_plan_closed(
                plan_id=tier_joint_plan_id,
                request_id=req_context.req_id,
                proposal=tier_joint_proposal,
                selected=(
                    tier_joint_plan.victim_keys
                    if tier_joint_plan is not None
                    else ()
                ),
                applied=(),
                stored=(),
                success=False,
                reason=f"upstream_exception:{type(exc).__name__}",
            )
            raise
        finally:
            if staged_tier_joint:
                assert isinstance(self._policy, SAVERAdvisoryCachePolicy)
                self._policy.discard_tier_joint_plan()
        if tier_joint_plan is None:
            fallback_applied = tuple(result.evicted_keys) if result is not None else ()
            fallback_stored = tuple(result.keys_to_store) if result is not None else ()
            self._record_tier_joint_plan_closed(
                plan_id=tier_joint_plan_id,
                request_id=req_context.req_id,
                proposal=tier_joint_proposal,
                selected=fallback_applied,
                applied=fallback_applied,
                stored=fallback_stored,
                success=result is not None,
                reason=(
                    "fallback_applied"
                    if result is not None
                    else "fallback_deferred"
                ),
            )
            return result
        actual_evicted = tuple(result.evicted_keys) if result is not None else ()
        actual_stored = tuple(result.keys_to_store) if result is not None else ()
        success = bool(
            result is not None
            and list(result.keys_to_store) == expected_store_keys
            and actual_evicted == tier_joint_plan.victim_keys
        )
        self._record_tier_joint_plan_closed(
            plan_id=tier_joint_plan_id,
            request_id=req_context.req_id,
            proposal=tier_joint_proposal,
            selected=tier_joint_plan.victim_keys,
            applied=actual_evicted,
            stored=actual_stored,
            success=success,
            reason=("applied" if success else "upstream_plan_mismatch"),
        )
        if result is not None and not success:
            raise RuntimeError("upstream did not apply the tier-joint plan")
        return result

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

    def reset_cache(self) -> None:
        super().reset_cache()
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
        self._backing_burst_ewma = burst * 0.875
        return max(proportional, capped_burst)

    @property
    def capacity_blocks(self) -> int:
        return self._num_blocks

    def reserve_promotion(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """Atomically allocate a complete promotion working set.

        Promotion is a restore operation, not a new-cache admission decision.
        Calling the upstream primary implementation directly preserves its
        all-or-nothing eviction/allocation contract without re-running SAVER's
        store-admission policy on data already accepted into SSD.
        """
        cpu_pressure = 1.0 - self._get_num_free_blocks() / max(1, self._num_blocks)
        self._coordinator.update_cpu_pressure(cpu_pressure)
        return CPUPrimaryTierOffloadingManager.prepare_store(
            self,
            keys,
            req_context,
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


class SAVERTieringOffloadingManager(TieringOffloadingManager):
    """Request-level prefix assembly over vLLM's supported tiering boundary."""

    def __init__(
        self,
        *args,
        metrics_dir: str,
        metrics_run_id: str,
        metrics_mode: str,
        hash_block_size: int,
        promotion_stall_timeout_s: float,
        promotion_queue_hard_timeout_s: float,
        promotion_queue_safety_factor: float,
        promotion_max_waiters: int,
        promotion_max_owners: int,
        promotion_reserve_ratio: float,
        promotion_partial_enabled: bool,
        backing_mode: str,
        backing_high_watermark: float,
        backing_low_watermark: float,
        backing_reserve_ratio: float,
        backing_step_bytes: int,
        backing_block_bytes: int,
        backing_max_active_requests: int,
        backing_max_inflight_jobs: int,
        coordinator: SAVERPolicyCoordinator,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._saver_metrics = OffloadMetrics(
            metrics_dir,
            metrics_run_id,
            "scheduler",
            mode=metrics_mode,
        )
        self._promotion_execution_funnel_enabled = (
            self._saver_metrics.mode == "diagnostic"
        )
        self._saver_hash_block_size = int(hash_block_size)
        self._coordinator = coordinator
        self._promotion_stall_timeout_ns = max(
            1, int(float(promotion_stall_timeout_s) * 1_000_000_000)
        )
        queue_hard_timeout_s = float(promotion_queue_hard_timeout_s)
        queue_max_waiters = int(promotion_max_waiters)
        if queue_hard_timeout_s <= 0.0:
            raise ValueError("promotion_queue_hard_timeout_s must be positive")
        if queue_max_waiters <= 0:
            raise ValueError("promotion_max_waiters must be positive")
        self._promotion_queue_hard_timeout_ns = max(
            1, int(queue_hard_timeout_s * 1_000_000_000)
        )
        self._promotion_queue_safety_factor = float(
            promotion_queue_safety_factor
        )
        self._promotion_max_waiters = queue_max_waiters
        self._promotion_max_owners = max(1, int(promotion_max_owners))
        self._promotion_reserve_ratio = float(promotion_reserve_ratio)
        self._promotion_partial_enabled = bool(promotion_partial_enabled)
        if not 0.0 < self._promotion_reserve_ratio <= 1.0:
            raise ValueError("promotion_reserve_ratio must satisfy 0 < ratio <= 1")
        if self._promotion_queue_safety_factor <= 0.0:
            raise ValueError("promotion_queue_safety_factor must be positive")
        self._promotion_plans: dict[str, _PromotionPlan] = {}
        self._promotion_scans: dict[str, _PromotionScan] = {}
        self._promotion_queue: OrderedDict[str, _PromotionWaitState] = OrderedDict()
        self._promotion_ready_fallbacks: dict[str, _ReadyPrefixFallback] = {}
        self._promotion_bypass: set[str] = set()
        self._promotion_local_prefix_superseded: set[str] = set()
        self._promotion_cutoff_keys: dict[str, set[OffloadKey]] = {}
        self._promotion_reserved_refs: dict[OffloadKey, int] = {}
        self._promotion_job_tokens: dict[int, _PromotionJobToken] = {}
        self._promotion_key_jobs: dict[OffloadKey, int] = {}
        self._next_promotion_flight_generation = 0
        self._gpu_load_secondary_keys: dict[str, set[OffloadKey]] = {}
        self._gpu_load_secondary_positions: dict[
            str, dict[OffloadKey, int]
        ] = {}
        self._gpu_load_secondary_sources: dict[
            str, dict[OffloadKey, tuple[int, int]]
        ] = {}
        if self._promotion_execution_funnel_enabled:
            self._external_gpu_load_attributions: dict[
                str, _ExternalGpuLoadAttribution
            ] = {}
        self._diagnostic_candidates: dict[
            str, _DiagnosticCandidateBinding
        ] = {}
        self._capacity_probe_bindings: dict[
            str, _CapacityProbeBinding
        ] = {}
        self._capacity_prepared_loads: dict[
            str, _CapacityPreparedLoad
        ] = {}
        self._capacity_store_manifests: dict[
            str, _CapacityStoreManifest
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
        self._backing_pressure_active = False
        self._backing_pressure_episode = 0
        self._backing_pressure_credit_blocks = 0
        self._backing_pressure_initial_deficit = 0
        self._backing_pressure_best_deficit = 0
        self._backing_context = ReqContext("__saver_deferred_backing__")
        self._backing_defer_reason: str | None = None

    def bind_diagnostic_candidate(
        self,
        *,
        request_id: str,
        schema: str,
        probe_nonce: str,
        pair_nonce: str,
        pair_index: int,
        gpu_local_tokens: int,
        require_gpu_local_absent: bool,
    ) -> bool:
        """Bind one request to the scheduler's authoritative local-token view."""
        if (
            not request_id
            or schema != "saver.same-boundary-preload.v1"
            or not probe_nonce
            or not pair_nonce
            or isinstance(pair_index, bool)
            or not isinstance(pair_index, int)
            or isinstance(gpu_local_tokens, bool)
            or not isinstance(gpu_local_tokens, int)
            or require_gpu_local_absent is not True
        ):
            raise ValueError("invalid same-boundary diagnostic binding")
        candidate = _DiagnosticCandidateBinding(
            request_id=request_id,
            schema=schema,
            probe_nonce=probe_nonce,
            pair_nonce=pair_nonce,
            pair_index=pair_index,
            gpu_local_tokens=gpu_local_tokens,
            require_gpu_local_absent=require_gpu_local_absent,
            bound_ns=time.monotonic_ns(),
        )
        existing = self._diagnostic_candidates.get(request_id)
        if existing is not None:
            comparable = (
                existing.request_id,
                existing.schema,
                existing.probe_nonce,
                existing.pair_nonce,
                existing.pair_index,
                existing.gpu_local_tokens,
                existing.require_gpu_local_absent,
            )
            incoming = (
                candidate.request_id,
                candidate.schema,
                candidate.probe_nonce,
                candidate.pair_nonce,
                candidate.pair_index,
                candidate.gpu_local_tokens,
                candidate.require_gpu_local_absent,
            )
            if comparable == incoming:
                # vLLM may revisit the connector lookup after the manager has
                # already fail-closed this request.  The same scheduler
                # observation is not new evidence and must not turn the
                # original terminal reason into a synthetic adapter failure.
                return not existing.failed_reason
            if not existing.failed_reason:
                existing.failed_reason = "binding_conflict"
            self._promotion_bypass.add(request_id)
            self._saver_metrics.record(
                "diagnostic_candidate_binding_conflict",
                success=False,
                request_id=request_id,
                failure_code="binding_conflict",
                existing_identity={
                    "schema": existing.schema,
                    "probe_nonce": existing.probe_nonce,
                    "pair_nonce": existing.pair_nonce,
                    "pair_index": existing.pair_index,
                    "gpu_local_tokens": existing.gpu_local_tokens,
                    "require_gpu_local_absent": existing.require_gpu_local_absent,
                },
                incoming_identity={
                    "schema": candidate.schema,
                    "probe_nonce": candidate.probe_nonce,
                    "pair_nonce": candidate.pair_nonce,
                    "pair_index": candidate.pair_index,
                    "gpu_local_tokens": candidate.gpu_local_tokens,
                    "require_gpu_local_absent": candidate.require_gpu_local_absent,
                },
                root_failure_code=existing.failed_reason,
            )
            return False
        if gpu_local_tokens != 0:
            candidate.failed_reason = "gpu_local_tokens_present"
        self._diagnostic_candidates[request_id] = candidate
        self._saver_metrics.record(
            "diagnostic_adapter_attested",
            success=not candidate.failed_reason,
            request_id=request_id,
            evidence_contract=schema,
            probe_nonce=probe_nonce,
            pair_nonce=pair_nonce,
            pair_index=pair_index,
            gpu_local_tokens=gpu_local_tokens,
            require_gpu_local_absent=True,
            failure_code=candidate.failed_reason,
        )
        if candidate.failed_reason:
            raise ValueError(candidate.failed_reason)
        return True

    def reject_diagnostic_candidate(
        self,
        *,
        request_id: str,
        reason: str,
        trusted_contract: dict[str, object] | None = None,
    ) -> None:
        """Record an adapter failure without trusting unverified request data.

        ``trusted_contract`` may only come from the diagnostic connector after
        it has authenticated the complete request contract against this server.
        Bare adapter failures intentionally remain unattributed.
        """
        failure_code = reason
        root_failure_code = ""
        attestation_fields: dict[str, object] = {}
        if request_id:
            existing = self._diagnostic_candidates.get(request_id)
            if existing is not None:
                existing.failed_reason = existing.failed_reason or reason
                failure_code = existing.failed_reason
                root_failure_code = existing.failed_reason
                attestation_fields = {
                    "evidence_contract": existing.schema,
                    "probe_nonce": existing.probe_nonce,
                    "pair_nonce": existing.pair_nonce,
                    "pair_index": existing.pair_index,
                    "require_gpu_local_absent": (
                        existing.require_gpu_local_absent
                    ),
                }
            self._promotion_bypass.add(request_id)
        if not attestation_fields and isinstance(trusted_contract, dict):
            schema = trusted_contract.get("schema")
            role = trusted_contract.get("role")
            probe_nonce = trusted_contract.get("probe_nonce")
            pair_nonce = trusted_contract.get("pair_nonce")
            pair_index = trusted_contract.get("pair_index")
            require_gpu_local_absent = trusted_contract.get(
                "require_gpu_local_absent"
            )
            if (
                set(trusted_contract)
                == {
                    "schema",
                    "role",
                    "probe_nonce",
                    "pair_nonce",
                    "pair_index",
                    "require_gpu_local_absent",
                }
                and schema == "saver.same-boundary-preload.v1"
                and role == "candidate"
                and isinstance(probe_nonce, str)
                and probe_nonce
                and isinstance(pair_nonce, str)
                and pair_nonce
                and isinstance(pair_index, int)
                and not isinstance(pair_index, bool)
                and require_gpu_local_absent is True
            ):
                attestation_fields = {
                    "evidence_contract": schema,
                    "probe_nonce": probe_nonce,
                    "pair_nonce": pair_nonce,
                    "pair_index": pair_index,
                    "require_gpu_local_absent": require_gpu_local_absent,
                }
        self._saver_metrics.record(
            "diagnostic_adapter_attested",
            success=False,
            request_id=request_id,
            failure_code=failure_code,
            adapter_failure_code=reason,
            root_failure_code=root_failure_code,
            **attestation_fields,
        )

    @staticmethod
    def _capacity_binding_fields(
        binding: _CapacityProbeBinding,
    ) -> dict[str, Any]:
        return {
            "request_id": binding.request_id,
            "evidence_contract": binding.schema,
            "run_nonce": binding.run_nonce,
            "prefix_index": binding.prefix_index,
            "capacity_role": binding.capacity_role,
            "gpu_local_tokens": binding.gpu_local_tokens,
            "prompt_tokens": binding.prompt_tokens,
            "prompt_token_ids_sha256": binding.prompt_token_ids_sha256,
        }

    def bind_capacity_probe(
        self,
        *,
        request_id: str,
        schema: str,
        run_nonce: str,
        prefix_index: int,
        capacity_role: str,
        prompt_tokens: int,
        prompt_token_ids_sha256: str,
        gpu_local_tokens: int,
    ) -> bool:
        """Bind the first scheduler-local boundary for one capacity request."""
        valid_digest = (
            isinstance(prompt_token_ids_sha256, str)
            and len(prompt_token_ids_sha256) == 64
            and all(
                character in "0123456789abcdef"
                for character in prompt_token_ids_sha256
            )
        )
        if (
            not request_id
            or schema != "saver.capacity-boundary.v1"
            or not run_nonce
            or isinstance(prefix_index, bool)
            or not isinstance(prefix_index, int)
            or prefix_index < 0
            or capacity_role
            not in {"materialize", "reference", "recovery", "progress"}
            or isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens <= 0
            or isinstance(gpu_local_tokens, bool)
            or not isinstance(gpu_local_tokens, int)
            or gpu_local_tokens < 0
            or gpu_local_tokens > prompt_tokens
            or gpu_local_tokens % self._saver_hash_block_size != 0
            or (
                capacity_role == "materialize"
                and gpu_local_tokens != 0
            )
            or (
                capacity_role == "progress"
                and (prompt_tokens != 1 or gpu_local_tokens != 0)
            )
            or not valid_digest
        ):
            raise ValueError("invalid capacity boundary binding")
        candidate = _CapacityProbeBinding(
            request_id=request_id,
            schema=schema,
            run_nonce=run_nonce,
            prefix_index=prefix_index,
            capacity_role=capacity_role,
            prompt_tokens=prompt_tokens,
            prompt_token_ids_sha256=prompt_token_ids_sha256,
            gpu_local_tokens=gpu_local_tokens,
            bound_ns=time.monotonic_ns(),
        )
        existing = self._capacity_probe_bindings.get(request_id)
        if existing is not None:
            comparable = (
                existing.request_id,
                existing.schema,
                existing.run_nonce,
                existing.prefix_index,
                existing.capacity_role,
                existing.prompt_tokens,
                existing.prompt_token_ids_sha256,
                existing.gpu_local_tokens,
            )
            incoming = (
                candidate.request_id,
                candidate.schema,
                candidate.run_nonce,
                candidate.prefix_index,
                candidate.capacity_role,
                candidate.prompt_tokens,
                candidate.prompt_token_ids_sha256,
                candidate.gpu_local_tokens,
            )
            if comparable == incoming:
                return not existing.failed_reason
            existing.failed_reason = existing.failed_reason or "binding_conflict"
            self._promotion_bypass.add(request_id)
            self._saver_metrics.record(
                "capacity_scheduler_boundary_observed",
                success=False,
                failure_code="binding_conflict",
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(existing),
            )
            return False
        self._capacity_probe_bindings[request_id] = candidate
        if capacity_role in {"materialize", "reference"}:
            # Reuse the existing lookup fast-bypass instead of adding a
            # capacity dictionary lookup to every production hot-path key.
            self._promotion_bypass.add(request_id)
        self._saver_metrics.record(
            "capacity_scheduler_boundary_observed",
            success=True,
            block_tokens=self._saver_hash_block_size,
            **self._capacity_binding_fields(candidate),
        )
        return True

    def reject_capacity_probe(
        self,
        *,
        request_id: str,
        reason: str,
        trusted_contract: dict[str, object] | None = None,
    ) -> None:
        """Fail closed without trusting unauthenticated capacity identities."""
        fields: dict[str, Any] = {}
        failure_code = reason
        if request_id:
            existing = self._capacity_probe_bindings.get(request_id)
            if existing is not None:
                existing.failed_reason = existing.failed_reason or reason
                failure_code = existing.failed_reason
                fields = self._capacity_binding_fields(existing)
            self._promotion_bypass.add(request_id)
        if not fields and isinstance(trusted_contract, dict):
            expected_fields = {
                "schema",
                "run_nonce",
                "prefix_index",
                "role",
                "prompt_tokens",
                "prompt_token_ids_sha256",
            }
            if (
                set(trusted_contract) == expected_fields
                and trusted_contract.get("schema")
                == "saver.capacity-boundary.v1"
            ):
                fields = {
                    "request_id": request_id,
                    "evidence_contract": trusted_contract.get("schema"),
                    "run_nonce": trusted_contract.get("run_nonce"),
                    "prefix_index": trusted_contract.get("prefix_index"),
                    "capacity_role": trusted_contract.get("role"),
                    "prompt_tokens": trusted_contract.get("prompt_tokens"),
                    "prompt_token_ids_sha256": trusted_contract.get(
                        "prompt_token_ids_sha256"
                    ),
                }
        self._saver_metrics.record(
            "capacity_scheduler_boundary_observed",
            success=False,
            request_id=request_id,
            failure_code=failure_code,
            adapter_failure_code=reason,
            block_tokens=self._saver_hash_block_size,
            **{
                key: value
                for key, value in fields.items()
                if key != "request_id"
            },
        )

    def _record_capacity_store_manifest(
        self,
        binding: _CapacityProbeBinding,
        manifest: _CapacityStoreManifest,
        *,
        event: str = "capacity_store_manifest_published",
    ) -> None:
        self._saver_metrics.record(
            event,
            success=not manifest.failure_code,
            failure_code=manifest.failure_code,
            **self._capacity_binding_fields(binding),
            requested_key_ids=list(manifest.requested_key_ids),
            requested_blocks=len(manifest.requested_key_ids),
            # ``selected_*`` is retained for older diagnostic readers.  The
            # explicit primary name makes clear that it is a primary-tier
            # admission observation, not the set the capacity barrier must
            # later prove resident on SSD.
            selected_key_ids=list(manifest.selected_key_ids),
            selected_blocks=len(manifest.selected_key_ids),
            primary_selected_key_ids=list(manifest.selected_key_ids),
            primary_selected_blocks=len(manifest.selected_key_ids),
        )

    def _publish_capacity_store_manifest(
        self,
        binding: _CapacityProbeBinding,
        requested_keys: Collection[OffloadKey],
        primary_result: PrepareStoreOutput | None,
    ) -> None:
        """Publish cumulative requested and primary-selected materialize keys.

        ``prepare_store`` can legitimately defer primary admission by returning
        ``None``.  That does not erase the request's materialization geometry:
        retain the requested keys and let the runner's SSD-completion barrier
        decide whether the run ever acquired real backing.  In contrast,
        malformed or non-monotonic key identities remain fail-closed.
        """
        requested_key_ids = tuple(sorted(_key_id(key) for key in requested_keys))
        selected_key_ids = (
            tuple(sorted(_key_id(key) for key in primary_result.keys_to_store))
            if primary_result is not None
            else ()
        )
        existing = self._capacity_store_manifests.get(binding.request_id)
        failure_code = ""
        if len(set(requested_key_ids)) != len(requested_key_ids):
            failure_code = "duplicate_requested_store_key"
        elif len(set(selected_key_ids)) != len(selected_key_ids):
            failure_code = "duplicate_selected_store_key"
        elif not set(selected_key_ids).issubset(requested_key_ids):
            failure_code = "selected_store_key_not_requested"
        if failure_code:
            conflict = _CapacityStoreManifest(
                request_id=binding.request_id,
                requested_key_ids=requested_key_ids,
                selected_key_ids=selected_key_ids,
                failure_code=failure_code,
            )
            binding.failed_reason = binding.failed_reason or failure_code
            self._record_capacity_store_manifest(
                binding,
                conflict,
                event="capacity_store_manifest_conflict",
            )
            return
        cumulative_requested = (
            tuple(sorted(set(requested_key_ids) | set(existing.requested_key_ids)))
            if existing is not None
            else requested_key_ids
        )
        cumulative_selected = (
            tuple(sorted(set(selected_key_ids) | set(existing.selected_key_ids)))
            if existing is not None
            else selected_key_ids
        )
        # A later primary ``None``/empty selection cannot delete already
        # observed IDs; the cumulative sets intentionally only grow.
        if existing is not None and (
            cumulative_requested == existing.requested_key_ids
            and cumulative_selected == existing.selected_key_ids
        ):
            return
        manifest = _CapacityStoreManifest(
            request_id=binding.request_id,
            requested_key_ids=cumulative_requested,
            selected_key_ids=cumulative_selected,
        )
        self._capacity_store_manifests[binding.request_id] = manifest
        self._record_capacity_store_manifest(binding, manifest)

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> PrepareStoreOutput | None:
        """Publish actual materialization keys without changing store semantics."""
        if not self._capacity_probe_bindings:
            return super().prepare_store(keys, req_context)
        binding = self._capacity_probe_bindings.get(req_context.req_id)
        if binding is not None and binding.capacity_role == "progress":
            if not list(keys):
                return None
            binding.failed_reason = (
                binding.failed_reason or "progress_store_attempted"
            )
            self._saver_metrics.record(
                "capacity_progress_store_rejected",
                success=False,
                failure_code=binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(binding),
            )
            raise RuntimeError("capacity progress request attempted to store KV")
        if binding is None or binding.capacity_role != "materialize":
            return super().prepare_store(keys, req_context)
        key_list = list(keys)
        primary_result = super().prepare_store(key_list, req_context)
        self._publish_capacity_store_manifest(
            binding,
            key_list,
            primary_result,
        )
        return primary_result

    def _capacity_load_evidence(
        self,
        binding: _CapacityProbeBinding,
        keys: list[OffloadKey],
    ) -> tuple[dict[str, Any], str]:
        """Freeze absolute key positions and source before plan ownership ends."""
        plan = self._promotion_plans.get(binding.request_id)
        scan = self._promotion_scans.get(binding.request_id)
        positions: dict[OffloadKey, int] = {}
        if scan is not None:
            positions.update(self._logical_position_by_key(scan.keys))
        if plan is not None:
            positions.update(plan.logical_position_by_key)
        missing_positions = [key for key in keys if key not in positions]
        expected_groups = int(self._coordinator.expected_kv_groups)
        base_position = (
            binding.gpu_local_tokens // self._saver_hash_block_size
        )
        secondary_keys = set(plan.secondary_keys) if plan is not None else set()
        key_position_pairs: list[dict[str, Any]] = []
        for key in keys:
            if key not in positions:
                continue
            key_position_pairs.append(
                {
                    "key_id": _key_id(key),
                    "group_index": int(get_offload_group_idx(key)),
                    "logical_position": base_position + positions[key],
                    "source": "ssd" if key in secondary_keys else "cpu",
                }
            )
        key_position_pairs.sort(
            key=lambda item: (
                item["logical_position"],
                item["group_index"],
                item["key_id"],
            )
        )
        failure_code = ""
        if binding.failed_reason:
            failure_code = binding.failed_reason
        elif binding.capacity_role != "recovery":
            failure_code = "external_load_on_reference"
        elif missing_positions:
            failure_code = "logical_position_unavailable"
        elif len({item["key_id"] for item in key_position_pairs}) != len(keys):
            failure_code = "duplicate_key_identity"
        groups_by_position: dict[int, list[dict[str, Any]]] = {}
        for item in key_position_pairs:
            groups_by_position.setdefault(
                int(item["logical_position"]), []
            ).append(item)
        expected_group_set = set(range(expected_groups))
        complete_positions: list[int] = []
        cpu_positions: list[int] = []
        ssd_positions: list[int] = []
        for position, items in sorted(groups_by_position.items()):
            groups = [int(item["group_index"]) for item in items]
            if (
                len(groups) != expected_groups
                or set(groups) != expected_group_set
            ):
                failure_code = failure_code or "incomplete_kv_group"
                continue
            complete_positions.append(position)
            if any(item["source"] == "ssd" for item in items):
                ssd_positions.append(position)
            else:
                cpu_positions.append(position)
        expected_positions = list(
            range(base_position, base_position + len(complete_positions))
        )
        if complete_positions != expected_positions:
            failure_code = failure_code or "noncontiguous_logical_positions"
        if (
            complete_positions
            and (complete_positions[-1] + 1) * self._saver_hash_block_size
            > binding.prompt_tokens
        ):
            failure_code = failure_code or "position_exceeds_prompt"
        evidence = {
            **self._capacity_binding_fields(binding),
            "block_tokens": self._saver_hash_block_size,
            "expected_kv_groups": expected_groups,
            "blocks": len(keys),
            "tokens": len(complete_positions) * self._saver_hash_block_size,
            "completed_key_ids": sorted(_key_id(key) for key in keys),
            "key_position_pairs": key_position_pairs,
            "complete_group_positions": complete_positions,
            "cpu_complete_group_positions": cpu_positions,
            "ssd_complete_group_positions": ssd_positions,
            "complete_tokens": (
                len(complete_positions) * self._saver_hash_block_size
            ),
            "cpu_complete_tokens": (
                len(cpu_positions) * self._saver_hash_block_size
            ),
            "ssd_complete_tokens": (
                len(ssd_positions) * self._saver_hash_block_size
            ),
        }
        return evidence, failure_code

    def _record_capacity_load_terminal(
        self,
        event: str,
        prepared: _CapacityPreparedLoad,
        *,
        success: bool,
        failure_code: str = "",
    ) -> None:
        self._saver_metrics.record(
            event,
            success=success,
            failure_code=failure_code,
            **prepared.evidence_fields,
        )

    def _diagnostic_residency_classification(
        self,
        *,
        prefix_keys: Collection[OffloadKey],
        ready_keys: Collection[OffloadKey],
        pending_keys: Collection[OffloadKey],
        dependency_jobs: dict[int, list[OffloadKey]],
        missing_by_tier: dict[Any, list[OffloadKey]],
        absent_keys: Collection[OffloadKey],
        scan_terminated: bool,
        terminal_keys: Collection[OffloadKey],
    ) -> dict[str, Any]:
        """Return a complete gate-time partition of a diagnostic prefix.

        This is diagnostic telemetry only.  It deliberately reports the
        scheduler's revalidated placement rather than inferring SSD residency
        from historical publication or aggregate counters.
        """

        def key_ids(keys: Collection[OffloadKey]) -> list[str]:
            return sorted(_key_id(key) for key in keys)

        prefix = set(prefix_keys)
        primary_ready = set(ready_keys)
        pending = set(pending_keys)
        dependency = {
            key for keys in dependency_jobs.values() for key in keys
        }
        absent = set(absent_keys)
        secondary_records: list[dict[str, Any]] = []
        secondary_keys: set[OffloadKey] = set()
        for tier, tier_keys in missing_by_tier.items():
            keys = set(tier_keys)
            secondary_keys.update(keys)
            tier_index = next(
                (
                    index
                    for index, candidate in enumerate(self.secondary_tiers)
                    if candidate is tier
                ),
                -1,
            )
            secondary_records.append(
                {
                    "tier_index": tier_index,
                    "tier_type": str(
                        getattr(tier, "tier_type", type(tier).__name__)
                    ),
                    "blocks": len(keys),
                    "key_ids": key_ids(keys),
                }
            )
        secondary_records.sort(
            key=lambda item: (item["tier_index"], item["tier_type"])
        )
        fully_ssd_only = (
            bool(prefix)
            and not primary_ready
            and not pending
            and not dependency
            and not absent
            and not scan_terminated
            and len(secondary_records) == 1
            and secondary_keys == prefix
        )
        return {
            "prefix": {"blocks": len(prefix), "key_ids": key_ids(prefix)},
            "primary_ready": {
                "blocks": len(primary_ready),
                "key_ids": key_ids(primary_ready),
            },
            "pending": {"blocks": len(pending), "key_ids": key_ids(pending)},
            "shared_flight": {
                "blocks": len(dependency),
                "key_ids": key_ids(dependency),
                "job_ids": sorted(dependency_jobs),
            },
            "secondary_lookup_ready": secondary_records,
            "absent": {"blocks": len(absent), "key_ids": key_ids(absent)},
            "scan_terminated": bool(scan_terminated),
            "terminal_key_ids": key_ids(terminal_keys),
            "fully_ssd_only": fully_ssd_only,
        }

    def _fail_diagnostic_preload_gate(
        self,
        binding: _DiagnosticCandidateBinding,
        reason: str,
        *,
        prefix_keys: Collection[OffloadKey] = (),
        residency_classification: dict[str, Any] | None = None,
    ) -> None:
        binding.failed_reason = binding.failed_reason or reason
        self._saver_metrics.record(
            "diagnostic_preload_gate_failed",
            success=False,
            request_id=binding.request_id,
            evidence_contract=binding.schema,
            probe_nonce=binding.probe_nonce,
            pair_nonce=binding.pair_nonce,
            pair_index=binding.pair_index,
            gpu_local_tokens=binding.gpu_local_tokens,
            failure_code=reason,
            key_ids=sorted(_key_id(key) for key in prefix_keys),
            residency_classification=residency_classification,
        )
        self._mark_promotion_bypass(
            binding.request_id,
            f"diagnostic_{reason}",
            preserve_ready_fallback=False,
        )

    @staticmethod
    def _release_diagnostic_receipt(
        tier: Any, receipt: Any, reason: str
    ) -> None:
        release = getattr(tier, "release_diagnostic_resident_receipt", None)
        if release is not None:
            release(receipt, reason=reason)

    @staticmethod
    def _diagnostic_receipt_covered_key_ids(receipt: Any) -> list[str] | None:
        """Read the keys pinned by a receipt without trusting lookup state."""
        entries = getattr(receipt, "entries", None)
        if entries is not None:
            if isinstance(entries, (str, bytes)) or not isinstance(
                entries, Collection
            ):
                return None
            key_ids = [getattr(entry, "key_id", None) for entry in entries]
        else:
            # Small unit-test tiers predate DiagnosticResidentReceipt and only
            # expose canonical keys.  Keep that fake boundary explicit while
            # production receipts are verified through immutable entries.
            keys = getattr(receipt, "keys", None)
            if isinstance(keys, (str, bytes)) or not isinstance(keys, Collection):
                return None
            key_ids = [_key_id(key) for key in keys]
        if any(not isinstance(key_id, str) or not key_id for key_id in key_ids):
            return None
        return sorted(key_ids)

    def _next_flight_generation(self) -> int:
        """Return a manager-local generation for one physical promotion flight.

        Job IDs are already unique within the vLLM tier manager, but a separate
        monotonically increasing generation makes the telemetry contract
        explicit and remains valid if the upstream job-ID allocator changes.
        It is diagnostic state only and must not participate in policy keys or
        resource ownership.
        """
        generation = int(getattr(self, "_next_promotion_flight_generation", 0)) + 1
        self._next_promotion_flight_generation = generation
        return generation

    def _execution_funnel_enabled(self) -> bool:
        """Return whether diagnostic-only flight attribution is enabled."""
        enabled = getattr(self, "_promotion_execution_funnel_enabled", None)
        if enabled is not None:
            return bool(enabled)
        return getattr(self._saver_metrics, "mode", "diagnostic") == "diagnostic"

    def _release_promotion_plan(
        self,
        req_id: str,
        reason: str,
        *,
        now_ns: int | None = None,
    ) -> None:
        plan = self._promotion_plans.get(req_id)
        if plan is None:
            return
        plan.canceled = bool(plan.job_ids)
        plan.cancel_reason = reason
        for job_id in tuple(plan.job_ids):
            token = self._promotion_job_tokens.get(job_id)
            if token is None:
                continue
            token.consumers.discard(req_id)
            if self._execution_funnel_enabled():
                self._saver_metrics.record(
                    "promotion_consumer_detached",
                    success=True,
                    request_id=req_id,
                    job_id=job_id,
                    flight_generation=token.flight_generation,
                    key_ids=sorted(_key_id(key) for key in token.keys),
                    reason=reason,
                    remaining_consumer_request_ids=sorted(token.consumers),
                    detached_monotonic_ns=time.monotonic_ns(),
                )
            if token.consumers or token.state != "running":
                continue
            token.state = "canceled"
            token.cancel_reason = reason
            cancel_load = getattr(token.tier, "cancel_load", None)
            if cancel_load is not None:
                cancel_load(job_id)
        plan.job_ids.clear()
        self._release_plan_ownership(plan, reason, now_ns=now_ns)
        self._promotion_plans.pop(req_id, None)

    def _release_plan_ownership(
        self,
        plan: _PromotionPlan,
        reason: str,
        *,
        now_ns: int | None = None,
    ) -> None:
        if plan.ownership_released:
            return
        plan.ownership_released = True
        for tier, receipt in tuple(plan.diagnostic_receipts.items()):
            self._release_diagnostic_receipt(tier, receipt, reason)
        plan.diagnostic_receipts.clear()
        self._release_reserved_keys(plan.prefix_keys)
        finished_ns = time.monotonic_ns() if now_ns is None else now_ns
        elapsed_ns = max(0, finished_ns - plan.started_ns)
        self._saver_metrics.record(
            "promotion_plan_released",
            success=True,
            request_id=plan.req_context.req_id,
            reason=reason,
            elapsed_s=elapsed_ns / 1e9,
            plan_elapsed_us=elapsed_ns / 1_000.0,
            max_ready_blocks=plan.max_ready_blocks,
            prefix_blocks=len(plan.prefix_keys),
            active_owners=sum(
                not item.ownership_released
                for item in self._promotion_plans.values()
            ),
        )
        if plan.pinned_keys:
            self.primary_tier.complete_read(plan.pinned_keys, plan.req_context)
            self._saver_metrics.record(
                "promotion_assembly_unpinned",
                success=True,
                reason=reason,
                blocks=len(plan.pinned_keys),
            )
            plan.pinned_keys.clear()

    def _fail_promotion_plan(self, req_id: str, reason: str) -> None:
        plan = self._promotion_plans.get(req_id)
        if plan is None:
            return
        plan.job_failed = True
        plan.canceled = True
        plan.cancel_reason = reason
        self._release_promotion_plan(req_id, reason)
        if reason != "request_finished":
            self._mark_promotion_bypass(
                req_id,
                reason,
                fallback_stage="during_io",
            )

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

    def _active_promotion_owners(self) -> int:
        return sum(
            not plan.ownership_released
            for plan in self._promotion_plans.values()
        )

    def _promotion_queue_wait_us(self, req_id: str, now_ns: int | None = None) -> float:
        state = self._promotion_queue.get(req_id)
        if state is None:
            return 0.0
        current_ns = time.monotonic_ns() if now_ns is None else now_ns
        return max(0.0, (current_ns - state.entered_ns) / 1_000.0)

    def _promotion_queue_position(self, req_id: str) -> int:
        """Return the FIFO position without treating non-queued requests as 0."""
        for position, queued_req_id in enumerate(self._promotion_queue):
            if queued_req_id == req_id:
                return position
        return -1

    def _release_ready_prefix_fallback(self, req_id: str, reason: str) -> None:
        """Release temporary CPU pins held by a before-I/O fallback once."""
        fallback = self._promotion_ready_fallbacks.pop(req_id, None)
        if fallback is None or fallback.pins_released:
            return
        fallback.pins_released = True
        self.primary_tier.complete_read(fallback.pinned_keys, fallback.req_context)
        if self._execution_funnel_enabled():
            self._saver_metrics.record(
                "promotion_ready_fallback_unpinned",
                success=True,
                request_id=req_id,
                reason=reason,
                blocks=len(fallback.pinned_keys),
                key_ids=sorted(
                    _key_id(key) for key in fallback.pinned_keys
                ),
            )
            return
        self._saver_metrics.record(
            "promotion_ready_fallback_unpinned",
            success=True,
            request_id=req_id,
            reason=reason,
            blocks=len(fallback.pinned_keys),
        )

    def _capture_ready_prefix_fallback(self, req_id: str) -> None:
        """Preserve only the leading complete logical groups already in CPU.

        A before-I/O fail-open must not discard a safe CPU hit, but it also must
        never bridge a hole. The complete leading prefix is pinned in one
        prepare-read operation until GPU prepare-load acquires normal refs.
        """
        scan = self._promotion_scans.get(req_id)
        if scan is None:
            return
        selected: list[OffloadKey] = []
        groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in scan.keys:
            groups.setdefault(bytes(key[:-4]), []).append(key)
        for group_keys in groups.values():
            if not all(
                self.primary_tier.lookup(key, scan.req_context) is True
                for key in group_keys
            ):
                break
            selected.extend(group_keys)
        if not selected:
            return
        selected_keys = tuple(selected)
        try:
            # Pin the entire prefix atomically.  A failed pin acquisition must
            # leave no fallback state that could expose a later hole.
            self.primary_tier.prepare_read(selected_keys, scan.req_context)
        except Exception:
            return
        self._release_ready_prefix_fallback(req_id, "fallback_recaptured")
        self._promotion_ready_fallbacks[req_id] = _ReadyPrefixFallback(
            req_context=scan.req_context,
            keys=selected_keys,
            key_set=set(selected_keys),
            pinned_keys=selected_keys,
        )

    def _lookup_ready_prefix_fallback(
        self,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> bool:
        """Return a contiguous prior CPU prefix, or permanently close its hole."""
        fallback = self._promotion_ready_fallbacks.get(req_context.req_id)
        if fallback is None or fallback.invalidated or key not in fallback.key_set:
            return False
        # Pins make normal eviction impossible.  If a forced eviction is
        # observed on the requested key, latch the fallback closed; do not
        # rescan the prefix on every lookup.
        if self.primary_tier.lookup(key, req_context) is not True:
            fallback.invalidated = True
            return False
        return True

    def _promotion_wait_fields(
        self,
        req_id: str,
        *,
        now_ns: int | None = None,
        terminal_reason: str | None = None,
        state: _PromotionWaitState | None = None,
    ) -> dict[str, Any]:
        """Expose the bounded queue state on every wait/terminal event."""
        state = self._promotion_queue.get(req_id) if state is None else state
        if state is None:
            return {
                "queue_entered_ns": None,
                "queue_deadline_ns": None,
                "queue_budget_us": None,
                "recompute_cost_us": None,
                "load_cost_us": None,
                "predicted_wait_us": None,
                "queue_attempt": 0,
                "queue_position": self._promotion_queue_position(req_id),
                "queue_reason": None,
                "queue_terminal_reason": terminal_reason,
                "policy_load_admit": None,
                "policy_load_reason": None,
            }
        current_ns = time.monotonic_ns() if now_ns is None else now_ns
        queue_wait_us = max(0.0, (current_ns - state.entered_ns) / 1_000.0)
        return {
            "queue_entered_ns": state.entered_ns,
            "queue_deadline_ns": state.deadline_ns,
            "queue_budget_us": (
                None if state.budget_ns is None else state.budget_ns / 1_000.0
            ),
            "recompute_cost_us": state.recompute_cost_us,
            "load_cost_us": state.load_cost_us,
            "predicted_wait_us": state.predicted_wait_us,
            "queue_attempt": state.attempt,
            "queue_position": state.queue_position,
            "queue_reason": state.reason,
            "queue_terminal_reason": terminal_reason or state.terminal_reason,
            "policy_load_admit": state.policy_load_admit,
            "policy_load_reason": state.policy_load_reason,
            "queue_wait_us": queue_wait_us,
        }

    def _clear_promotion_wait(self, req_id: str) -> None:
        self._promotion_queue.pop(req_id, None)

    def _enter_promotion_wait(self, req_id: str, now_ns: int) -> _PromotionWaitState:
        state = self._promotion_queue.get(req_id)
        if state is not None:
            return state
        state = _PromotionWaitState(
            entered_ns=now_ns,
            deadline_ns=now_ns + self._promotion_queue_hard_timeout_ns,
        )
        self._promotion_queue[req_id] = state
        return state

    def _record_promotion_wait(
        self,
        req_id: str,
        reason: str,
        *,
        prefix_blocks: int,
        missing_blocks: int,
        reserve_limit_blocks: int,
        reserved_union_blocks: int,
        now_ns: int,
    ) -> None:
        """Record each queueing cause once per request until it changes."""
        state = self._enter_promotion_wait(req_id, now_ns)
        state.reason = reason
        if state.last_recorded_reason == reason:
            return
        state.last_recorded_reason = reason
        self._saver_metrics.record(
            "promotion_reservation_wait",
            success=True,
            request_id=req_id,
            reason=reason,
            prefix_blocks=prefix_blocks,
            missing_blocks=missing_blocks,
            active_owners=self._active_promotion_owners(),
            owner_limit=self._promotion_max_owners,
            reserve_limit_blocks=reserve_limit_blocks,
            reserved_union_blocks=reserved_union_blocks,
            **self._promotion_wait_fields(req_id, now_ns=now_ns),
        )

    @staticmethod
    def _usable_wait_cost(value: float | None) -> float | None:
        if value is None:
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) and numeric > 0.0 else None

    def _wait_for_promotion_resource(
        self,
        req_id: str,
        reason: str,
        *,
        prefix_blocks: int,
        missing_blocks: int,
        reserve_limit_blocks: int,
        reserved_union_blocks: int,
        saved_tokens: int,
        load_blocks: int,
        now_ns: int,
    ) -> bool:
        """Cost-gate a resource wait and return whether it terminally failed.

        Waiting only makes sense if the estimated time until a FIFO slot can
        begin loading is smaller than recomputing the selected logical prefix.
        This intentionally evaluates *after* all immediately available paths,
        so the first atomic allocation keeps its normal behavior.
        """
        state = self._enter_promotion_wait(req_id, now_ns)
        state.attempt += 1
        state.queue_position = self._promotion_queue_position(req_id)
        state.reason = reason
        recompute_cost_us = self._usable_wait_cost(
            self._coordinator.estimate_recompute_cost_us(req_id, saved_tokens)
        )
        load_cost_us = self._usable_wait_cost(
            self._coordinator.estimate_load_cost_us(max(1, load_blocks))
        )
        state.recompute_cost_us = recompute_cost_us
        state.load_cost_us = load_cost_us
        # Unlike promotion_reservation_wait, this records the resource
        # obstacle even when the cost model is unavailable and we immediately
        # fail open.  It is emitted once per waiter/reason transition so the
        # shadow does not create an unbounded scheduler-hot-path log.
        if (
            self._execution_funnel_enabled()
            and state.last_resource_blocked_reason != reason
        ):
            state.last_resource_blocked_reason = reason
            self._saver_metrics.record(
                "promotion_resource_blocked",
                success=True,
                request_id=req_id,
                reason=reason,
                prefix_blocks=prefix_blocks,
                missing_blocks=missing_blocks,
                reserve_limit_blocks=reserve_limit_blocks,
                reserved_union_blocks=reserved_union_blocks,
                saved_tokens=saved_tokens,
                load_blocks=load_blocks,
                recompute_cost_us=recompute_cost_us,
                load_cost_us=load_cost_us,
                blocked_monotonic_ns=now_ns,
            )
        if recompute_cost_us is None or load_cost_us is None:
            self._mark_promotion_bypass(
                req_id,
                "resource_wait_cost_unavailable",
                now_ns=now_ns,
            )
            return True

        benefit_us = recompute_cost_us - load_cost_us
        active_owners = self._active_promotion_owners()
        predecessors = max(0, state.queue_position)
        waves = max(
            1,
            math.ceil(
                (active_owners + predecessors + 1) / self._promotion_max_owners
            ),
        )
        predicted_wait_us = max(
            load_cost_us,
            float(waves - 1) * load_cost_us,
        )
        state.predicted_wait_us = predicted_wait_us
        if predicted_wait_us >= benefit_us:
            self._mark_promotion_bypass(
                req_id,
                "resource_wait_not_beneficial",
                now_ns=now_ns,
            )
            return True

        budget_ns = max(
            1,
            int(
                min(
                    self._promotion_queue_hard_timeout_ns,
                    benefit_us * 1_000.0,
                    self._promotion_queue_safety_factor
                    * predicted_wait_us
                    * 1_000.0,
                )
            ),
        )
        state.budget_ns = (
            budget_ns
            if state.budget_ns is None
            else min(state.budget_ns, budget_ns)
        )
        # A changing wait reason may make the budget stricter, never later.
        state.deadline_ns = min(
            state.deadline_ns,
            state.entered_ns + state.budget_ns,
        )
        if now_ns >= state.deadline_ns:
            self._mark_promotion_bypass(
                req_id,
                "resource_wait_budget_exhausted",
                now_ns=now_ns,
            )
            return True
        self._record_promotion_wait(
            req_id,
            reason,
            prefix_blocks=prefix_blocks,
            missing_blocks=missing_blocks,
            reserve_limit_blocks=reserve_limit_blocks,
            reserved_union_blocks=reserved_union_blocks,
            now_ns=now_ns,
        )
        return False

    def _sticky_promotion_load_decision(
        self,
        req_id: str,
        key: OffloadKey,
        *,
        saved_tokens: int,
        physical_blocks: int,
        now_ns: int,
    ) -> tuple[bool, str]:
        """Evaluate the load policy once for one bounded queue residence."""
        state = self._enter_promotion_wait(req_id, now_ns)
        if state.policy_load_admit is not None:
            return state.policy_load_admit, state.policy_load_reason or "accepted"
        decision = self._coordinator.decide_load(
            key,
            saved_tokens=saved_tokens,
            req_id=req_id,
            physical_blocks=physical_blocks,
        )
        state.policy_load_admit = bool(decision.admit)
        state.policy_load_reason = str(decision.reason)
        return state.policy_load_admit, state.policy_load_reason

    def _preflight_queued_waiter(
        self,
        req_id: str,
        now_ns: int,
    ) -> None:
        """Cost/policy-check a FIFO successor without touching reservation state.

        A blocked queue head keeps ownership of the next reservation attempt.
        Later requests are still allowed to discover that waiting is already
        pointless, so they cannot accumulate unbounded empty wait state behind
        it.  This path deliberately performs no pin, allocation, shared-flight
        join, or secondary submission.
        """
        state = self._promotion_queue.get(req_id)
        if state is None:
            return
        if now_ns >= state.deadline_ns:
            self._mark_promotion_bypass(
                req_id,
                "resource_wait_budget_exhausted",
                now_ns=now_ns,
            )
            return
        scan = self._promotion_scans.get(req_id)
        if scan is None or not scan.keys:
            self._mark_promotion_bypass(
                req_id,
                "resource_wait_scan_unavailable",
                now_ns=now_ns,
            )
            return

        prefix_keys = set(scan.keys)
        capacity = getattr(self.primary_tier, "capacity_blocks", 0)
        reserve_limit = max(1, int(capacity * self._promotion_reserve_ratio))
        if len(prefix_keys) > reserve_limit:
            if not self._promotion_partial_enabled:
                self._mark_promotion_bypass(
                    req_id,
                    "partial_prefix_geometry_unsupported",
                    now_ns=now_ns,
                )
                return
            prefix_keys, _trailing = self._bounded_prefix_keys(
                scan.keys,
                reserve_limit,
            )
            if not prefix_keys:
                self._mark_promotion_bypass(
                    req_id,
                    "prefix_exceeds_cpu_reserve",
                    now_ns=now_ns,
                )
                return
        (
            _ready_keys,
            missing_by_tier,
            dependency_jobs,
            remaining_pending,
            absent_keys,
        ) = self._reclassify_promotion_prefix(scan, prefix_keys)
        if absent_keys:
            self._mark_promotion_bypass(
                req_id,
                "source_missing_after_revalidation",
                now_ns=now_ns,
            )
            return
        missing_keys = list(
            dict.fromkeys(key for keys in missing_by_tier.values() for key in keys)
        )
        dependency_keys = list(
            dict.fromkeys(key for keys in dependency_jobs.values() for key in keys)
        )
        load_keys = list(dict.fromkeys([*missing_keys, *dependency_keys]))
        saved_tokens = (
            len({bytes(key[:-4]) for key in prefix_keys})
            * self._saver_hash_block_size
        )
        wait_load_blocks = max(1, len(load_keys) or len(prefix_keys))
        dependency_tiers = {
            self._promotion_job_tokens[job_id].tier
            for job_id in dependency_jobs
            if job_id in self._promotion_job_tokens
        }
        if len(set(missing_by_tier) | dependency_tiers) > 1:
            self._mark_promotion_bypass(
                req_id,
                "mixed_secondary_tiers",
                now_ns=now_ns,
            )
            return
        if load_keys:
            policy_admit, policy_reason = self._sticky_promotion_load_decision(
                req_id,
                load_keys[0],
                saved_tokens=saved_tokens,
                physical_blocks=len(load_keys),
                now_ns=now_ns,
            )
            if not policy_admit:
                self._mark_promotion_bypass(
                    req_id,
                    f"policy_{policy_reason}",
                    now_ns=now_ns,
                )
                return
        if not remaining_pending and not missing_keys and not dependency_jobs:
            # The request no longer needs a promotion.  Do not manufacture a
            # plan or a pin merely because a prior FIFO head was blocked.
            self._clear_promotion_wait(req_id)
            self._promotion_scans.pop(req_id, None)
            return

        combined_count = len(self._promotion_reserved_refs) + len(
            prefix_keys - self._promotion_reserved_refs.keys()
        )
        if remaining_pending:
            reason = "source_pending"
        elif self._active_promotion_owners() >= self._promotion_max_owners:
            reason = "owner_limit"
        elif combined_count > reserve_limit:
            reason = "cpu_reserve_limit"
        elif any(
            not self._tier_read_slot_available(tier)
            for tier in missing_by_tier
        ):
            reason = "ssd_read_slot"
        else:
            reason = "fifo_predecessor"
        if self._execution_funnel_enabled():
            incremental_reserved_blocks = len(
                prefix_keys - self._promotion_reserved_refs.keys()
            )
            if (
                dependency_jobs
                and not missing_keys
                and not remaining_pending
                and not absent_keys
                and incremental_reserved_blocks == 0
                and not state.shadow_zero_increment_recorded
            ):
                # Strict FIFO still owns the reservation attempt.  Record only
                # this conservative zero-increment case so a later structural
                # candidate can be selected from observed opportunity, not from
                # aggregate cache hits or a guessed queue benefit.
                state.shadow_zero_increment_recorded = True
                source_tokens = [
                    self._promotion_job_tokens[job_id]
                    for job_id in dependency_jobs
                    if job_id in self._promotion_job_tokens
                ]
                self._saver_metrics.record(
                    "promotion_shadow_zero_increment_join",
                    success=True,
                    request_id=req_id,
                    fresh_physical_blocks=0,
                    coalesced_blocks=len(dependency_keys),
                    incremental_reserved_blocks=0,
                    blocks=len(prefix_keys),
                    tokens=saved_tokens,
                    blocking_reason=reason,
                    source_job_ids=sorted(dependency_jobs),
                    source_flight_generations=sorted(
                        token.flight_generation for token in source_tokens
                    ),
                    observed_monotonic_ns=now_ns,
                )
        self._wait_for_promotion_resource(
            req_id,
            reason,
            prefix_blocks=len(prefix_keys),
            missing_blocks=len(missing_keys) + len(remaining_pending),
            reserve_limit_blocks=reserve_limit,
            reserved_union_blocks=combined_count,
            saved_tokens=saved_tokens,
            load_blocks=wait_load_blocks,
            now_ns=now_ns,
        )

    def _mark_promotion_bypass(
        self,
        req_id: str,
        reason: str,
        *,
        now_ns: int | None = None,
        fallback_stage: str | None = None,
        wait_state: _PromotionWaitState | None = None,
        preserve_ready_fallback: bool = True,
    ) -> None:
        current_ns = time.monotonic_ns() if now_ns is None else now_ns
        diagnostic_binding = self._diagnostic_candidates.get(req_id)
        if (
            diagnostic_binding is not None
            and not diagnostic_binding.preload_gate_passed
        ):
            # Any pre-gate fallback would be observed by the scheduler as a
            # CPU-backed external hit before the diagnostic terminal event.
            # Keep normal requests fail-open, but diagnostics fail-closed.
            preserve_ready_fallback = False
        if fallback_stage is None:
            fallback_stage = (
                "during_io" if req_id in self._promotion_plans else "before_io"
            )
        if fallback_stage == "before_io" and preserve_ready_fallback:
            self._capture_ready_prefix_fallback(req_id)
        state = self._promotion_queue.get(req_id) if wait_state is None else wait_state
        if state is not None:
            state.terminal_reason = reason
        wait_fields = self._promotion_wait_fields(
            req_id,
            now_ns=current_ns,
            terminal_reason=(reason if fallback_stage == "before_io" else None),
            state=state,
        )
        self._promotion_bypass.add(req_id)
        self._clear_promotion_wait(req_id)
        self._promotion_scans.pop(req_id, None)
        self._promotion_cutoff_keys.pop(req_id, None)
        self._saver_metrics.record(
            "promotion_fallback",
            success=True,
            request_id=req_id,
            reason=reason,
            active_owners=self._active_promotion_owners(),
            fallback_stage=fallback_stage,
            **wait_fields,
        )

    def _scan_for(self, req_context: ReqContext) -> _PromotionScan:
        req_id = req_context.req_id
        scan = self._promotion_scans.get(req_id)
        if scan is None:
            scan = _PromotionScan(req_context=req_context)
            self._promotion_scans[req_id] = scan
        return scan

    def _queue_scan(self, req_context: ReqContext) -> _PromotionScan:
        req_id = req_context.req_id
        scan = self._scan_for(req_context)
        if req_id not in self._promotion_queue:
            now_ns = time.monotonic_ns()
            if len(self._promotion_queue) >= self._promotion_max_waiters:
                rejected_state = _PromotionWaitState(
                    entered_ns=now_ns,
                    deadline_ns=now_ns + self._promotion_queue_hard_timeout_ns,
                    queue_position=len(self._promotion_queue),
                )
                self._mark_promotion_bypass(
                    req_id,
                    "waiter_limit",
                    now_ns=now_ns,
                    wait_state=rejected_state,
                )
                return scan
            state = self._enter_promotion_wait(req_id, now_ns)
            state.queue_position = self._promotion_queue_position(req_id)
            self._saver_metrics.record(
                "promotion_queue_entered",
                success=True,
                request_id=req_id,
                active_owners=self._active_promotion_owners(),
                owner_limit=self._promotion_max_owners,
                queue_depth=len(self._promotion_queue),
                max_waiters=self._promotion_max_waiters,
                **self._promotion_wait_fields(req_id, now_ns=now_ns),
            )
        return scan

    @staticmethod
    def _append_scan_key(scan: _PromotionScan, key: OffloadKey) -> None:
        if key in scan.key_set:
            return
        scan.key_set.add(key)
        scan.keys.append(key)

    def _process_finished_jobs(self) -> None:
        """Finalize promotions and pin restored blocks before they can evict."""
        for tier_index, tier in enumerate(self.secondary_tiers):
            for completed_job in tier.get_finished_jobs():
                job_id = completed_job.job_id
                metadata = self._transfer_jobs.pop(job_id, None)
                if metadata is None:
                    self._saver_metrics.record(
                        "secondary_orphan_completion",
                        success=False,
                        job_id=job_id,
                        tier_index=tier_index,
                        tier_type=str(tier.tier_type),
                    )
                    continue
                if not metadata.is_promotion:
                    self.primary_tier.complete_read(
                        metadata.keys,
                        metadata.req_context,
                    )
                    continue
                token = self._promotion_job_tokens.pop(job_id, None)
                if token is None:
                    self.primary_tier.complete_write(
                        metadata.keys, metadata.req_context, False
                    )
                    self._saver_metrics.record(
                        "promotion_late_completion_dropped",
                        success=False,
                        request_id=metadata.req_context.req_id,
                        blocks=len(metadata.keys),
                        job_success=completed_job.success,
                        reason="flight_missing",
                    )
                    continue
                for key in token.keys:
                    if self._promotion_key_jobs.get(key) == job_id:
                        self._promotion_key_jobs.pop(key, None)
                self._release_reserved_keys(token.keys)
                consumers = tuple(token.consumers)
                publish = bool(
                    completed_job.success
                    and token.state == "running"
                    and consumers
                )
                self.primary_tier.complete_write(
                    metadata.keys,
                    metadata.req_context,
                    publish,
                )
                ready: list[OffloadKey] = []
                cpu_published_monotonic_ns: int | None = None
                if publish:
                    ready = [
                        key
                        for key in metadata.keys
                        if self.primary_tier.lookup(key, metadata.req_context) is True
                    ]
                    if len(ready) != len(metadata.keys):
                        raise RuntimeError(
                            "promotion flight publish violated the primary ready "
                            f"contract: job={job_id}, published={len(metadata.keys)}, "
                            f"ready={len(ready)}"
                        )
                    if self._execution_funnel_enabled():
                        cpu_published_monotonic_ns = time.monotonic_ns()
                failure_reason = token.cancel_reason or "shared_flight_failed"
                if not consumers:
                    self._saver_metrics.record(
                        "promotion_late_completion_dropped",
                        success=completed_job.success,
                        request_id=token.req_id,
                        job_id=job_id,
                        blocks=len(metadata.keys),
                        job_success=completed_job.success,
                        reason=token.cancel_reason or "no_consumers",
                    )
                for req_id in consumers:
                    plan = self._promotion_plans.get(req_id)
                    if plan is None or job_id not in plan.job_ids:
                        continue
                    plan.job_ids.discard(job_id)
                    plan.last_progress_ns = time.monotonic_ns()
                    if not publish:
                        self._fail_promotion_plan(req_id, failure_reason)
                        continue
                    plan_ready = [
                        key
                        for key in ready
                        if key in plan.prefix_keys and key not in plan.pinned_keys
                    ]
                    if plan_ready:
                        self.primary_tier.prepare_read(plan_ready, plan.req_context)
                        plan.pinned_keys.update(plan_ready)
                        if self._execution_funnel_enabled():
                            plan.ready_source_jobs.update(
                                {
                                    key: (job_id, token.flight_generation)
                                    for key in plan_ready
                                }
                            )
                    plan.pending_keys.difference_update(plan_ready)
                    plan.max_ready_blocks = max(
                        plan.max_ready_blocks,
                        len(plan.pinned_keys),
                    )
                    job_completed_fields: dict[str, Any] = {
                        "request_id": req_id,
                        "job_id": job_id,
                        "blocks": len(plan_ready),
                        "pending_blocks": len(plan.pending_keys),
                        "shared_consumers": len(consumers),
                    }
                    if self._execution_funnel_enabled():
                        job_completed_fields.update(
                            flight_generation=token.flight_generation,
                            key_ids=sorted(_key_id(key) for key in plan_ready),
                        )
                    self._saver_metrics.record(
                        "promotion_job_completed",
                        success=True,
                        **job_completed_fields,
                    )
                flight_completed_fields: dict[str, Any] = {
                    "job_id": job_id,
                    "blocks": len(metadata.keys),
                    "completed_key_ids": sorted(
                        _key_id(key) for key in metadata.keys
                    ) if publish else [],
                    "consumer_count": len(consumers),
                    "consumer_request_ids": sorted(consumers),
                    "physical_success": completed_job.success,
                    "reason": "" if publish else failure_reason,
                }
                if self._execution_funnel_enabled():
                    flight_completed_fields.update(
                        flight_generation=token.flight_generation,
                        cpu_published_monotonic_ns=cpu_published_monotonic_ns,
                    )
                self._saver_metrics.record(
                    "promotion_flight_completed",
                    success=publish,
                    **flight_completed_fields,
                )

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> bool | None:
        req_id = req_context.req_id
        plan = self._promotion_plans.get(req_id)
        is_first_plan_lookup = (
            plan is not None and not plan.any_lookup_seen_this_step
        )
        if plan is not None:
            # Record every lookup, not only prefix lookups. A preceding
            # unknown non-prefix key makes later local-prefix inference
            # unsafe for this scheduler step.
            plan.any_lookup_seen_this_step = True
        capacity_binding = self._capacity_probe_bindings.get(req_id)
        if (
            capacity_binding is not None
            and capacity_binding.capacity_role == "progress"
        ):
            # A progress request is deliberately shorter than one cache block,
            # so the connector must have ended lookup before this entry point.
            # If vLLM ever calls us anyway, do not touch tiers, telemetry, or
            # promotion state on its behalf.
            capacity_binding.failed_reason = (
                capacity_binding.failed_reason or "progress_lookup_attempted"
            )
            self._saver_metrics.record(
                "capacity_progress_lookup_rejected",
                success=False,
                failure_code=capacity_binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(capacity_binding),
            )
            return False
        self._coordinator.observe_lookup(key, req_id)
        now_ns = time.monotonic_ns()
        self._maybe_process_finished_jobs()
        diagnostic_binding = self._diagnostic_candidates.get(req_id)
        diagnostic_gate_pending = (
            diagnostic_binding is not None
            and not diagnostic_binding.preload_gate_passed
        )
        fallback_cpu_ready = False
        plan = self._promotion_plans.get(req_id)
        if req_id in self._promotion_local_prefix_superseded:
            # A local-prefix supersession is deliberately step-scoped. The
            # current scheduler step must keep returning a miss, but a later
            # step may retry normal CPU/SSD discovery after GPU allocation or
            # APC state changes.
            result: bool | None = False
        elif (
            plan is not None
            and is_first_plan_lookup
            and int(getattr(self._coordinator, "expected_kv_groups", 0)) == 1
            and key in plan.supersession_keys
        ):
            # The first lookup of this scheduler step is a known key directly
            # after the reserved prefix. vLLM therefore advanced beyond the
            # planned prefix locally, so retaining its temporary CPU pins and
            # shared-flight consumer is no longer useful. _release_* detaches
            # only this consumer and cancels the physical flight only when it
            # was the final consumer.
            self._release_promotion_plan(
                req_id,
                "local_gpu_prefix_superseded",
                now_ns=now_ns,
            )
            self._promotion_cutoff_keys.pop(req_id, None)
            self._promotion_local_prefix_superseded.add(req_id)
            self._saver_metrics.record(
                "promotion_local_prefix_superseded",
                success=True,
                request_id=req_id,
                reason="local_gpu_prefix_superseded",
                superseding_key_id=_key_id(key),
                prefix_blocks=len(plan.prefix_keys),
                supersession_key_ids=sorted(
                    _key_id(item) for item in plan.supersession_keys
                ),
            )
            result: bool | None = False
        elif req_id in self._promotion_ready_fallbacks:
            result = self._lookup_ready_prefix_fallback(key, req_context)
            fallback_cpu_ready = result is True
        elif req_id in self._promotion_bypass:
            result: bool | None = False
        elif (
            (cutoff_keys := self._promotion_cutoff_keys.get(req_id)) is not None
            and key in cutoff_keys
        ):
            result = False
        else:
            plan = self._promotion_plans.get(req_id)
            active_scan = self._promotion_scans.get(req_id)
            scan_terminated = active_scan is not None and active_scan.terminated
            if scan_terminated:
                result = None if diagnostic_gate_pending else False
            else:
                result = self.primary_tier.lookup(key, req_context)
            if plan is not None:
                if plan.canceled or key not in plan.prefix_keys:
                    result = False
                elif plan.job_ids or plan.pending_keys:
                    # A request observes its selected prefix only after every
                    # private/shared flight has published and this plan has
                    # acquired its own temporary pins.
                    result = None
                elif (
                    result is not True
                    and now_ns - plan.last_progress_ns
                    >= self._promotion_stall_timeout_ns
                ):
                    self._release_promotion_plan(req_id, "stall_fallback", now_ns=now_ns)
                    self._mark_promotion_bypass(
                        req_id,
                        "stall_fallback",
                        fallback_stage="during_io",
                    )
                    result = False
                elif result is False:
                    self._release_promotion_plan(req_id, "reserved_block_lost")
                    self._mark_promotion_bypass(
                        req_id,
                        "reserved_block_lost",
                        fallback_stage="during_io",
                    )
            elif scan_terminated:
                result = None if diagnostic_gate_pending else False
            elif result is True:
                # vLLM converts a True lookup into external tokens and then
                # invokes prepare_load before on_schedule_end.  A diagnostic
                # CPU hit must therefore defer, rather than merely enqueue a
                # later gate, until the gate has reached a terminal result.
                scan = (
                    self._queue_scan(req_context)
                    if diagnostic_gate_pending
                    else self._scan_for(req_context)
                )
                self._append_scan_key(scan, key)
                scan.ready_keys.add(key)
                if diagnostic_gate_pending:
                    result = None
            elif result is None:
                scan = self._queue_scan(req_context)
                self._append_scan_key(scan, key)
                scan.pending_keys.add(key)
                result = False if req_id in self._promotion_bypass else None
            else:
                any_none = False
                found_tier = None
                for tier in self.secondary_tiers:
                    lookup_for_plan = getattr(tier, "lookup_for_plan", tier.lookup)
                    tier_result = lookup_for_plan(key, req_context)
                    if tier_result is True:
                        found_tier = tier
                        break
                    if tier_result is None:
                        any_none = True
                if found_tier is not None:
                    scan = self._queue_scan(req_context)
                    self._append_scan_key(scan, key)
                    scan.missing_by_tier.setdefault(found_tier, []).append(key)
                    result = False if req_id in self._promotion_bypass else None
                elif any_none:
                    scan = self._queue_scan(req_context)
                    self._append_scan_key(scan, key)
                    scan.pending_keys.add(key)
                    result = False if req_id in self._promotion_bypass else None
                else:
                    # A completely missing block terminates ordinary prefix
                    # discovery.  For a same-boundary candidate, retain the
                    # terminal observation in the bounded diagnostic queue so
                    # a truncated prefix cannot acquire an SSD receipt.
                    scan = (
                        self._queue_scan(req_context)
                        if req_id in self._diagnostic_candidates
                        else self._promotion_scans.get(req_id)
                    )
                    if scan is not None:
                        scan.terminated = True
                        scan.terminal_key = key
                    result = None if diagnostic_gate_pending else False
        if getattr(self._saver_metrics, "mode", "diagnostic") == "summary":
            self._external_lookup_summary["lookups"] += 1
            self._external_lookup_summary["ready_blocks"] += int(
                result is True and not fallback_cpu_ready
            )
            self._external_lookup_summary["ready_tokens"] += (
                self._saver_hash_block_size
                if result is True and not fallback_cpu_ready
                else 0
            )
            self._external_lookup_summary["pending"] += int(result is None)
        else:
            self._saver_metrics.record(
                "external_lookup",
                ready=result is True and not fallback_cpu_ready,
                pending=result is None,
                tokens=(
                    self._saver_hash_block_size
                    if result is True and not fallback_cpu_ready
                    else 0
                ),
                blocks=1 if result is True and not fallback_cpu_ready else 0,
                fallback_cpu_ready=fallback_cpu_ready,
            )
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
    def _bounded_prefix_keys(
        keys: Collection[OffloadKey],
        limit: int,
    ) -> tuple[set[OffloadKey], set[OffloadKey]]:
        """Select the largest leading complete logical-prefix working set."""
        selected: set[OffloadKey] = set()
        trailing: set[OffloadKey] = set()
        groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in keys:
            groups.setdefault(bytes(key[:-4]), []).append(key)
        accepting = True
        for group_keys in groups.values():
            if accepting and len(selected) + len(group_keys) <= limit:
                selected.update(group_keys)
            else:
                accepting = False
                trailing.update(group_keys)
        return selected, trailing

    @staticmethod
    def _logical_position_by_key(
        keys: Collection[OffloadKey],
    ) -> dict[OffloadKey, int]:
        """Map canonical KV-group keys to their vLLM prefix lookup position."""
        positions: dict[OffloadKey, int] = {}
        content_positions: dict[bytes, int] = {}
        for key in keys:
            content = bytes(key[:-4])
            position = content_positions.setdefault(content, len(content_positions))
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
        return fields

    def _record_external_gpu_load(
        self,
        event: str,
        req_id: str,
        keys: Collection[OffloadKey],
        source_by_key: dict[OffloadKey, dict[str, Any]],
        logical_position_by_key: dict[OffloadKey, int] | None = None,
        position_basis: str = "prepare_key_order",
    ) -> bool:
        """Record a diagnostic batch only when every completed key is sourced."""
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
            ),
        )
        return True

    def _reclassify_promotion_prefix(
        self,
        scan: _PromotionScan,
        prefix_keys: set[OffloadKey],
    ) -> tuple[
        set[OffloadKey],
        dict[Any, list[OffloadKey]],
        dict[int, list[OffloadKey]],
        set[OffloadKey],
        set[OffloadKey],
    ]:
        """Revalidate every selected key immediately before reserving CPU space."""
        ready_keys: set[OffloadKey] = set()
        missing_by_tier: dict[Any, list[OffloadKey]] = {}
        dependency_jobs: dict[int, list[OffloadKey]] = {}
        pending_keys: set[OffloadKey] = set()
        absent_keys: set[OffloadKey] = set()
        for key in scan.keys:
            if key not in prefix_keys:
                continue
            primary_state = self.primary_tier.lookup(key, scan.req_context)
            if primary_state is True:
                ready_keys.add(key)
                continue
            job_id = self._promotion_key_jobs.get(key)
            token = (
                self._promotion_job_tokens.get(job_id)
                if job_id is not None
                else None
            )
            if token is not None and token.state == "running":
                dependency_jobs.setdefault(job_id, []).append(key)
                continue
            if primary_state is None:
                pending_keys.add(key)
                continue
            found_tier = None
            any_pending = False
            for tier in self.secondary_tiers:
                lookup_for_plan = getattr(tier, "lookup_for_plan", tier.lookup)
                tier_state = lookup_for_plan(key, scan.req_context)
                if tier_state is True:
                    found_tier = tier
                    break
                if tier_state is None:
                    any_pending = True
            if found_tier is not None:
                missing_by_tier.setdefault(found_tier, []).append(key)
            elif any_pending:
                pending_keys.add(key)
            else:
                absent_keys.add(key)
        return (
            ready_keys,
            missing_by_tier,
            dependency_jobs,
            pending_keys,
            absent_keys,
        )

    def _reserve_scan(self, scan: _PromotionScan, now_ns: int) -> bool:
        req_id = scan.req_context.req_id
        existing = self._promotion_plans.get(req_id)
        if existing is not None:
            # A plan is immutable after reservation. Expanding it in a later
            # scheduler step would invalidate the prefix capacity guarantee.
            return True
        prefix_keys = set(scan.keys)
        supersession_keys: set[OffloadKey] = set()
        logical_position_by_key = self._logical_position_by_key(scan.keys)
        capacity = getattr(self.primary_tier, "capacity_blocks", 0)
        reserve_limit = max(1, int(capacity * self._promotion_reserve_ratio))
        if existing is None and len(prefix_keys) > reserve_limit:
            if not self._promotion_partial_enabled:
                self._mark_promotion_bypass(
                    req_id, "partial_prefix_geometry_unsupported"
                )
                return True
            selected, trailing = self._bounded_prefix_keys(
                scan.keys,
                reserve_limit,
            )
            if not selected:
                self._mark_promotion_bypass(req_id, "prefix_exceeds_cpu_reserve")
                return True
            prefix_keys = selected
            self._promotion_cutoff_keys[req_id] = trailing
            supersession_keys.update(trailing)
            scan.ready_keys.intersection_update(selected)
            scan.pending_keys.intersection_update(selected)
            scan.missing_by_tier = {
                tier: [key for key in keys if key in selected]
                for tier, keys in scan.missing_by_tier.items()
                if any(key in selected for key in keys)
            }
            selected_positions = sorted(
                {logical_position_by_key[key] for key in selected}
            )
            all_positions = set(logical_position_by_key.values())
            self._saver_metrics.record(
                "promotion_prefix_truncated",
                success=True,
                evidence_contract="saver.partial-prefix.v1",
                request_id=req_id,
                selected_blocks=len(selected),
                recompute_tail_blocks=len(trailing),
                reserve_limit_blocks=reserve_limit,
                block_tokens=self._saver_hash_block_size,
                position_source="vllm_prefix_lookup_order",
                requested_logical_blocks=len(all_positions),
                selected_logical_blocks=len(selected_positions),
                recompute_full_blocks=len(all_positions - set(selected_positions)),
                selected_logical_positions=selected_positions,
                first_recomputed_block_position=len(selected_positions),
                selected_key_ids=sorted(_key_id(key) for key in selected),
            )
        (
            revalidated_ready,
            missing_by_tier,
            dependency_jobs,
            remaining_pending,
            absent_keys,
        ) = self._reclassify_promotion_prefix(scan, prefix_keys)
        scan.ready_keys = revalidated_ready
        scan.pending_keys = remaining_pending
        scan.missing_by_tier = missing_by_tier
        missing_keys = list(
            dict.fromkeys(
                key for keys in missing_by_tier.values() for key in keys
            )
        )
        dependency_keys = list(
            dict.fromkeys(key for keys in dependency_jobs.values() for key in keys)
        )
        load_keys = list(dict.fromkeys([*missing_keys, *dependency_keys]))
        saved_tokens = (
            len({bytes(key[:-4]) for key in prefix_keys})
            * self._saver_hash_block_size
        )
        wait_load_blocks = max(1, len(load_keys) or len(prefix_keys))
        dependency_tiers = {
            self._promotion_job_tokens[job_id].tier
            for job_id in dependency_jobs
            if job_id in self._promotion_job_tokens
        }
        plan_tiers = set(missing_by_tier) | dependency_tiers
        diagnostic_binding = self._diagnostic_candidates.get(req_id)
        residency_classification: dict[str, Any] | None = None
        if diagnostic_binding is not None:
            residency_classification = self._diagnostic_residency_classification(
                prefix_keys=prefix_keys,
                ready_keys=revalidated_ready,
                pending_keys=remaining_pending,
                dependency_jobs=dependency_jobs,
                missing_by_tier=missing_by_tier,
                absent_keys=absent_keys,
                scan_terminated=scan.terminated,
                terminal_keys=(
                    () if scan.terminal_key is None else (scan.terminal_key,)
                ),
            )
            if diagnostic_binding.failed_reason:
                self._fail_diagnostic_preload_gate(
                    diagnostic_binding,
                    diagnostic_binding.failed_reason,
                    prefix_keys=prefix_keys,
                    residency_classification=residency_classification,
                )
                return True
            if (
                diagnostic_binding.gpu_local_tokens != 0
                or not residency_classification["fully_ssd_only"]
            ):
                self._fail_diagnostic_preload_gate(
                    diagnostic_binding,
                    "not_ssd_only_same_boundary",
                    prefix_keys=prefix_keys,
                    residency_classification=residency_classification,
                )
                return True
        if absent_keys:
            self._mark_promotion_bypass(req_id, "source_missing_after_revalidation")
            return True
        if len(plan_tiers) > 1:
            self._mark_promotion_bypass(req_id, "mixed_secondary_tiers")
            return True
        if load_keys:
            # A prefix that the policy already rejects must not consume a FIFO
            # waiter slot merely to discover that CPU/SSD is busy.  Pending-only
            # scans have no concrete load set yet and are retried separately.
            policy_admit, policy_reason = self._sticky_promotion_load_decision(
                req_id,
                load_keys[0],
                saved_tokens=saved_tokens,
                physical_blocks=len(load_keys),
                now_ns=now_ns,
            )
            if not policy_admit:
                self._mark_promotion_bypass(req_id, f"policy_{policy_reason}")
                return True
        if remaining_pending:
            return self._wait_for_promotion_resource(
                req_id,
                "source_pending",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(remaining_pending),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=len(self._promotion_reserved_refs),
                saved_tokens=saved_tokens,
                load_blocks=wait_load_blocks,
                now_ns=now_ns,
            )
        if not missing_keys and not dependency_jobs:
            self._clear_promotion_wait(req_id)
            return True

        if len(prefix_keys) > reserve_limit:
            self._mark_promotion_bypass(req_id, "prefix_exceeds_cpu_reserve")
            return True
        combined_count = len(self._promotion_reserved_refs) + len(
            prefix_keys - self._promotion_reserved_refs.keys()
        )
        if self._active_promotion_owners() >= self._promotion_max_owners:
            return self._wait_for_promotion_resource(
                req_id,
                "owner_limit",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=combined_count,
                saved_tokens=saved_tokens,
                load_blocks=wait_load_blocks,
                now_ns=now_ns,
            )
        if combined_count > reserve_limit:
            return self._wait_for_promotion_resource(
                req_id,
                "cpu_reserve_limit",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=combined_count,
                saved_tokens=saved_tokens,
                load_blocks=wait_load_blocks,
                now_ns=now_ns,
            )
        if any(not self._tier_read_slot_available(tier) for tier in missing_by_tier):
            return self._wait_for_promotion_resource(
                req_id,
                "ssd_read_slot",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=combined_count,
                saved_tokens=saved_tokens,
                load_blocks=wait_load_blocks,
                now_ns=now_ns,
            )
        diagnostic_receipts: dict[Any, Any] = {}
        diagnostic_receipt_coverage: dict[Any, list[str]] = {}
        if diagnostic_binding is not None:
            assert residency_classification is not None
            diagnostic_tier = next(iter(missing_by_tier))
            acquire_receipt = getattr(
                diagnostic_tier,
                "acquire_diagnostic_resident_receipt",
                None,
            )
            if acquire_receipt is None:
                self._fail_diagnostic_preload_gate(
                    diagnostic_binding,
                    "tier_receipt_unsupported",
                    prefix_keys=prefix_keys,
                    residency_classification=residency_classification,
                )
                return True
            ordered_prefix_keys = [
                key for key in scan.keys if key in prefix_keys
            ]
            try:
                receipt = acquire_receipt(
                    ordered_prefix_keys,
                    request_id=req_id,
                    probe_nonce=diagnostic_binding.probe_nonce,
                    pair_nonce=diagnostic_binding.pair_nonce,
                    pair_index=diagnostic_binding.pair_index,
                )
            except Exception as exc:
                self._fail_diagnostic_preload_gate(
                    diagnostic_binding,
                    f"receipt_{type(exc).__name__}",
                    prefix_keys=prefix_keys,
                    residency_classification=residency_classification,
                )
                return True
            receipt_covered_key_ids = self._diagnostic_receipt_covered_key_ids(
                receipt
            )
            expected_key_ids = sorted(_key_id(key) for key in ordered_prefix_keys)
            if receipt_covered_key_ids != expected_key_ids:
                self._release_diagnostic_receipt(
                    diagnostic_tier,
                    receipt,
                    "receipt_coverage_mismatch",
                )
                self._fail_diagnostic_preload_gate(
                    diagnostic_binding,
                    "receipt_coverage_mismatch",
                    prefix_keys=prefix_keys,
                    residency_classification=residency_classification,
                )
                return True
            diagnostic_receipts[diagnostic_tier] = receipt
            diagnostic_receipt_coverage[diagnostic_tier] = receipt_covered_key_ids
        ready_keys = [
            key
            for key in scan.ready_keys
            if self.primary_tier.lookup(key, scan.req_context) is True
        ]
        if ready_keys:
            self.primary_tier.prepare_read(ready_keys, scan.req_context)
        reserve = None
        try:
            if missing_keys:
                reserve = (
                    self.primary_tier.reserve_promotion(
                        missing_keys, scan.req_context
                    )
                    if isinstance(
                        self.primary_tier,
                        SAVERPrimaryTierOffloadingManager,
                    )
                    else self.primary_tier.prepare_write(
                        missing_keys, scan.req_context
                    )
                )
        except Exception as exc:
            for tier, receipt in diagnostic_receipts.items():
                self._release_diagnostic_receipt(
                    tier, receipt, "cpu_allocation_failed"
                )
            if diagnostic_binding is None:
                raise
            self._fail_diagnostic_preload_gate(
                diagnostic_binding,
                f"cpu_allocation_{type(exc).__name__}",
                prefix_keys=prefix_keys,
                residency_classification=residency_classification,
            )
            return True
        if missing_keys and reserve is None:
            for tier, receipt in diagnostic_receipts.items():
                self._release_diagnostic_receipt(
                    tier, receipt, "cpu_allocation_unavailable"
                )
            if ready_keys:
                self.primary_tier.complete_read(ready_keys, scan.req_context)
            return self._wait_for_promotion_resource(
                req_id,
                "cpu_allocation_unavailable",
                prefix_blocks=len(prefix_keys),
                missing_blocks=len(missing_keys),
                reserve_limit_blocks=reserve_limit,
                reserved_union_blocks=combined_count,
                saved_tokens=saved_tokens,
                load_blocks=wait_load_blocks,
                now_ns=now_ns,
            )

        allocated = list(reserve.keys_to_store) if reserve is not None else []
        if set(allocated) != set(missing_keys):
            for tier, receipt in diagnostic_receipts.items():
                self._release_diagnostic_receipt(
                    tier, receipt, "reservation_contract_mismatch"
                )
            if allocated:
                self.primary_tier.complete_write(
                    allocated,
                    scan.req_context,
                    False,
                )
            if ready_keys:
                self.primary_tier.complete_read(ready_keys, scan.req_context)
            self._mark_promotion_bypass(req_id, "reservation_contract_mismatch")
            return True
        if reserve is not None:
            assert isinstance(reserve.store_spec, CPULoadStoreSpec)
            block_ids = dict(zip(allocated, reserve.store_spec.block_ids))
        else:
            block_ids = {}

        if scan.terminal_key is not None:
            supersession_keys.add(scan.terminal_key)
        supersession_keys.difference_update(prefix_keys)

        plan = _PromotionPlan(
            req_context=scan.req_context,
            prefix_keys=set(prefix_keys),
            pinned_keys=set(ready_keys),
            pending_keys=set(load_keys),
            secondary_keys=set(load_keys),
            logical_position_by_key={
                key: logical_position_by_key[key] for key in prefix_keys
            },
            allocated_keys=tuple(allocated),
            started_ns=now_ns,
            last_progress_ns=now_ns,
            max_ready_blocks=len(ready_keys),
            diagnostic_receipts=diagnostic_receipts,
            supersession_keys=supersession_keys,
        )
        self._promotion_plans[req_id] = plan
        self._hold_reserved_keys(plan.prefix_keys)
        # This is the sole queue terminal for a successful CPU reservation.
        # Publish it before joining a shared flight or issuing secondary I/O so
        # a later submit/join failure remains an I/O-stage fallback rather than
        # an ambiguous missing queue outcome.
        wait_fields = self._promotion_wait_fields(req_id, now_ns=now_ns)
        self._clear_promotion_wait(req_id)
        self._saver_metrics.record(
            "promotion_plan_reserved",
            success=True,
            request_id=req_id,
            prefix_blocks=len(plan.prefix_keys),
            missing_blocks=len(load_keys),
            fresh_physical_blocks=len(missing_keys),
            coalesced_blocks=len(dependency_keys),
            pinned_blocks=len(plan.pinned_keys),
            active_owners=self._active_promotion_owners(),
            owner_limit=self._promotion_max_owners,
            reserve_limit_blocks=reserve_limit,
            reserved_union_blocks=combined_count,
            cpu_capacity_blocks=capacity,
            **wait_fields,
        )
        if diagnostic_binding is not None:
            receipt = next(iter(plan.diagnostic_receipts.values()))
            receipt_covered_key_ids = diagnostic_receipt_coverage[
                next(iter(plan.diagnostic_receipts))
            ]
            ordered_keys = [key for key in scan.keys if key in prefix_keys]
            key_position_pairs = sorted(
                (
                    {
                        "key_id": _key_id(key),
                        "logical_position": logical_position_by_key[key],
                    }
                    for key in ordered_keys
                ),
                key=lambda item: (
                    item["logical_position"],
                    item["key_id"],
                ),
            )
            # This flips only after the receipt has atomically covered the
            # entire selected prefix and before any SSD submission.  Future
            # scheduler retries may expose a primary-ready block only after
            # this terminal gate decision.
            diagnostic_binding.preload_gate_passed = True
            self._saver_metrics.record(
                "diagnostic_preload_gate_passed",
                success=True,
                request_id=req_id,
                evidence_contract=diagnostic_binding.schema,
                probe_nonce=diagnostic_binding.probe_nonce,
                pair_nonce=diagnostic_binding.pair_nonce,
                pair_index=diagnostic_binding.pair_index,
                gpu_local_tokens=diagnostic_binding.gpu_local_tokens,
                receipt_id=getattr(receipt, "receipt_id", ""),
                generation_digest=getattr(receipt, "generation_digest", ""),
                receipt_covered_blocks=len(receipt_covered_key_ids),
                receipt_covered_key_ids=receipt_covered_key_ids,
                key_ids=[_key_id(key) for key in ordered_keys],
                logical_positions=[
                    logical_position_by_key[key] for key in ordered_keys
                ],
                key_position_pairs=key_position_pairs,
                residency_classification=residency_classification,
            )

        for job_id, dependent_keys in dependency_jobs.items():
            token = self._promotion_job_tokens.get(job_id)
            if token is None or token.state != "running":
                self._fail_promotion_plan(req_id, "shared_flight_lost")
                return True
            token.consumers.add(req_id)
            plan.job_ids.add(job_id)
            waiter_joined_fields: dict[str, Any] = {
                "request_id": req_id,
                "job_id": job_id,
                "overlap_blocks": len(dependent_keys),
                "prefix_blocks": len(plan.prefix_keys),
            }
            if self._execution_funnel_enabled():
                waiter_joined_fields.update(
                    flight_generation=token.flight_generation,
                    key_ids=sorted(_key_id(key) for key in token.keys),
                    consumer_request_ids=sorted(token.consumers),
                    joined_monotonic_ns=time.monotonic_ns(),
                )
            self._saver_metrics.record(
                "promotion_waiter_joined",
                success=True,
                **waiter_joined_fields,
            )

        for tier, tier_keys in missing_by_tier.items():
            job_id = self._next_job_id()
            metadata = JobMetadata(
                job_id=job_id,
                keys=tier_keys,
                block_ids=np.asarray(
                    [block_ids[key] for key in tier_keys],
                    dtype=np.int64,
                ),
                is_promotion=True,
                req_context=scan.req_context,
            )
            self._transfer_jobs[job_id] = metadata
            token = _PromotionJobToken(
                req_id=req_id,
                keys=tuple(tier_keys),
                tier=tier,
                consumers={req_id},
                flight_generation=(
                    self._next_flight_generation()
                    if self._execution_funnel_enabled()
                    else 0
                ),
            )
            self._promotion_job_tokens[job_id] = token
            for key in tier_keys:
                if key in self._promotion_key_jobs:
                    raise RuntimeError("promotion key acquired two active flights")
                self._promotion_key_jobs[key] = job_id
            plan.job_ids.add(job_id)
            self._hold_reserved_keys(token.keys)
            try:
                diagnostic_receipt = plan.diagnostic_receipts.get(tier)
                submitted_monotonic_ns = (
                    time.monotonic_ns()
                    if self._execution_funnel_enabled()
                    else None
                )
                if diagnostic_receipt is None:
                    tier.submit_load(metadata)
                else:
                    submission = tier.submit_load_with_diagnostic_receipt(
                        metadata,
                        diagnostic_receipt,
                    )
                    plan.diagnostic_receipts.pop(tier, None)
                    if not (
                        getattr(submission, "lease_transferred", False)
                        and getattr(submission, "executor_enqueued", False)
                    ):
                        raise RuntimeError("diagnostic SSD load was not enqueued")
                if self._execution_funnel_enabled():
                    self._saver_metrics.record(
                        "promotion_flight_submitted",
                        success=True,
                        request_id=req_id,
                        job_id=job_id,
                        flight_generation=token.flight_generation,
                        key_ids=sorted(_key_id(key) for key in token.keys),
                        fresh_physical_blocks=len(token.keys),
                        consumer_request_ids=sorted(token.consumers),
                        submitted_monotonic_ns=submitted_monotonic_ns,
                    )
            except Exception as exc:
                self._transfer_jobs.pop(job_id, None)
                self._promotion_job_tokens.pop(job_id, None)
                for key in token.keys:
                    if self._promotion_key_jobs.get(key) == job_id:
                        self._promotion_key_jobs.pop(key, None)
                plan.job_ids.discard(job_id)
                self._release_reserved_keys(token.keys)
                self.primary_tier.complete_write(
                    token.keys,
                    plan.req_context,
                    False,
                )
                self._fail_promotion_plan(req_id, "ssd_load_submit_failed")
                self._saver_metrics.record(
                    "promotion_submit_failed",
                    success=False,
                    request_id=req_id,
                    job_id=job_id,
                    error=type(exc).__name__,
                )
                return True

        return True

    def _finalize_promotion_scans(self) -> None:
        now_ns = time.monotonic_ns()
        for req_id, plan in list(self._promotion_plans.items()):
            if now_ns - plan.last_progress_ns >= self._promotion_stall_timeout_ns:
                self._release_promotion_plan(
                    req_id,
                    "owner_stall_fallback",
                    now_ns=now_ns,
                )
                self._mark_promotion_bypass(
                    req_id,
                    "owner_stall_fallback",
                    fallback_stage="during_io",
                )
        queued_req_ids = list(self._promotion_queue)
        for queue_index, req_id in enumerate(queued_req_ids):
            if req_id not in self._promotion_queue:
                continue
            state = self._promotion_queue[req_id]
            if now_ns >= state.deadline_ns:
                self._mark_promotion_bypass(
                    req_id,
                    "resource_wait_budget_exhausted",
                    now_ns=now_ns,
                )
                continue
            scan = self._promotion_scans.get(req_id)
            if scan is None:
                continue
            if self._reserve_scan(scan, now_ns):
                self._promotion_scans.pop(req_id, None)
            else:
                # Strict FIFO: while the queue head still waits for a bounded
                # resource budget, a later request cannot reserve in this
                # scheduler step.  They still receive a non-reserving policy
                # and budget preflight so low-value waits fail open promptly.
                for successor_req_id in queued_req_ids[queue_index + 1 :]:
                    self._preflight_queued_waiter(successor_req_id, now_ns)
                break
        # Preserve queue-owned scans across scheduler steps; clearing them
        # would leave later FIFO waiters without data for their bounded
        # preflight.  Scans without an active queue owner are one-shot.
        for req_id in list(self._promotion_scans):
            if req_id not in self._promotion_queue:
                self._promotion_scans.pop(req_id, None)

    def _promotion_state_fields(self) -> dict[str, int]:
        """Return a read-only snapshot of live promotion and SSD read state."""
        promotion_transfers = {
            key
            for metadata in self._transfer_jobs.values()
            if metadata.is_promotion
            for key in metadata.keys
        }
        deferred = set(self._promotion_queue) | set(self._promotion_scans)
        tier_stats = [
            tier.stats() if hasattr(tier, "stats") else {}
            for tier in self.secondary_tiers
        ]
        return {
            "active_plans": len(self._promotion_plans),
            "promotion_scans": len(self._promotion_scans),
            "waiting_requests": len(self._promotion_queue),
            "key_flights": len(self._promotion_key_jobs),
            "physical_flight_jobs": len(self._promotion_job_tokens),
            "job_tokens": len(self._promotion_job_tokens),
            "promotion_transfer_jobs": sum(
                metadata.is_promotion for metadata in self._transfer_jobs.values()
            ),
            "deferred_requests": len(deferred),
            "reserved_ref_keys": len(self._promotion_reserved_refs),
            "reserved_refs": sum(self._promotion_reserved_refs.values()),
            "gpu_load_tracking_requests": len(self._gpu_load_secondary_keys),
            "capacity_probe_bindings": len(self._capacity_probe_bindings),
            "capacity_prepared_loads": len(self._capacity_prepared_loads),
            "capacity_store_manifests": len(self._capacity_store_manifests),
            # Staging is the manager-owned promotion transfer working set.
            # Tier queue and active-key counters remain separate below.
            "staging_blocks": len(promotion_transfers),
            "secondary_pending_read_jobs": sum(
                int(stats.get("pending_read_jobs", 0) or 0)
                for stats in tier_stats
            ),
            "secondary_pending_read_bytes": sum(
                int(stats.get("pending_read_bytes", 0) or 0)
                for stats in tier_stats
            ),
            "secondary_active_key_refs": sum(
                int(stats.get("active_key_ref_count", 0) or 0)
                for stats in tier_stats
            ),
            "secondary_active_read_refs": sum(
                int(stats.get("active_read_ref_count", 0) or 0)
                for stats in tier_stats
            ),
            "secondary_active_write_refs": sum(
                int(stats.get("active_write_ref_count", 0) or 0)
                for stats in tier_stats
            ),
            "secondary_queued_read_blocks": sum(
                int(stats.get("queued_read_blocks", 0) or 0)
                for stats in tier_stats
            ),
        }

    def _record_promotion_state_snapshot(
        self,
        *,
        trigger: str,
        request_id: str,
    ) -> None:
        if getattr(self._saver_metrics, "mode", "diagnostic") != "diagnostic":
            return
        self._saver_metrics.record(
            "promotion_state_snapshot",
            success=True,
            trigger=trigger,
            request_id=request_id,
            **self._promotion_state_fields(),
        )

    def on_schedule_end(self) -> None:
        self._maybe_process_finished_jobs()
        self._finalize_promotion_scans()
        self._processed_jobs_this_step = False
        self._flush_pending_promotions()
        for tier in self.secondary_tiers:
            tier.on_schedule_end()
        self._submit_deferred_backing()
        self._flush_external_lookup_summary()
        self._coordinator.advance_step()
        for binding in self._capacity_probe_bindings.values():
            if (
                binding.capacity_role == "progress"
                and not binding.progress_tick_recorded
            ):
                binding.progress_tick_recorded = True
                self._saver_metrics.record(
                    "capacity_progress_tick",
                    success=not binding.failed_reason,
                    failure_code=binding.failed_reason,
                    block_tokens=self._saver_hash_block_size,
                    **self._capacity_binding_fields(binding),
                )
        for plan in self._promotion_plans.values():
            plan.any_lookup_seen_this_step = False
        self._promotion_local_prefix_superseded.clear()

    def on_new_request(self, req_context: ReqContext):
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
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        key_list = list(keys)
        capacity_binding = self._capacity_probe_bindings.get(
            req_context.req_id
        )
        if (
            capacity_binding is not None
            and capacity_binding.capacity_role == "progress"
        ):
            if not key_list:
                return None
            capacity_binding.failed_reason = (
                capacity_binding.failed_reason or "progress_gpu_load_attempted"
            )
            self._saver_metrics.record(
                "capacity_progress_gpu_load_rejected",
                success=False,
                failure_code=capacity_binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(capacity_binding),
            )
            raise RuntimeError("capacity progress request attempted GPU load")
        diagnostic_binding = self._diagnostic_candidates.get(req_context.req_id)
        if (
            diagnostic_binding is not None
            and not diagnostic_binding.preload_gate_passed
        ):
            self._saver_metrics.record(
                "diagnostic_gpu_load_rejected",
                success=False,
                request_id=req_context.req_id,
                failure_code="preload_gate_not_terminal",
                gate_failure_code=diagnostic_binding.failed_reason,
            )
            raise RuntimeError(
                "same-boundary diagnostic GPU load attempted before preload gate"
            )
        try:
            spec = super().prepare_load(key_list, req_context)
        except Exception:
            self._release_ready_prefix_fallback(
                req_context.req_id,
                "gpu_load_prepare_failed",
            )
            if req_context.req_id in self._promotion_plans:
                self._release_promotion_plan(
                    req_context.req_id,
                    "gpu_load_prepare_failed",
                )
            raise
        if capacity_binding is not None:
            evidence, failure_code = self._capacity_load_evidence(
                capacity_binding,
                key_list,
            )
            existing_capacity_prepare = (
                req_context.req_id in self._capacity_prepared_loads
            )
            if existing_capacity_prepare:
                failure_code = failure_code or "duplicate_prepare_load"
            prepared = _CapacityPreparedLoad(
                request_id=req_context.req_id,
                key_set=set(key_list),
                evidence_fields=evidence,
                failure_code=failure_code,
            )
            if failure_code:
                capacity_binding.failed_reason = (
                    capacity_binding.failed_reason or failure_code
                )
            if not existing_capacity_prepare:
                self._capacity_prepared_loads[req_context.req_id] = prepared
            self._record_capacity_load_terminal(
                "capacity_external_gpu_load_prepared",
                prepared,
                success=not failure_code,
                failure_code=failure_code,
            )
        self._release_ready_prefix_fallback(req_context.req_id, "gpu_load_prepared")
        plan = self._promotion_plans.get(req_context.req_id)
        if plan is not None:
            prepared_secondary = set(key_list) & plan.secondary_keys
            if prepared_secondary:
                self._gpu_load_secondary_keys.setdefault(
                    req_context.req_id, set()
                ).update(prepared_secondary)
                positions = self._gpu_load_secondary_positions.setdefault(
                    req_context.req_id, {}
                )
                positions.update(
                    {
                        key: plan.logical_position_by_key[key]
                        for key in prepared_secondary
                        if key in plan.logical_position_by_key
                    }
                )
                prepared_fields: dict[str, Any] = {
                    "request_id": req_context.req_id,
                    "blocks": len(prepared_secondary),
                    "tokens": len(
                        {bytes(key[:-4]) for key in prepared_secondary}
                    ) * self._saver_hash_block_size,
                }
                if self._execution_funnel_enabled():
                    prepared_position_by_key = {
                        key: plan.logical_position_by_key[key]
                        for key in prepared_secondary
                        if key in plan.logical_position_by_key
                    }
                    if len(prepared_position_by_key) == len(prepared_secondary):
                        (
                            _prepared_positions,
                            prepared_groups,
                            prepared_expected_groups,
                            _prepared_group_evidence,
                        ) = self._external_gpu_load_groups(
                            prepared_secondary,
                            prepared_position_by_key,
                        )
                        prepared_logical_blocks = len(
                            self._complete_logical_positions(
                                prepared_groups,
                                prepared_expected_groups,
                            )
                        )
                        prepared_position_basis = "promotion_plan_prefix"
                    else:
                        prepared_logical_blocks = 0
                        prepared_position_basis = "unavailable"
                    prepared_key_position_pairs = sorted(
                        (
                            {
                                "key_id": _key_id(key),
                                "group_index": int(get_offload_group_idx(key)),
                                "logical_position": prepared_position_by_key[key],
                            }
                            for key in prepared_secondary
                            if key in prepared_position_by_key
                        ),
                        key=lambda item: (
                            item["logical_position"],
                            item["group_index"],
                            item["key_id"],
                        ),
                    )
                    prepared_fields.update(
                        physical_key_blocks=len(prepared_secondary),
                        physical_key_tokens=len(prepared_secondary)
                        * self._saver_hash_block_size,
                        logical_blocks=prepared_logical_blocks,
                        logical_tokens=prepared_logical_blocks
                        * self._saver_hash_block_size,
                        position_basis=prepared_position_basis,
                        key_position_pairs=prepared_key_position_pairs,
                    )
                    source_map = self._gpu_load_secondary_sources.setdefault(
                        req_context.req_id, {}
                    )
                    plan_sources = getattr(plan, "ready_source_jobs", {})
                    source_map.update(
                        {
                            key: plan_sources[key]
                            for key in prepared_secondary
                            if key in plan_sources
                        }
                    )
                    source_pairs = sorted(
                        {
                            source_map[key]
                            for key in prepared_secondary
                            if key in source_map
                        }
                    )
                    prepared_fields.update(
                        key_ids=sorted(
                            _key_id(key) for key in prepared_secondary
                        ),
                        source_job_ids=[
                            job_id for job_id, _generation in source_pairs
                        ],
                        source_flight_generations=[
                            generation for _job_id, generation in source_pairs
                        ],
                        source_flights=[
                            {
                                "job_id": job_id,
                                "flight_generation": generation,
                            }
                            for job_id, generation in source_pairs
                        ],
                        key_source_flights=sorted(
                            (
                                {
                                    "key_id": _key_id(key),
                                    "job_id": source_map[key][0],
                                    "flight_generation": source_map[key][1],
                                }
                                for key in prepared_secondary
                                if key in source_map
                            ),
                            key=lambda item: item["key_id"],
                        ),
                    )
                self._saver_metrics.record(
                    "promotion_gpu_load_prepared",
                    success=True,
                    **prepared_fields,
                )
        if self._execution_funnel_enabled() and key_list:
            secondary_sources = self._gpu_load_secondary_sources.get(
                req_context.req_id, {}
            )
            secondary_positions = self._gpu_load_secondary_positions.get(
                req_context.req_id, {}
            )
            plan_sources = (
                {} if plan is None else getattr(plan, "ready_source_jobs", {})
            )
            plan_positions = (
                {} if plan is None else plan.logical_position_by_key
            )
            source_by_key: dict[OffloadKey, dict[str, Any]] = {}
            position_by_key: dict[OffloadKey, int] = {}
            for key in key_list:
                position = plan_positions.get(
                    key, secondary_positions.get(key)
                )
                if position is not None:
                    position_by_key[key] = position
                if plan is None or key not in plan.secondary_keys:
                    source_by_key[key] = {"source": "cpu_primary"}
                    continue
                source_flight = secondary_sources.get(key) or plan_sources.get(key)
                if source_flight is not None:
                    source_by_key[key] = {
                        "source": "ssd_promotion",
                        "job_id": source_flight[0],
                        "flight_generation": source_flight[1],
                    }
            if len(position_by_key) == len(key_list):
                position_basis = "promotion_plan_prefix"
            else:
                position_by_key = self._logical_position_by_key(key_list)
                position_basis = "prepare_key_order"
            if self._record_external_gpu_load(
                "external_gpu_load_prepared",
                req_context.req_id,
                key_list,
                source_by_key,
                position_by_key,
                position_basis,
            ):
                self._external_gpu_load_attributions[req_context.req_id] = (
                    _ExternalGpuLoadAttribution(
                        source_by_key=source_by_key,
                        logical_position_by_key=position_by_key,
                        position_basis=position_basis,
                    )
                )
        if plan is not None:
            # prepare_load has acquired the normal GPU-transfer references, so
            # the temporary prefix-assembly pins can now be released safely.
            self._release_promotion_plan(req_context.req_id, "gpu_load_prepared")
        return spec

    def complete_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        key_list = list(keys)
        capacity_binding = self._capacity_probe_bindings.get(
            req_context.req_id
        )
        if (
            capacity_binding is not None
            and capacity_binding.capacity_role == "progress"
        ):
            if not key_list:
                return
            capacity_binding.failed_reason = (
                capacity_binding.failed_reason or "progress_gpu_load_attempted"
            )
            self._saver_metrics.record(
                "capacity_progress_gpu_load_rejected",
                success=False,
                failure_code=capacity_binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(capacity_binding),
            )
            raise RuntimeError("capacity progress request completed GPU load")
        prepared_capacity = self._capacity_prepared_loads.pop(
            req_context.req_id, None
        )
        try:
            super().complete_load(key_list, req_context)
        except BaseException as exc:
            if prepared_capacity is not None:
                self._record_capacity_load_terminal(
                    "capacity_external_gpu_load_completed",
                    prepared_capacity,
                    success=False,
                    failure_code=f"upstream_{type(exc).__name__}",
                )
            raise
        secondary_keys = self._gpu_load_secondary_keys.pop(
            req_context.req_id, set()
        )
        secondary_positions = self._gpu_load_secondary_positions.pop(
            req_context.req_id, {}
        )
        secondary_sources = (
            self._gpu_load_secondary_sources.pop(req_context.req_id, {})
            if self._execution_funnel_enabled()
            else {}
        )
        if self._execution_funnel_enabled() and key_list:
            attribution = self._external_gpu_load_attributions.pop(
                req_context.req_id, None
            )
            self._record_external_gpu_load(
                "external_gpu_load_completed",
                req_context.req_id,
                key_list,
                {} if attribution is None else attribution.source_by_key,
                (
                    None
                    if attribution is None
                    else attribution.logical_position_by_key
                ),
                (
                    "prepare_key_order"
                    if attribution is None
                    else attribution.position_basis
                ),
        )
        completed = set(key_list) & secondary_keys
        if completed:
            key_position_pairs = sorted(
                (
                    {
                        "key_id": _key_id(key),
                        "logical_position": secondary_positions[key],
                    }
                    for key in completed
                    if key in secondary_positions
                ),
                key=lambda item: (
                    item["logical_position"],
                    item["key_id"],
                ),
            )
            completed_fields: dict[str, Any] = {
                "request_id": req_context.req_id,
                "blocks": len(completed),
                "tokens": len({bytes(key[:-4]) for key in completed})
                * self._saver_hash_block_size,
                "completed_key_ids": sorted(_key_id(key) for key in completed),
                "completed_logical_positions": sorted(
                    {
                        secondary_positions[key]
                        for key in completed
                        if key in secondary_positions
                    }
                ),
                "key_position_pairs": key_position_pairs,
            }
            if self._execution_funnel_enabled():
                if all(key in secondary_positions for key in completed):
                    (
                        _completed_positions,
                        completed_groups,
                        completed_expected_groups,
                        _completed_group_evidence,
                    ) = self._external_gpu_load_groups(
                        completed,
                        secondary_positions,
                    )
                    completed_logical_blocks = len(
                        self._complete_logical_positions(
                            completed_groups,
                            completed_expected_groups,
                        )
                    )
                    completed_position_basis = "promotion_plan_prefix"
                else:
                    completed_logical_blocks = 0
                    completed_position_basis = "unavailable"
                enriched_key_position_pairs = sorted(
                    (
                        {
                            "key_id": _key_id(key),
                            "group_index": int(get_offload_group_idx(key)),
                            "logical_position": secondary_positions[key],
                        }
                        for key in completed
                        if key in secondary_positions
                    ),
                    key=lambda item: (
                        item["logical_position"],
                        item["group_index"],
                        item["key_id"],
                    ),
                )
                completed_fields.update(
                    physical_key_blocks=len(completed),
                    physical_key_tokens=len(completed)
                    * self._saver_hash_block_size,
                    logical_blocks=completed_logical_blocks,
                    logical_tokens=completed_logical_blocks
                    * self._saver_hash_block_size,
                    position_basis=completed_position_basis,
                    key_position_pairs=enriched_key_position_pairs,
                )
                source_pairs = sorted(
                    {
                        secondary_sources[key]
                        for key in completed
                        if key in secondary_sources
                    }
                )
                completed_fields.update(
                    source_job_ids=[
                        job_id for job_id, _generation in source_pairs
                    ],
                    source_flight_generations=[
                        generation for _job_id, generation in source_pairs
                    ],
                    source_flights=[
                        {
                            "job_id": job_id,
                            "flight_generation": generation,
                        }
                        for job_id, generation in source_pairs
                    ],
                    key_source_flights=sorted(
                        (
                            {
                                "key_id": _key_id(key),
                                "job_id": secondary_sources[key][0],
                                "flight_generation": secondary_sources[key][1],
                            }
                            for key in completed
                            if key in secondary_sources
                        ),
                        key=lambda item: item["key_id"],
                    ),
                )
            self._saver_metrics.record(
                "promotion_gpu_load_completed",
                success=True,
                **completed_fields,
            )
        capacity_binding = self._capacity_probe_bindings.get(
            req_context.req_id
        )
        if capacity_binding is not None:
            if prepared_capacity is None:
                missing = _CapacityPreparedLoad(
                    request_id=req_context.req_id,
                    key_set=set(),
                    evidence_fields={
                        **self._capacity_binding_fields(capacity_binding),
                        "block_tokens": self._saver_hash_block_size,
                        "expected_kv_groups": int(
                            self._coordinator.expected_kv_groups
                        ),
                        "blocks": 0,
                        "tokens": 0,
                        "completed_key_ids": [],
                        "key_position_pairs": [],
                        "complete_group_positions": [],
                        "cpu_complete_group_positions": [],
                        "ssd_complete_group_positions": [],
                        "complete_tokens": 0,
                        "cpu_complete_tokens": 0,
                        "ssd_complete_tokens": 0,
                    },
                    failure_code="missing_prepare_evidence",
                )
                capacity_binding.failed_reason = (
                    capacity_binding.failed_reason or missing.failure_code
                )
                self._record_capacity_load_terminal(
                    "capacity_external_gpu_load_completed",
                    missing,
                    success=False,
                    failure_code=missing.failure_code,
                )
            else:
                failure_code = (
                    prepared_capacity.failure_code
                    or capacity_binding.failed_reason
                )
                if set(key_list) != prepared_capacity.key_set:
                    failure_code = (
                        failure_code or "prepare_complete_key_mismatch"
                    )
                if failure_code:
                    capacity_binding.failed_reason = (
                        capacity_binding.failed_reason or failure_code
                    )
                self._record_capacity_load_terminal(
                    "capacity_external_gpu_load_completed",
                    prepared_capacity,
                    success=not failure_code,
                    failure_code=failure_code,
                )
        self._record_promotion_state_snapshot(
            trigger="gpu_load_completed",
            request_id=req_context.req_id,
        )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        capacity_binding = self._capacity_probe_bindings.get(
            req_context.req_id
        )
        if (
            capacity_binding is not None
            and capacity_binding.capacity_role == "progress"
        ):
            if not list(keys):
                return
            capacity_binding.failed_reason = (
                capacity_binding.failed_reason or "progress_store_attempted"
            )
            self._saver_metrics.record(
                "capacity_progress_store_rejected",
                success=False,
                failure_code=capacity_binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(capacity_binding),
            )
            raise RuntimeError("capacity progress request completed KV store")
        if not self._execution_funnel_enabled():
            if self._backing_mode == "eager" or not self.secondary_tiers:
                super().complete_store(keys, req_context, success)
                return
            self.primary_tier.complete_store(keys, req_context, success)
            return
        key_list = list(keys)
        if self._backing_mode == "eager" or not self.secondary_tiers:
            super().complete_store(key_list, req_context, success)
            if success:
                self._record_promotion_producer_overlap(key_list, req_context)
            return
        self.primary_tier.complete_store(key_list, req_context, success)
        if success:
            self._record_promotion_producer_overlap(key_list, req_context)

    def _record_promotion_producer_overlap(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Observe CPU producers that overlap a running SSD flight.

        This is deliberately post-``complete_store(success=True)`` and
        observational.  ``prepare_store`` is merely an attempted producer;
        neither it nor this event may cancel a flight or synthesize an
        external hit.
        """
        if not self._execution_funnel_enabled():
            return
        produced = set(keys)
        if not produced:
            return
        for job_id, token in tuple(self._promotion_job_tokens.items()):
            if token.state != "running":
                continue
            overlap = produced & set(token.keys)
            if not overlap:
                continue
            self._saver_metrics.record(
                "promotion_producer_overlap",
                success=True,
                producer_request_id=req_context.req_id,
                job_id=job_id,
                flight_generation=token.flight_generation,
                key_ids=sorted(_key_id(key) for key in overlap),
                flight_key_ids=sorted(_key_id(key) for key in token.keys),
                consumer_request_ids=sorted(token.consumers),
                overlap_blocks=len(overlap),
                overlap_scope=(
                    "entire_flight"
                    if len(overlap) == len(token.keys)
                    else "partial_flight"
                ),
                observed_monotonic_ns=time.monotonic_ns(),
            )

    def _submit_deferred_backing(self) -> None:
        if self._backing_mode != "deferred" or not self.secondary_tiers:
            return
        if not isinstance(self.primary_tier, SAVERPrimaryTierOffloadingManager):
            return
        promotion_plans = getattr(self, "_promotion_plans", {})
        promotion_queue = getattr(self, "_promotion_queue", {})
        promotion_scans = getattr(self, "_promotion_scans", {})
        if promotion_plans or promotion_queue or promotion_scans:
            self._record_backing_deferred(
                "foreground_read_priority",
                pending_reads=0,
                active_promotions=len(promotion_plans),
                waiting_promotions=len(promotion_queue),
                pending_scans=len(promotion_scans),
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
        if pending_reads:
            self._record_backing_deferred(
                "foreground_read_priority",
                pending_reads=pending_reads,
                active_promotions=0,
                waiting_promotions=0,
                pending_scans=0,
            )
            return
        if pending_writes >= self._backing_max_inflight_jobs:
            self._record_backing_deferred(
                "write_job_budget",
                pending_writes=pending_writes,
                limit=self._backing_max_inflight_jobs,
            )
            return
        pressure = self.primary_tier.cpu_pressure()
        urgent = self._coordinator.urgent_backing_keys()
        active_requests = self._coordinator.active_request_count()
        if not urgent and active_requests > self._backing_max_active_requests:
            self._record_backing_deferred(
                "foreground_request_budget",
                active_requests=active_requests,
                limit=self._backing_max_active_requests,
            )
            return
        entered_pressure_episode = (
            pressure >= self._backing_high_watermark
            and not self._backing_pressure_active
        )
        if pressure >= self._backing_high_watermark:
            self._backing_pressure_active = True
        elif pressure <= self._backing_low_watermark:
            self._backing_pressure_active = False
            self._backing_pressure_credit_blocks = 0
            self._backing_pressure_initial_deficit = 0
            self._backing_pressure_best_deficit = 0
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
            tier.submit_store(metadata)
            submitted.extend(keys)
        self._coordinator.consume_urgent_backing(submitted)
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
        capacity_binding = self._capacity_probe_bindings.get(req_id)
        if capacity_binding is not None and capacity_binding.capacity_role == "progress":
            if not capacity_binding.progress_tick_recorded:
                capacity_binding.failed_reason = (
                    capacity_binding.failed_reason
                    or "progress_schedule_tick_not_observed"
                )
            self._saver_metrics.record(
                "capacity_progress_complete",
                success=not capacity_binding.failed_reason,
                failure_code=capacity_binding.failed_reason,
                block_tokens=self._saver_hash_block_size,
                **self._capacity_binding_fields(capacity_binding),
            )
        if (
            capacity_binding is not None
            and capacity_binding.capacity_role == "materialize"
            and req_id not in self._capacity_store_manifests
        ):
            missing_manifest = _CapacityStoreManifest(
                request_id=req_id,
                requested_key_ids=(),
                selected_key_ids=(),
                failure_code="primary_prepare_store_not_observed",
            )
            self._capacity_store_manifests[req_id] = missing_manifest
            capacity_binding.failed_reason = (
                capacity_binding.failed_reason or missing_manifest.failure_code
            )
            self._record_capacity_store_manifest(
                capacity_binding,
                missing_manifest,
            )
        elif (
            capacity_binding is not None
            and capacity_binding.capacity_role == "materialize"
        ):
            manifest = self._capacity_store_manifests[req_id]
            expected_groups = int(self._coordinator.expected_kv_groups)
            expected_requested_keys = (
                capacity_binding.prompt_tokens
                // self._saver_hash_block_size
                * expected_groups
            )
            failure_code = ""
            if (
                expected_requested_keys <= 0
                or len(manifest.requested_key_ids) != expected_requested_keys
            ):
                failure_code = "incomplete_requested_store_manifest"
            terminal = _CapacityStoreManifest(
                request_id=manifest.request_id,
                requested_key_ids=manifest.requested_key_ids,
                selected_key_ids=manifest.selected_key_ids,
                failure_code=failure_code,
            )
            if failure_code:
                capacity_binding.failed_reason = (
                    capacity_binding.failed_reason or failure_code
                )
            self._record_capacity_store_manifest(
                capacity_binding,
                terminal,
                event="capacity_store_manifest_finalized",
            )
        abandoned_capacity_load = self._capacity_prepared_loads.pop(
            req_id, None
        )
        if abandoned_capacity_load is not None:
            failure_code = (
                abandoned_capacity_load.failure_code
                or "request_finished_before_gpu_load_complete"
            )
            self._record_capacity_load_terminal(
                "capacity_external_gpu_load_completed",
                abandoned_capacity_load,
                success=False,
                failure_code=failure_code,
            )
        self._release_ready_prefix_fallback(req_id, "request_finished")
        if req_id in self._promotion_plans:
            self._release_promotion_plan(req_id, "request_finished")
        super().on_request_finished(req_context)
        self._promotion_bypass.discard(req_id)
        self._promotion_local_prefix_superseded.discard(req_id)
        self._clear_promotion_wait(req_id)
        self._promotion_scans.pop(req_id, None)
        self._promotion_ready_fallbacks.pop(req_id, None)
        self._promotion_cutoff_keys.pop(req_id, None)
        self._gpu_load_secondary_keys.pop(req_id, None)
        self._gpu_load_secondary_positions.pop(req_id, None)
        self._gpu_load_secondary_sources.pop(req_id, None)
        if self._execution_funnel_enabled():
            self._external_gpu_load_attributions.pop(req_id, None)
        self._diagnostic_candidates.pop(req_id, None)
        self._capacity_probe_bindings.pop(req_id, None)
        if capacity_binding is None or capacity_binding.capacity_role != "progress":
            self._record_promotion_state_snapshot(
                trigger="request_finished",
                request_id=req_id,
            )

    def shutdown(self) -> None:
        for req_id in list(self._promotion_ready_fallbacks):
            self._release_ready_prefix_fallback(req_id, "shutdown")
        for req_id in list(self._promotion_plans):
            self._release_promotion_plan(req_id, "shutdown")
        self._diagnostic_candidates.clear()
        self._capacity_store_manifests.clear()
        for prepared in self._capacity_prepared_loads.values():
            self._record_capacity_load_terminal(
                "capacity_external_gpu_load_completed",
                prepared,
                success=False,
                failure_code=prepared.failure_code or "shutdown_before_complete",
            )
        self._capacity_prepared_loads.clear()
        self._capacity_probe_bindings.clear()
        # Secondary shutdown waits for its physical I/O. Only after that point
        # may unpublished CPU reservations be returned to the allocator.
        for tier in self.secondary_tiers:
            tier.shutdown()
        for job_id, metadata in list(self._transfer_jobs.items()):
            if metadata.is_promotion:
                token = self._promotion_job_tokens.pop(job_id, None)
                if token is not None:
                    for key in token.keys:
                        if self._promotion_key_jobs.get(key) == job_id:
                            self._promotion_key_jobs.pop(key, None)
                    self._release_reserved_keys(token.keys)
                self.primary_tier.complete_write(
                    metadata.keys,
                    metadata.req_context,
                    False,
                )
            else:
                self.primary_tier.complete_read(metadata.keys, metadata.req_context)
            self._transfer_jobs.pop(job_id, None)
        for req_id, plan in list(self._promotion_plans.items()):
            self.primary_tier.complete_write(
                plan.allocated_keys,
                plan.req_context,
                False,
            )
            for job_id in plan.job_ids:
                token = self._promotion_job_tokens.pop(job_id, None)
                if token is not None:
                    self._release_reserved_keys(token.keys)
                self._transfer_jobs.pop(job_id, None)
            plan.job_ids.clear()
            self._release_plan_ownership(plan, "shutdown")
            self._promotion_plans.pop(req_id, None)
        self._promotion_job_tokens.clear()
        self._promotion_key_jobs.clear()
        self._gpu_load_secondary_keys.clear()
        self._gpu_load_secondary_positions.clear()
        self._gpu_load_secondary_sources.clear()
        if self._execution_funnel_enabled():
            self._external_gpu_load_attributions.clear()
        self._promotion_reserved_refs.clear()
        self._promotion_scans.clear()
        self._promotion_queue.clear()
        self._promotion_ready_fallbacks.clear()
        self._promotion_bypass.clear()
        self._promotion_local_prefix_superseded.clear()
        self._promotion_cutoff_keys.clear()
        self._flush_external_lookup_summary()
        self._coordinator.emit_feature_summary()
        self.primary_tier.shutdown()
        self._saver_metrics.flush()
