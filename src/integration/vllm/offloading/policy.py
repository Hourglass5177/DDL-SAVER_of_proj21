"""Small scheduler-side policy adapter for LRU and chain replacement."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import islice
from typing import Any, cast

from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)
from src.saver.engine.regret2 import (
    REGRET2_EXPERTS,
    Regret2Engine,
    Regret2Plan,
)
from src.saver.engine.resident_index import (
    ResidentCandidate,
    ResidentCandidateIndex,
    ResidentCandidatePlan,
    ResidentValue,
)

from .prefix_closure_adapter import PrefixClosureAdapter


class Tier(IntEnum):
    GPU = 0
    CPU = 1
    SSD = 2


@dataclass(frozen=True)
class SAVERDecision:
    action: str
    admit: bool
    target_tier: Tier | None
    score: float
    reason: str
    backing_tier: Tier | None = None


@dataclass(frozen=True)
class PolicySignals:
    tier: Tier
    pressure: float | None
    required_units: int
    request_id: str | None = None


@dataclass(frozen=True)
class PolicySnapshot:
    token_start: int
    token_count: int
    access_count: int
    reuse_count: int
    request_seen_count: int
    ref_count: int
    gpu_resident: bool
    cpu_resident: bool
    ssd_resident: bool


@dataclass(frozen=True)
class PromotionSourceSlotOffer:
    """One exact LRU victim set offered after promotion backing shortfall."""

    victim_keys: tuple[OffloadKey, ...]
    exchange_keys: tuple[OffloadKey, ...]
    initial_safe_blocks: int

    @property
    def required_victims(self) -> int:
        return len(self.victim_keys)


@dataclass
class _SignalState:
    token_start: int = 0
    token_count: int = 0
    access_count: int = 0
    reuse_count: int = 0
    last_access_step: int = 0
    logical_position_known: bool = False
    request_positions: dict[str, int] = field(default_factory=dict)
    active_requests: set[str] = field(default_factory=set)
    finished_owners: int = 0
    latest_request_id: str = ""
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ssd_backing_attempts: int = 0


@dataclass(frozen=True)
class _RecomputeProfile:
    total_cost_us: float
    token_count: int


@dataclass(frozen=True)
class _Regret2CandidateGroup:
    content_id: bytes
    keys: tuple[OffloadKey, ...]
    release_units: int
    lru_order: int


@dataclass(frozen=True)
class _PhysicalRegret2Plan:
    """A caller-owned physical plan used as the LRU baseline."""

    expert: str
    candidates: tuple[_Regret2CandidateGroup, ...]

    @property
    def release_units(self) -> int:
        return sum(group.release_units for group in self.candidates)

    @property
    def logical_content_ids(self) -> tuple[bytes, ...]:
        return tuple(group.content_id for group in self.candidates)

    @property
    def physical_keys(self) -> tuple[OffloadKey, ...]:
        return tuple(key for group in self.candidates for key in group.keys)


def _accumulate_hot_path(
    profile: dict[str, int | float], field: str, value: float
) -> None:
    profile[field] = profile.get(field, 0) + value


class SAVERPolicyCoordinator:
    """Own request observations, SSD staging state and chain feedback."""

    admission_enabled = False

    def __init__(
        self,
        *,
        block_tokens: int,
        metrics: Any | None = None,
        ssd_enabled: bool = False,
        backing_mode: str = "eager",
        backing_retry_limit: int = 2,
        store_admission_mode: str = "all",
        store_probation_tokens: int | None = None,
        store_frontier_growth_factor: int | None = None,
        expected_kv_groups: int = 1,
        max_entries: int = 64_000,
        policy_mode: str = "chain",
        regret2_hot_path_profiling: bool = False,
        prefix_closure_mode: str = "off",
        logical_group_bytes: int | None = None,
    ) -> None:
        self.block_tokens = max(1, int(block_tokens))
        self.metrics = metrics
        self.ssd_enabled = bool(ssd_enabled)
        self.backing_mode = str(backing_mode).lower()
        self.backing_retry_limit = max(1, int(backing_retry_limit))
        self.store_admission_mode = str(store_admission_mode).lower()
        self.store_probation_tokens = max(
            self.block_tokens,
            int(store_probation_tokens or self.block_tokens * 16),
        )
        self.store_frontier_growth_factor = int(
            store_frontier_growth_factor or 1
        )
        self.store_frontier_mode = (
            "all"
            if self.store_admission_mode == "all"
            else (
                "linear"
                if self.store_frontier_growth_factor == 1
                else "geometric"
            )
        )
        self.expected_kv_groups = max(1, int(expected_kv_groups))
        self.max_entries = max(1, int(max_entries))
        self.prefix_closure_mode = str(prefix_closure_mode).lower()
        if self.prefix_closure_mode not in {"off", "online"}:
            raise ValueError("prefix_closure_mode must be off or online")
        self.prefix_closure_enabled = self.prefix_closure_mode != "off"
        if self.prefix_closure_enabled:
            if (
                isinstance(logical_group_bytes, bool)
                or not isinstance(logical_group_bytes, int)
                or logical_group_bytes <= 0
            ):
                raise ValueError(
                    "logical_group_bytes must be positive in prefix closure mode"
                )
            self.logical_group_bytes = logical_group_bytes
        else:
            self.logical_group_bytes = None
        self.policy_mode = str(policy_mode).lower()
        if self.policy_mode not in {"lru", "chain", "regret2"}:
            raise ValueError("policy_mode must be lru, chain or regret2")
        if self.backing_mode not in {"eager", "deferred"}:
            raise ValueError("backing_mode must be eager or deferred")
        if self.store_admission_mode not in {"all", "adaptive"}:
            raise ValueError("store_admission_mode must be all or adaptive")
        if self.store_frontier_growth_factor < 1:
            raise ValueError("store_frontier_growth_factor must be positive")
        self.eviction_engine = (
            EvidenceGatedChainSurvivalEngine()
            if self.policy_mode == "chain"
            else None
        )
        self.regret2_engine = (
            Regret2Engine(
                block_tokens=self.block_tokens,
            )
            if self.policy_mode == "regret2"
            else None
        )
        self._regret2_hot_path_profiles: (
            dict[str, dict[str, int | float]] | None
        ) = {} if regret2_hot_path_profiling else None
        self.resident_candidates = ResidentCandidateIndex(
            ("cpu", "ssd"),
        )
        self._states: OrderedDict[OffloadKey, _SignalState] = OrderedDict()
        self._cpu_blocks: dict[OffloadKey, BlockStatus] = {}
        self._keys_by_text: dict[str, OffloadKey] = {}
        self._keys_by_content: dict[bytes, set[OffloadKey]] = {}
        self._request_keys: dict[str, set[OffloadKey]] = {}
        self._request_order: dict[str, list[bytes]] = {}
        self._request_positions: dict[str, dict[bytes, int]] = {}
        self._request_authoritative_positions: dict[
            str, dict[bytes, int]
        ] = {}
        self._active_request_ids: set[str] = set()
        self._initial_gpu_prefix_blocks: dict[str, int] = {}
        self._ready_keys: dict[str, set[OffloadKey]] = {}
        self._ready_groups: dict[str, dict[bytes, set[int]]] = {}
        self._request_reused: dict[str, dict[bytes, bool]] = {}
        self._chain_generations: dict[str, int] = {}
        self._chain_generation_seq = 0
        self._urgent_backing: OrderedDict[OffloadKey, None] = OrderedDict()
        self._inflight_backing: set[OffloadKey] = set()
        self._recompute_profiles: dict[str, _RecomputeProfile] = {}
        self._step = 0
        self._cpu_pressure: float | None = None
        self._ssd_load_cost_us: float | None = None
        self._ssd_store_cost_us: float | None = None
        self._cpu_load_cost_us: float | None = None
        self._recompute_cost_us: float | None = None
        self._recompute_started_ns: dict[str, int] = {}
        self._content_epochs: dict[bytes, int] = {}
        self._content_epoch_sequence = 0
        self._gpu_residency_probe: Callable[[OffloadKey], bool] | None = None
        self._gpu_access_staged: dict[
            str, OrderedDict[OffloadKey, tuple[int, bool]]
        ] = {}
        self._recompute_feedback_epochs: dict[
            str, dict[bytes, int | None]
        ] = {}
        self._prefix_closure = (
            PrefixClosureAdapter(
                block_tokens=self.block_tokens,
                logical_group_bytes=cast(int, self.logical_group_bytes),
                expected_group_count=self.expected_kv_groups,
                metrics=self.metrics,
            )
            if self.prefix_closure_enabled
            else None
        )
        self.prefix_closure_index = (
            self._prefix_closure.index
            if self._prefix_closure is not None
            else None
        )

    @staticmethod
    def content_id(key: OffloadKey) -> bytes:
        """Return vLLM's native content identity as an opaque value."""

        return bytes(get_offload_block_hash(key))

    @staticmethod
    def _key_text(key: OffloadKey) -> str:
        return (
            f"{get_offload_block_hash(key).hex()}:"
            f"g{int(get_offload_group_idx(key))}"
        )

    def begin_gpu_apc_reset(self) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.begin_gpu_reset()

    def complete_gpu_apc_reset(self) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.complete_gpu_reset()

    def evict_gpu_apc(self, key: OffloadKey) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_physical(
                "gpu", key, ready=False, state="not_ready"
            )

    def censor_native_victims(
        self,
        request_id: str,
        candidate_count: int,
        reason: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.censor_gpu_candidates(
                request_id,
                candidate_count=candidate_count,
                reason=reason,
            )

    def censor_prefix_request(
        self,
        request_id: str,
        *,
        reason: str,
        source: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.censor_request(
                request_id,
                reason=reason,
                source=source,
            )

    def _publish_prefix_physical_event(
        self,
        tier: str,
        key: OffloadKey,
        *,
        ready: bool,
        state: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_physical(
                tier,
                key,
                ready=ready,
                state=state,
            )

    def _publish_prefix_physical_events(
        self,
        tier: str,
        keys: Iterable[OffloadKey],
        *,
        ready: bool,
        state: str,
    ) -> None:
        if self._prefix_closure is not None:
            self._prefix_closure.publish_many(
                tier,
                keys,
                ready=ready,
                state=state,
            )

    def _state(self, key: OffloadKey) -> _SignalState:
        state = self._states.get(key)
        if state is None:
            state = _SignalState(
                token_count=self.block_tokens,
                ssd_backing_state=(
                    "not_requested" if self.ssd_enabled else "unavailable"
                ),
            )
            self._states[key] = state
            self._keys_by_text[self._key_text(key)] = key
            self._keys_by_content.setdefault(self.content_id(key), set()).add(key)
            self._trim_states(key)
        else:
            self._states.move_to_end(key)
        return state

    def _trim_states(self, protected: OffloadKey | None = None) -> None:
        while len(self._states) > self.max_entries:
            victim = next(
                (
                    key
                    for key, state in self._states.items()
                    if key != protected
                    and not state.active_requests
                    and not state.cpu_resident
                    and not state.ssd_resident
                    and key not in self._inflight_backing
                ),
                None,
            )
            if victim is None:
                return
            self._states.pop(victim)
            self._cpu_blocks.pop(victim, None)
            self._urgent_backing.pop(victim, None)
            self._inflight_backing.discard(victim)
            self._keys_by_text.pop(self._key_text(victim), None)
            content = self.content_id(victim)
            keys = self._keys_by_content.get(content)
            if keys is not None:
                keys.discard(victim)
                if not keys:
                    self._keys_by_content.pop(content)

    @property
    def victim_selection_enabled(self) -> bool:
        return self.expected_kv_groups == 1

    @property
    def victim_observation_enabled(self) -> bool:
        return self.prefix_closure_enabled

    @property
    def access_tracking_enabled(self) -> bool:
        return self.regret2_engine is not None

    @property
    def prefix_closure_tracking_enabled(self) -> bool:
        return self.prefix_closure_enabled

    def _complete_regret2_groups(
        self, keys: Iterable[OffloadKey]
    ) -> tuple[_Regret2CandidateGroup, ...]:
        grouped: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in keys:
            grouped.setdefault(self.content_id(key), []).append(key)
        expected = set(range(self.expected_kv_groups))
        groups: list[_Regret2CandidateGroup] = []
        for order, (content_id, group_keys) in enumerate(grouped.items()):
            ordered = tuple(sorted(group_keys, key=get_offload_group_idx))
            if (
                len(ordered) != self.expected_kv_groups
                or {int(get_offload_group_idx(key)) for key in ordered}
                != expected
            ):
                continue
            groups.append(
                _Regret2CandidateGroup(
                    content_id,
                    ordered,
                    len(ordered),
                    order,
                )
            )
        return tuple(groups)

    def make_regret2_baseline_plan(
        self,
        expert: str,
        keys: Iterable[OffloadKey],
    ) -> _PhysicalRegret2Plan | None:
        """Wrap one caller-native, executable victim order for arbitration."""

        physical_keys = tuple(keys)
        if len(physical_keys) != len(set(physical_keys)):
            return None
        groups = self._complete_regret2_groups(physical_keys)
        if sum(group.release_units for group in groups) != len(physical_keys):
            return None
        return _PhysicalRegret2Plan(str(expert), groups)

    def make_regret2_reuse_plan(
        self,
        tier: Tier | str,
        required_units: int,
        legal: Callable[[ResidentCandidate], bool],
    ) -> ResidentCandidatePlan | None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        return self.resident_candidates.reuse_plan(
            tier_name, "reuse_prefix", required_units, legal
        )

    @staticmethod
    def _resident_regret2_plan(
        plan: ResidentCandidatePlan,
    ) -> _PhysicalRegret2Plan:
        return _PhysicalRegret2Plan(
            plan.expert,
            tuple(
                _Regret2CandidateGroup(
                    cast(bytes, candidate.logical_content_id),
                    cast(tuple[OffloadKey, ...], candidate.physical_keys),
                    candidate.release_units,
                    candidate.lru_event,
                )
                for candidate in plan.candidates
            ),
        )

    def _resident_value(self, key: OffloadKey) -> ResidentValue:
        state = self._state(key)
        return ResidentValue(
            reuse_count=state.reuse_count,
            request_seen_count=(
                state.finished_owners + len(state.active_requests)
            ),
            token_start=state.token_start,
            last_access_step=state.last_access_step,
        )

    def publish_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.publish_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            key,
            self.expected_kv_groups,
            self._resident_value(key),
        )

    def retire_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.retire_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            key,
        )

    def refresh_resident(self, tier: Tier | str, key: OffloadKey) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        self.resident_candidates.refresh_member(
            tier_name,
            self.content_id(key),
            int(get_offload_group_idx(key)),
            self._resident_value(key),
        )

    def touch_resident(
        self, tier: Tier | str, keys: Iterable[OffloadKey]
    ) -> None:
        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        contents: OrderedDict[bytes, None] = OrderedDict()
        for key in keys:
            self.refresh_resident(tier_name, key)
            contents.setdefault(self.content_id(key), None)
        for content_id in contents:
            self.resident_candidates.touch(tier_name, content_id)

    def resident_epoch(self, tier: str, key: OffloadKey) -> int | None:
        del tier
        return self._content_epochs.get(self.content_id(key))

    def _normalized_recovery_cost(
        self, source: str, release_units: int, request_id: str
    ) -> float | None:
        if source in {"gpu", "gpu_primary"}:
            return 0.0
        if source == "recompute":
            return 1.0
        recompute_us = self._recompute_cost_us
        if recompute_us is None:
            recompute_us = self.estimate_recompute_cost_us(
                request_id, self.block_tokens
            )
        if recompute_us is None:
            return None
        if source == "cpu_primary":
            recovery_us = self._cpu_load_cost_us
        else:
            recovery_us = (
                None
                if self._ssd_load_cost_us is None
                else self._ssd_load_cost_us
                + (self._cpu_load_cost_us or 0.0)
            )
        if recovery_us is None:
            return None
        return min(1.0, recovery_us * release_units / recompute_us)

    def _fallback_snapshot(
        self,
        tier: str,
        keys: tuple[OffloadKey, ...],
        request_id: str,
    ) -> tuple[str, float | None]:
        if tier == "gpu":
            source = (
                "cpu_primary"
                if all(self.cpu_is_ready(key) for key in keys)
                else (
                    "ssd_promotion"
                    if all(self.ssd_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        elif tier == "cpu":
            source = (
                "gpu_primary"
                if all(self.gpu_is_ready(key) for key in keys)
                else (
                    "ssd_promotion"
                    if all(self.ssd_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        else:
            source = (
                "gpu_primary"
                if all(self.gpu_is_ready(key) for key in keys)
                else (
                    "cpu_primary"
                    if all(self.cpu_is_ready(key) for key in keys)
                    else "recompute"
                )
            )
        return source, self._normalized_recovery_cost(
            source, len(keys), request_id
        )

    def _regret2_plan(
        self,
        expert: str,
        tier: str,
        request_id: str,
        candidates: Iterable[tuple[bytes, tuple[OffloadKey, ...], int, int | None]],
        fallback_cache: dict[bytes, tuple[str, float | None]],
    ) -> Regret2Plan:
        items = tuple(candidates)
        fallback_list: list[tuple[str, float | None]] = []
        for content, keys, _units, _epoch in items:
            fallback = fallback_cache.get(content)
            if fallback is None:
                fallback = self._fallback_snapshot(tier, keys, request_id)
                fallback_cache[content] = fallback
            fallback_list.append(fallback)
        fallbacks = tuple(fallback_list)
        return Regret2Plan(
            expert,
            tuple(content for content, _keys, _units, _epoch in items),
            tuple(units for _content, _keys, units, _epoch in items),
            tuple(epoch for _content, _keys, _units, epoch in items),
            tuple(source for source, _cost in fallbacks),
            tuple(cost for _source, cost in fallbacks),
        )

    def select_indexed_regret2_eviction(
        self,
        baseline: _PhysicalRegret2Plan,
        reuse_plan: ResidentCandidatePlan | None,
        *,
        tier: Tier | str,
        request_id: str,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[tuple[OffloadKey, ...], int | None, str] | None:
        del legal
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        engine = self.regret2_engine
        if (
            engine is None
            or reuse_plan is None
            or not baseline.candidates
            or reuse_plan.release_units != baseline.release_units
        ):
            return None

        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        required_units = baseline.release_units
        indexed_done_ns = time.perf_counter_ns() if profile is not None else 0
        prefix = f"indexed_{tier_name}"
        if profile is not None:
            _accumulate_hot_path(profile, f"{prefix}_calls", 1)
            _accumulate_hot_path(
                profile, f"{prefix}_required_units", required_units
            )
            _accumulate_hot_path(
                profile,
                f"{prefix}_candidate_plan_us",
                (indexed_done_ns - started_ns) / 1_000.0,
            )

        value = self._resident_regret2_plan(reuse_plan)
        if frozenset(baseline.logical_content_ids) == frozenset(
            value.logical_content_ids
        ):
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    f"{prefix}_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return baseline.physical_keys, None, "regret2_experts_agree"

        fallback_cache: dict[bytes, tuple[str, float | None]] = {}
        plans = (
            self._regret2_plan(
                REGRET2_EXPERTS[0],
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in baseline.candidates
                ),
                fallback_cache,
            ),
            self._regret2_plan(
                REGRET2_EXPERTS[1],
                tier_name,
                request_id,
                (
                    (
                        candidate.content_id,
                        candidate.keys,
                        candidate.release_units,
                        self._content_epochs.get(candidate.content_id),
                    )
                    for candidate in value.candidates
                ),
                fallback_cache,
            ),
        )
        selection_started_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        decision = engine.select(tier_name, request_id, plans)
        if profile is not None:
            _accumulate_hot_path(
                profile,
                f"{prefix}_selection_us",
                (time.perf_counter_ns() - selection_started_ns) / 1_000.0,
            )
        if decision is None:
            return None
        selected_plan = (
            plans[0] if decision.expert == REGRET2_EXPERTS[0] else plans[1]
        )
        selected_physical = (
            baseline if decision.expert == REGRET2_EXPERTS[0] else value
        )
        if self.metrics is not None:
            self.metrics.record(
                "regret2_plan_selected",
                success=True,
                request_id=request_id,
                tier=tier_name,
                expert=decision.expert,
                release_units=selected_plan.total_release_units,
                disagreement=decision.disagreement,
                candidate_source="resident_index",
            )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                f"{prefix}_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )
        return (
            selected_physical.physical_keys,
            decision.token,
            "regret2_indexed_expert",
        )


    def select_indexed_cold_last_copy(
        self,
        required_units: int,
        *,
        tier: Tier | str,
        legal: Callable[[ResidentCandidate], bool],
    ) -> tuple[OffloadKey, ...] | None:
        """Select exact, globally cold one-shot groups for irreversible loss."""

        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )

        def cold_one_shot(candidate: ResidentCandidate) -> bool:
            return bool(
                legal(candidate)
                and candidate.value.reuse_count == 0
                and candidate.value.request_seen_count
                <= candidate.release_units
            )

        plan = self.resident_candidates.reuse_plan(
            tier_name,
            "reuse_prefix",
            required_units,
            cold_one_shot,
        )
        if plan is None:
            return None
        return cast(tuple[OffloadKey, ...], plan.physical_keys)

    @staticmethod
    def _take_regret2_groups(
        groups: Iterable[_Regret2CandidateGroup], required_units: int
    ) -> tuple[_Regret2CandidateGroup, ...] | None:
        selected: list[_Regret2CandidateGroup] = []
        released = 0
        for group in groups:
            if released + group.release_units > required_units:
                continue
            selected.append(group)
            released += group.release_units
            if released == required_units:
                return tuple(selected)
        return None

    def _regret2_value_priority(
        self, group: _Regret2CandidateGroup
    ) -> tuple[int, int, int, int, int]:
        states = [self._state(key) for key in group.keys]
        return (
            sum(state.reuse_count for state in states),
            sum(state.finished_owners for state in states),
            -max(state.token_start for state in states),
            max(state.last_access_step for state in states),
            group.lru_order,
        )

    def select_regret2_eviction(
        self,
        baseline: _PhysicalRegret2Plan,
        keys: Iterable[OffloadKey],
        *,
        tier: Tier | str,
        request_id: str,
    ) -> tuple[tuple[OffloadKey, ...], int | None, str] | None:
        engine = self.regret2_engine
        if engine is None:
            return None

        tier_name = (
            tier.name.lower()
            if isinstance(tier, Tier)
            else str(tier).lower()
        )
        candidate_keys = tuple(keys)
        if len(candidate_keys) != len(set(candidate_keys)):
            return None
        required_units = baseline.release_units
        groups = self._complete_regret2_groups(candidate_keys)
        if sum(group.release_units for group in groups) != len(candidate_keys):
            return None
        lru_groups = baseline.candidates
        if (
            sum(group.release_units for group in lru_groups) != required_units
            or any(key not in candidate_keys for key in baseline.physical_keys)
        ):
            return None

        value_groups: tuple[_Regret2CandidateGroup, ...] | None = None

        def value_priority(group: _Regret2CandidateGroup) -> tuple[Any, ...]:
            return self._regret2_value_priority(group)

        if value_groups is None and tier_name == "gpu":
            def has_other_copy(key: OffloadKey) -> bool:
                return self.cpu_is_ready(key) or self.ssd_is_ready(key)

            copied_groups = tuple(
                group
                for group in groups
                if all(has_other_copy(key) for key in group.keys)
            )
            unique_groups = tuple(
                group for group in groups if group not in copied_groups
            )
            copied_ids = {group.content_id for group in copied_groups}
            copied_units = sum(
                group.release_units
                for group in lru_groups
                if group.content_id in copied_ids
            )
            unique_units = required_units - copied_units
            value_parts: list[_Regret2CandidateGroup] = []
            if copied_units:
                copied_value = self._take_regret2_groups(
                    sorted(copied_groups, key=value_priority),
                    copied_units,
                )
                if copied_value is None:
                    return None
                value_parts.extend(copied_value)
            if unique_units:
                unique_value = self._take_regret2_groups(
                    sorted(unique_groups, key=value_priority),
                    unique_units,
                )
                if unique_value is None:
                    return None
                value_parts.extend(unique_value)
            value_groups = tuple(value_parts)

        if value_groups is None:
            value_groups = self._take_regret2_groups(
                sorted(groups, key=value_priority),
                required_units,
            )
        if value_groups is None:
            return None

        fallback_cache: dict[bytes, tuple[str, float | None]] = {}
        plans = (
            self._regret2_plan(
                REGRET2_EXPERTS[0],
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in lru_groups
                ),
                fallback_cache,
            ),
            self._regret2_plan(
                REGRET2_EXPERTS[1],
                tier_name,
                request_id,
                (
                    (
                        group.content_id,
                        group.keys,
                        group.release_units,
                        self._content_epochs.get(group.content_id),
                    )
                    for group in value_groups
                ),
                fallback_cache,
            ),
        )
        if frozenset(plans[0].logical_content_ids) == frozenset(
            plans[1].logical_content_ids
        ):
            return (
                tuple(key for group in lru_groups for key in group.keys),
                None,
                "regret2_experts_agree",
            )

        decision = engine.select(tier_name, request_id, plans)
        if decision is None:
            return None
        selected_groups = {
            group.content_id: group for group in groups
        }
        selected = tuple(
            key
            for content_id in decision.plan.logical_content_ids
            for key in selected_groups[cast(bytes, content_id)].keys
        )
        if self.metrics is not None:
            self.metrics.record(
                "regret2_plan_selected",
                success=True,
                request_id=request_id,
                tier=tier_name,
                expert=decision.expert,
                release_units=decision.plan.total_release_units,
                disagreement=decision.disagreement,
            )
        return selected, decision.token, "regret2_expert"


    def close_regret2_eviction(
        self,
        token: int | None,
        selected: Iterable[OffloadKey],
        applied: Iterable[OffloadKey],
    ) -> bool:
        if token is None or self.regret2_engine is None:
            return False
        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        if selected_keys != applied_keys:
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="selected_applied_mismatch",
                )
            return False
        groups = self._complete_regret2_groups(selected_keys)
        if sum(group.release_units for group in groups) != len(selected_keys):
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="selected_incomplete_group",
                )
            return False
        closed = self.regret2_engine.close_applied(
            token,
            tuple(group.content_id for group in groups),
            tuple(group.release_units for group in groups),
        )
        if closed and self.metrics is not None:
            self.metrics.record(
                "regret2_plan_applied",
                success=True,
                logical_groups=len(groups),
                release_units=len(selected_keys),
            )
        elif not closed:
            self.regret2_engine.discard(token)
            if self.metrics is not None:
                self.metrics.record(
                    "regret2_selection_discarded",
                    success=True,
                    reason="close_rejected",
                )
        return closed

    def discard_regret2_selection(self, token: int | None) -> bool:
        return bool(
            self.regret2_engine is not None
            and self.regret2_engine.discard(token)
        )

    def observe_external_load_feedback(
        self,
        keys: Iterable[OffloadKey],
        request_id: str,
        source_by_key: dict[OffloadKey, dict[str, Any]],
        logical_position_by_key: dict[OffloadKey, int] | None = None,
    ) -> int:
        engine = self.regret2_engine
        if engine is None:
            return 0

        staged = 0
        for group in self._complete_regret2_groups(keys):
            logical_positions = (
                {
                    logical_position_by_key[key]
                    for key in group.keys
                    if key in logical_position_by_key
                }
                if logical_position_by_key is not None
                else set()
            )
            logical_position = (
                next(iter(logical_positions))
                if len(logical_positions) == 1
                and all(
                    logical_position_by_key is not None
                    and key in logical_position_by_key
                    for key in group.keys
                )
                else None
            )
            if logical_position is not None:
                self._request_positions.setdefault(request_id, {})[
                    group.content_id
                ] = logical_position
                self._request_authoritative_positions.setdefault(
                    request_id, {}
                )[group.content_id] = logical_position
                for key in group.keys:
                    state = self._state(key)
                    state.token_start = logical_position * self.block_tokens
                    state.logical_position_known = True
                    state.request_positions[request_id] = logical_position

            sources = {source_by_key[key].get("source") for key in group.keys}
            if len(sources) != 1:
                continue
            source = next(iter(sources))
            if source not in {"cpu_primary", "ssd_promotion"}:
                continue
            raw_costs = tuple(
                source_by_key[key].get("recovery_cost_us")
                for key in group.keys
            )
            recompute_us = self._recompute_cost_us
            if recompute_us is None:
                recompute_us = self.estimate_recompute_cost_us(
                    request_id, self.block_tokens
                )
            cost = (
                None
                if recompute_us is None
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    for value in raw_costs
                )
                else min(
                    1.0,
                    sum(cast(float, value) for value in raw_costs)
                    / recompute_us,
                )
            )
            epochs = {
                source_by_key[key].get("residency_epoch")
                for key in group.keys
            }
            raw_epoch = next(iter(epochs)) if len(epochs) == 1 else None
            staged += engine.observe_access(
                request_id,
                group.content_id,
                source=str(source),
                cost=cost,
                epoch=cast(int | None, raw_epoch),
                access_tier="cpu" if source == "cpu_primary" else "ssd",
                logical_position=logical_position,
            )
        return staged


    def latest_request_id(self, keys: Iterable[OffloadKey]) -> str:
        for key in keys:
            state = self._states.get(key)
            if state is not None and state.latest_request_id:
                return state.latest_request_id
        return ""

    def admit(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> Sequence[bool]:
        del request_id
        return (True,) * len(candidates)

    def close_admission(
        self,
        request_id: str,
        admitted_keys: Sequence[OffloadKey],
        bypassed_keys: Sequence[OffloadKey],
    ) -> None:
        del request_id, admitted_keys, bypassed_keys

    def prepare_native_victims(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, int, OffloadKey | None]],
        native_handles: Sequence[int],
    ) -> tuple[int | None, Sequence[int] | None]:
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        candidate_rows = tuple(candidates)
        native = tuple(native_handles)
        candidate_handles = tuple(row[0] for row in candidate_rows)
        candidate_block_ids = tuple(row[1] for row in candidate_rows)
        candidate_cached_keys = tuple(
            key for _handle, _block_id, key in candidate_rows if key is not None
        )
        mapping_valid = bool(
            0 < len(candidate_rows) <= 64
            and candidate_handles == tuple(range(len(candidate_rows)))
            and len(set(candidate_block_ids)) == len(candidate_block_ids)
            and native == tuple(range(len(native)))
            and len(native) <= len(candidate_rows)
            and len(set(candidate_cached_keys))
            == len(candidate_cached_keys)
        )
        cached_native = (
            tuple(
                cast(OffloadKey, candidate_rows[handle][2])
                for handle in native
                if candidate_rows[handle][2] is not None
            )
            if mapping_valid
            else ()
        )
        candidate_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(profile, "prepare_native_victims_calls", 1)
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_candidate_keys",
                len(candidate_cached_keys),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_native_keys",
                len(cached_native),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_candidate_us",
                (candidate_done_ns - started_ns) / 1_000.0,
            )
        if not mapping_valid:
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (candidate_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        if not cached_native:
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (candidate_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        if not self.victim_selection_enabled:
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            return None, None
        copied = tuple(
            key
            for key in candidate_cached_keys
            if self.cpu_is_ready(key) or self.ssd_is_ready(key)
        )
        unique = tuple(key for key in candidate_cached_keys if key not in copied)
        baseline_keys = (*copied, *unique)[: len(cached_native)]
        baseline = self.make_regret2_baseline_plan("lru", baseline_keys)
        if baseline is None:
            result = None
        elif self.regret2_engine is None:
            result = (baseline.physical_keys, None, "last_copy")
        else:
            result = self.select_regret2_eviction(
                baseline,
                candidate_cached_keys,
                tier=Tier.GPU,
                request_id=request_id,
            )
        selection_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_selection_us",
                (selection_done_ns - candidate_done_ns) / 1_000.0,
            )
        if result is None:
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (selection_done_ns - started_ns) / 1_000.0,
                )
            return None, None
        selected_keys, token, _reason = result
        selected_groups = self._complete_regret2_groups(selected_keys)
        selected_complete = bool(
            len(selected_keys) == len(cached_native)
            and len(set(selected_keys)) == len(selected_keys)
            and sum(group.release_units for group in selected_groups)
            == len(selected_keys)
        )
        handles_by_key: dict[OffloadKey, list[int]] = {}
        for handle, _block_id, key in candidate_rows:
            if key is not None:
                handles_by_key.setdefault(key, []).append(handle)
        mapping_valid = bool(
            selected_complete
            and all(
                len(handles_by_key.get(key, ())) == 1
                for key in selected_keys
            )
        )
        selected_cached_handles = (
            tuple(handles_by_key[key][0] for key in selected_keys)
            if mapping_valid
            else ()
        )
        selected_iter = iter(selected_cached_handles)
        selected_handles = (
            tuple(
                handle if candidate_rows[handle][2] is None else next(selected_iter)
                for handle in native
            )
            if mapping_valid
            else ()
        )
        mapping_valid = bool(
            mapping_valid
            and len(selected_handles) == len(native)
            and len(set(selected_handles)) == len(selected_handles)
        )
        if (
            mapping_valid
            and selected_keys == cached_native
            and token is not None
        ):
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return token, None
        if not mapping_valid or selected_keys == cached_native:
            self.discard_regret2_selection(token)
            if self._prefix_closure is not None:
                self._prefix_closure.record_gpu_decision(
                    request_id, candidate_rows, cached_native
                )
            if profile is not None:
                _accumulate_hot_path(
                    profile,
                    "prepare_native_victims_total_us",
                    (time.perf_counter_ns() - started_ns) / 1_000.0,
                )
            return None, None
        if self._prefix_closure is not None:
            self._prefix_closure.record_gpu_decision(
                request_id, candidate_rows, selected_keys
            )
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_selected_keys",
                len(selected_keys),
            )
            _accumulate_hot_path(
                profile,
                "prepare_native_victims_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )
        return token, selected_handles

    def close_native_victims(
        self,
        request_id: str,
        token: int | None,
        selected: Sequence[tuple[int, int, OffloadKey]],
        applied: Sequence[tuple[int, int, OffloadKey]],
    ) -> None:
        selected_keys = tuple(key for _handle, _block_id, key in selected)
        applied_keys = tuple(key for _handle, _block_id, key in applied)
        if self._prefix_closure is not None:
            self._prefix_closure.close_gpu_decision(
                request_id,
                selected_keys,
                applied_keys,
            )
        self.close_regret2_eviction(
            token,
            selected_keys,
            applied_keys,
        )


    def _stage_gpu_access(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
        *,
        recomputed: bool,
    ) -> None:
        positions = {
            self.content_id(key): int(position) for position, key in candidates
        }
        self.begin_request(request_id)
        self._request_authoritative_positions.setdefault(
            request_id, {}
        ).update(positions)
        self._observe_order(
            (key for _position, key in candidates),
            request_id,
            self.block_tokens,
            positions,
        )
        staged = self._gpu_access_staged.setdefault(
            request_id, OrderedDict()
        )
        for position, key in candidates:
            prior = staged.get(key)
            staged[key] = (
                int(position),
                recomputed or (prior is not None and prior[1]),
            )

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        self._stage_gpu_access(request_id, candidates, recomputed=False)
        if profile is not None:
            _accumulate_hot_path(profile, "stage_hits_calls", 1)
            _accumulate_hot_path(profile, "stage_hits_keys", len(candidates))
            _accumulate_hot_path(
                profile,
                "stage_hits_total_us",
                (time.perf_counter_ns() - started_ns) / 1_000.0,
            )

    def stage_new_blocks(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        started_ns = time.perf_counter_ns() if profile is not None else 0
        engine = self.regret2_engine
        epoch_sequence_before = (
            self._content_epoch_sequence if profile is not None else 0
        )
        if engine is not None and engine.cost_feedback_enabled:
            feedback_epochs = self._recompute_feedback_epochs.setdefault(
                request_id, {}
            )
            self._recompute_started_ns.setdefault(
                request_id, time.perf_counter_ns()
            )
            for group in self._complete_regret2_groups(
                key for _position, key in candidates
            ):
                if feedback_epochs is not None:
                    feedback_epochs.setdefault(
                        group.content_id,
                        self._content_epochs.get(group.content_id),
                    )
                self._content_epoch_sequence += 1
                self._content_epochs[group.content_id] = (
                    self._content_epoch_sequence
                )
        epoch_group_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        self._stage_gpu_access(request_id, candidates, recomputed=True)
        if profile is not None:
            finished_ns = time.perf_counter_ns()
            _accumulate_hot_path(profile, "stage_new_blocks_calls", 1)
            _accumulate_hot_path(
                profile, "stage_new_blocks_keys", len(candidates)
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_epoch_groups",
                self._content_epoch_sequence - epoch_sequence_before,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_epoch_group_us",
                (epoch_group_done_ns - started_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_staging_order_us",
                (finished_ns - epoch_group_done_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "stage_new_blocks_total_us",
                (finished_ns - started_ns) / 1_000.0,
            )

    def complete_access(self, request_id: str, completed_blocks: int) -> None:
        if not self.access_tracking_enabled:
            return
        profiles = self._regret2_hot_path_profiles
        profile = (
            profiles.setdefault(request_id, {})
            if profiles is not None
            else None
        )
        profile_started_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(profile, "complete_access_calls", 1)
            _accumulate_hot_path(
                profile,
                "complete_access_requested_blocks",
                int(completed_blocks),
            )
        staged = self._gpu_access_staged.get(request_id)
        if staged is None or completed_blocks <= 0:
            if profile is not None:
                finished_ns = time.perf_counter_ns()
                _accumulate_hot_path(
                    profile,
                    "complete_access_selection_extract_us",
                    (finished_ns - profile_started_ns) / 1_000.0,
                )
                _accumulate_hot_path(
                    profile,
                    "complete_access_total_us",
                    (finished_ns - profile_started_ns) / 1_000.0,
                )
            return

        recompute_feedback_epochs = self._recompute_feedback_epochs.get(
            request_id, {}
        )
        positions = sorted({position for position, _new in staged.values()})[
            : int(completed_blocks)
        ]
        completed_positions = set(positions)
        completed = tuple(
            key
            for key, (position, _new) in staged.items()
            if position in completed_positions
        )
        completed_groups = self._complete_regret2_groups(completed)
        selection_done_ns = (
            time.perf_counter_ns() if profile is not None else 0
        )
        if profile is not None:
            _accumulate_hot_path(
                profile, "complete_access_keys", len(completed)
            )
            _accumulate_hot_path(
                profile,
                "complete_access_selection_extract_us",
                (selection_done_ns - profile_started_ns) / 1_000.0,
            )
        self.touch(completed, request_id)
        touch_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "complete_access_touch_us",
                (touch_done_ns - selection_done_ns) / 1_000.0,
            )

        recomputed = tuple(key for key in completed if staged[key][1])
        recomputed_groups = self._complete_regret2_groups(recomputed)
        started_ns = self._recompute_started_ns.get(request_id)
        if recomputed_groups and started_ns is not None:
            per_group_us = (
                (time.perf_counter_ns() - started_ns)
                / 1_000.0
                / len(recomputed_groups)
            )
            self._recompute_cost_us = (
                per_group_us
                if self._recompute_cost_us is None
                else 0.8 * self._recompute_cost_us + 0.2 * per_group_us
            )

        feedback_groups = len(completed_groups)
        recomputed_contents = {
            group.content_id for group in recomputed_groups
        }
        for group in completed_groups:
            if not self.regret2_engine.tracks(group.content_id):
                continue
            recomputed_access = group.content_id in recomputed_contents
            logical_positions = {staged[key][0] for key in group.keys}
            self.regret2_engine.observe_access(
                request_id,
                group.content_id,
                source="recompute" if recomputed_access else "gpu_primary",
                cost=1.0 if recomputed_access else 0.0,
                epoch=(
                    recompute_feedback_epochs.get(group.content_id)
                    if recomputed_access
                    else self._content_epochs.get(group.content_id)
                ),
                access_tier="gpu",
                logical_position=(
                    next(iter(logical_positions))
                    if len(logical_positions) == 1
                    else None
                ),
            )

        for key in completed:
            staged.pop(key, None)
        if not staged:
            self._gpu_access_staged.pop(request_id, None)
            self._recompute_feedback_epochs.pop(request_id, None)
            self._recompute_started_ns.pop(request_id, None)
        if profile is not None:
            finished_ns = time.perf_counter_ns()
            _accumulate_hot_path(
                profile, "complete_access_groups", feedback_groups
            )
            _accumulate_hot_path(
                profile,
                "complete_access_feedback_us",
                (finished_ns - touch_done_ns) / 1_000.0,
            )
            _accumulate_hot_path(
                profile,
                "complete_access_total_us",
                (finished_ns - profile_started_ns) / 1_000.0,
            )


    def observe_prefix_closure_access(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, OffloadKey]],
    ) -> None:
        """Observe GPU positions in the adapter without live feedback."""

        if self._prefix_closure is not None:
            self._prefix_closure.observe_gpu_access(request_id, candidates)

    def complete_prefix_closure_access(
        self,
        request_id: str,
        completed_blocks: int,
    ) -> None:
        """Publish adapter GPU readiness without touching live feedback."""

        if self._prefix_closure is not None:
            self._prefix_closure.complete_gpu_access(
                request_id,
                completed_blocks,
            )

    def begin_request(self, req_id: str) -> bool:
        created = req_id not in self._active_request_ids
        self._active_request_ids.add(req_id)
        if created and self.eviction_engine is not None:
            self._chain_generation_seq += 1
            generation = self._chain_generation_seq
            self._chain_generations[req_id] = generation
            self.eviction_engine.begin_chain(generation)
        return created

    def record_initial_gpu_prefix(self, req_id: str, blocks: int) -> None:
        self._initial_gpu_prefix_blocks.setdefault(req_id, blocks)

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int | None = None,
    ) -> None:
        self.begin_request(req_id)
        self._observe_order(keys, req_id, int(block_tokens or self.block_tokens))

    def observe_lookup(
        self,
        key: OffloadKey,
        req_id: str,
    ) -> None:
        self.begin_request(req_id)
        self._observe_order((key,), req_id, self.block_tokens)

    def observe_prefix_lookup(
        self,
        key: OffloadKey,
        req_id: str,
        *,
        logical_position: int,
    ) -> None:
        """Observe an authoritative external position in the shadow adapter."""

        if self._prefix_closure is not None:
            self._prefix_closure.observe_positions(
                req_id,
                ((logical_position, key),),
                source="external_lookup",
            )

    def _observe_order(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int,
        explicit_positions: dict[bytes, int] | None = None,
    ) -> None:
        order = self._request_order.setdefault(req_id, [])
        positions = self._request_positions.setdefault(req_id, {})
        request_keys = self._request_keys.setdefault(req_id, set())
        for key in keys:
            content = self.content_id(key)
            position = positions.get(content)
            if position is None:
                position = (
                    explicit_positions[content]
                    if explicit_positions is not None
                    else len(order)
                )
                order.append(content)
                positions[content] = position
                generation = self._chain_generations.get(req_id)
                if generation is not None and self.eviction_engine is not None:
                    self.eviction_engine.stage_access(
                        generation,
                        content,
                        position,
                        self.expected_kv_groups,
                    )
            state = self._state(key)
            state.token_start = position * block_tokens
            state.token_count = block_tokens
            state.logical_position_known = True
            state.request_positions.setdefault(req_id, position)
            state.active_requests.add(req_id)
            state.latest_request_id = req_id
            request_keys.add(key)

    def touch(self, keys: Iterable[OffloadKey], req_id: str | None = None) -> None:
        key_list = list(keys)
        self._step += 1
        if req_id is not None:
            self.begin_request(req_id)
            self._observe_order(key_list, req_id, self.block_tokens)
        for key in key_list:
            state = self._state(key)
            if req_id is None:
                state.reuse_count += int(state.access_count > 0)
                state.access_count += 1
                state.last_access_step = self._step
                continue
            ready = self._ready_keys.setdefault(req_id, set())
            if key in ready:
                continue
            ready.add(key)
            content = self.content_id(key)
            reused = state.access_count > 0
            state.access_count += 1
            state.last_access_step = self._step
            self._request_reused.setdefault(req_id, {})[content] = (
                self._request_reused.setdefault(req_id, {}).get(content, False)
                or reused
            )
            groups = self._ready_groups.setdefault(req_id, {}).setdefault(
                content, set()
            )
            groups.add(int(get_offload_group_idx(key)))
            if groups != set(range(self.expected_kv_groups)):
                continue
            ghost_recalled = False
            generation = self._chain_generations.get(req_id)
            if generation is not None and self.eviction_engine is not None:
                ghost_recalled = self.eviction_engine.complete_access(
                    generation,
                    content,
                    reused=self._request_reused[req_id][content],
                )
            for group_key in self._keys_by_content.get(content, ()):
                group_state = self._states.get(group_key)
                if group_state is not None:
                    group_state.reuse_count += int(
                        self._request_reused[req_id][content] or ghost_recalled
                    )

    def finish_request(self, req_id: str, *, commit_allowed: bool = True) -> None:
        profiles = self._regret2_hot_path_profiles
        profile = profiles.get(req_id) if profiles is not None else None
        finish_started_ns = time.perf_counter_ns() if profile is not None else 0
        if self._prefix_closure is not None:
            self._prefix_closure.finish_request(
                req_id,
                commit_allowed=commit_allowed,
            )
        was_active = req_id in self._active_request_ids
        initial_gpu_prefix_blocks = self._initial_gpu_prefix_blocks.pop(
            req_id, 0
        )
        authoritative_positions = self._request_authoritative_positions.get(
            req_id, {}
        )
        content_by_position = {
            position: content
            for content, position in authoritative_positions.items()
        }
        prefix_scope_blocks = initial_gpu_prefix_blocks
        while prefix_scope_blocks in content_by_position:
            prefix_scope_blocks += 1
        if prefix_scope_blocks == 0:
            prefix_scope_blocks = None
        self._active_request_ids.discard(req_id)
        self._request_order.pop(req_id, None)
        for key in self._request_keys.pop(req_id, set()):
            state = self._states.get(key)
            if state is None:
                continue
            state.request_positions.pop(req_id, None)
            state.active_requests.discard(req_id)
            if commit_allowed:
                state.finished_owners += 1
            if state.cpu_resident:
                self.refresh_resident(Tier.CPU, key)
            if state.ssd_resident:
                self.refresh_resident(Tier.SSD, key)
        refresh_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "finish_resident_refresh_us",
                (refresh_done_ns - finish_started_ns) / 1_000.0,
            )
        self._request_positions.pop(req_id, None)
        self._request_authoritative_positions.pop(req_id, None)
        self._ready_keys.pop(req_id, None)
        self._ready_groups.pop(req_id, None)
        self._request_reused.pop(req_id, None)
        generation = self._chain_generations.pop(req_id, None)
        if generation is not None and self.eviction_engine is not None:
            self.eviction_engine.finish_chain(
                generation,
                commit_allowed=commit_allowed,
            )
        if was_active and self.regret2_engine is not None:
            before_loss = self.regret2_engine.loss_components
            before_counts = (
                self.regret2_engine.applied_loss_semantic_counts
            )
            commit = self.regret2_engine.finish_request(
                req_id,
                commit_allowed=commit_allowed,
                prefix_scope_blocks=prefix_scope_blocks,
            )
            if self.metrics is not None:
                after_loss = self.regret2_engine.loss_components
                after_counts = (
                    self.regret2_engine.applied_loss_semantic_counts
                )
                semantic_deltas = {
                    semantics: (
                        after_counts.get(semantics, 0)
                        - before_counts.get(semantics, 0)
                    )
                    for semantics in after_counts
                }
                self.metrics.record(
                    "regret2_clean_feedback",
                    success=True,
                    request_id=req_id,
                    commit_allowed=commit.clean,
                    published_decisions=commit.published_decisions,
                    feedback_updates=commit.feedback_updates,
                    loss_semantics=self.regret2_engine.loss_semantics,
                    applied_loss_semantic_counts=semantic_deltas,
                    physical_miss_loss=after_loss[0] - before_loss[0],
                    recovery_cost_loss=after_loss[1] - before_loss[1],
                )


        feedback_done_ns = time.perf_counter_ns() if profile is not None else 0
        if profile is not None:
            _accumulate_hot_path(
                profile,
                "finish_feedback_commit_us",
                (feedback_done_ns - refresh_done_ns) / 1_000.0,
            )
        self._gpu_access_staged.pop(req_id, None)
        self._recompute_feedback_epochs.pop(req_id, None)
        self._recompute_started_ns.pop(req_id, None)
        self._recompute_profiles.pop(req_id, None)
        self._trim_states()
        if profiles is not None:
            profile = profiles.pop(req_id, None)
            if profile is not None and self.metrics is not None:
                _accumulate_hot_path(
                    profile,
                    "finish_cleanup_us",
                    (time.perf_counter_ns() - feedback_done_ns) / 1_000.0,
                )
                _accumulate_hot_path(
                    profile,
                    "finish_total_us",
                    (time.perf_counter_ns() - finish_started_ns) / 1_000.0,
                )
                self.metrics.record(
                    "regret2_hot_path_profile",
                    success=True,
                    request_id=req_id,
                    commit_allowed=commit_allowed,
                    **profile,
                )
        if was_active and self.metrics is not None:
            self.metrics.record(
                "native_request_terminal",
                success=True,
                request_id=req_id,
                commit_allowed=commit_allowed,
                initial_gpu_prefix_blocks=initial_gpu_prefix_blocks,
            )

    def rollback_request_start(
        self,
        req_id: str,
        *,
        created: bool,
        profile_existed: bool = True,
    ) -> None:
        if created:
            if self._prefix_closure is not None:
                self._prefix_closure.abort_request_start(req_id)
            self._active_request_ids.discard(req_id)
            generation = self._chain_generations.pop(req_id, None)
            if generation is not None and self.eviction_engine is not None:
                self.eviction_engine.abort_chain(generation)
            self._request_order.pop(req_id, None)
            self._request_positions.pop(req_id, None)
            self._request_authoritative_positions.pop(req_id, None)
            for key in self._request_keys.pop(req_id, set()):
                state = self._states.get(key)
                if state is not None:
                    state.request_positions.pop(req_id, None)
                    state.active_requests.discard(req_id)
            self._ready_keys.pop(req_id, None)
            self._ready_groups.pop(req_id, None)
            self._request_reused.pop(req_id, None)
            self._gpu_access_staged.pop(req_id, None)
            self._recompute_feedback_epochs.pop(req_id, None)
            self._recompute_started_ns.pop(req_id, None)
            if self._regret2_hot_path_profiles is not None:
                self._regret2_hot_path_profiles.pop(req_id, None)
            if self.regret2_engine is not None:
                self.regret2_engine.finish_request(
                    req_id,
                    commit_allowed=False,
                )
        if not profile_existed:
            self._recompute_profiles.pop(req_id, None)

    def has_recompute_profile(self, req_id: str) -> bool:
        return req_id in self._recompute_profiles

    def observe_recompute_profile(
        self, req_id: str, params: dict[str, Any] | None
    ) -> None:
        if not params or req_id in self._recompute_profiles:
            return
        cost = params.get("saver_recompute_cost_us")
        tokens = params.get("saver_recompute_tokens")
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(float(cost))
            and float(cost) > 0
            and isinstance(tokens, int)
            and not isinstance(tokens, bool)
            and tokens > 0
        ):
            self._recompute_profiles[req_id] = _RecomputeProfile(
                float(cost), tokens
            )

    def estimate_recompute_cost_us(
        self, req_id: str, saved_tokens: int
    ) -> float | None:
        profile = self._recompute_profiles.get(req_id)
        if profile is None or saved_tokens <= 0:
            return None
        return (
            profile.total_cost_us
            * min(saved_tokens, profile.token_count)
            / profile.token_count
        )

    def estimate_load_cost_us(self, block_count: int) -> float | None:
        if self._ssd_load_cost_us is None or block_count <= 0:
            return None
        return self._ssd_load_cost_us * block_count

    def record_external_gpu_load_cost(
        self, source: str, transfer_us: float
    ) -> float:
        transfer_us = float(transfer_us)
        self._cpu_load_cost_us = (
            transfer_us
            if self._cpu_load_cost_us is None
            else 0.8 * self._cpu_load_cost_us + 0.2 * transfer_us
        )
        if source == "ssd_promotion" and self._ssd_load_cost_us is not None:
            return transfer_us + self._ssd_load_cost_us
        return transfer_us

    def snapshot(
        self, key: OffloadKey, *, ref_count: int = 0, **_unused: Any
    ) -> PolicySnapshot:
        state = self._state(key)
        return PolicySnapshot(
            token_start=state.token_start,
            token_count=state.token_count,
            access_count=state.access_count,
            reuse_count=state.reuse_count,
            request_seen_count=(
                state.finished_owners + len(state.active_requests)
            ),
            ref_count=max(0, int(ref_count)),
            gpu_resident=False,
            cpu_resident=state.cpu_resident,
            ssd_resident=state.ssd_resident,
        )

    def _store_frontier(self, owners: int) -> int:
        return self.store_probation_tokens * (
            self.store_frontier_growth_factor ** max(0, owners - 1)
        )

    def _admit_by_frontier(
        self,
        state: _SignalState,
        *,
        initial_gpu_prefix_blocks: int = 0,
    ) -> bool:
        owners = state.finished_owners + len(state.active_requests)
        prefix_tokens = max(0, int(initial_gpu_prefix_blocks)) * self.block_tokens
        token_start = max(0, state.token_start - prefix_tokens)
        return bool(
            self.store_admission_mode == "all"
            or token_start < self._store_frontier(max(1, owners))
        )

    def decide_store_prefix(
        self,
        keys: Iterable[OffloadKey],
        *,
        req_id: str | None = None,
        backing_only: bool = False,
    ) -> dict[OffloadKey, SAVERDecision]:
        decisions: dict[OffloadKey, SAVERDecision] = {}
        initial_gpu_prefix_blocks = (
            self._initial_gpu_prefix_blocks.get(req_id, 0)
            if req_id is not None
            else 0
        )
        for key in keys:
            state = self._state(key)
            admit = not backing_only and self._admit_by_frontier(
                state,
                initial_gpu_prefix_blocks=initial_gpu_prefix_blocks,
            )
            backing = (
                Tier.SSD
                if admit
                and self.ssd_enabled
                and self.backing_mode == "eager"
                else None
            )
            decisions[key] = SAVERDecision(
                action="store",
                admit=admit,
                target_tier=Tier.CPU if admit else None,
                score=float(state.reuse_count),
                reason=("admit" if admit else "outside_store_frontier"),
                backing_tier=backing,
            )
        return decisions

    def decide_load(
        self,
        key: OffloadKey,
        *,
        saved_tokens: int,
        req_id: str | None = None,
        physical_blocks: int = 1,
        **_unused: Any,
    ) -> SAVERDecision:
        load_cost = self.estimate_load_cost_us(physical_blocks)
        recompute_cost = (
            self.estimate_recompute_cost_us(req_id, saved_tokens)
            if req_id is not None
            else None
        )
        admit = saved_tokens > 0 and not (
            load_cost is not None
            and recompute_cost is not None
            and load_cost >= recompute_cost
        )
        return SAVERDecision(
            "load",
            admit,
            Tier.GPU if admit else None,
            (recompute_cost - load_cost)
            if recompute_cost is not None and load_cost is not None
            else float(saved_tokens),
            "external_kv_beneficial" if admit else "recompute_cheaper",
        )

    def upgrade_backing_for_reuse(
        self, keys: Iterable[OffloadKey], req_id: str
    ) -> None:
        del req_id
        if not self.ssd_enabled or self.backing_mode != "deferred":
            return
        self.request_urgent_backing(
            key
            for key in keys
            if self.should_persist(key) and not self.ssd_is_ready(key)
        )

    def complete_content_keys(
        self, key: OffloadKey
    ) -> tuple[OffloadKey, ...] | None:
        keys = self._keys_by_content.get(self.content_id(key), set())
        ordered = tuple(sorted(keys, key=get_offload_group_idx))
        if (
            len(ordered) != self.expected_kv_groups
            or {int(get_offload_group_idx(item)) for item in ordered}
            != set(range(self.expected_kv_groups))
        ):
            return None
        return ordered

    def should_persist(self, key: OffloadKey) -> bool:
        if not self.ssd_enabled:
            return False
        state = self._state(key)
        return bool(
            key in self._urgent_backing
            or state.ssd_resident
            or state.reuse_count > 0
            or state.finished_owners + len(state.active_requests) >= 2
        )

    def should_schedule_backing(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return bool(
            self.should_persist(key)
            and state.cpu_resident
            and not state.ssd_resident
            and key not in self._inflight_backing
            and state.ssd_backing_attempts < self.backing_retry_limit
        )

    def backing_is_satisfied(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return state.ssd_resident or key in self._inflight_backing

    def can_evict_without_backing(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return bool(
            not self.should_persist(key)
            or state.ssd_resident
            or state.ssd_backing_attempts >= self.backing_retry_limit
        )

    def eviction_safety_class(self, key: OffloadKey) -> str:
        state = self._state(key)
        if state.ssd_resident:
            return "ssd_backed"
        if not self.should_persist(key):
            return "droppable"
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            return "retry_exhausted"
        return "unsafe"

    def request_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        requested: OrderedDict[OffloadKey, None] = OrderedDict()
        for key in keys:
            complete = self.complete_content_keys(key)
            for group_key in complete or (key,):
                requested[group_key] = None
        for key in requested:
            state = self._states.get(key)
            if (
                state is not None
                and state.cpu_resident
                and not state.ssd_resident
                and state.ssd_backing_attempts < self.backing_retry_limit
            ):
                self._urgent_backing[key] = None

    def urgent_backing_keys(self) -> tuple[OffloadKey, ...]:
        for key in tuple(self._urgent_backing):
            state = self._states.get(key)
            if (
                state is None
                or not state.cpu_resident
                or state.ssd_resident
                or (
                    key not in self._inflight_backing
                    and state.ssd_backing_attempts >= self.backing_retry_limit
                )
            ):
                self._urgent_backing.pop(key, None)
        return tuple(self._urgent_backing)

    def consume_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            self._urgent_backing.pop(key, None)

    def backing_reserve_counts(self) -> tuple[int, int]:
        resident = sum(
            state.cpu_resident and state.ssd_resident
            for state in self._states.values()
        )
        inflight = sum(
            state.cpu_resident and key in self._inflight_backing
            for key, state in self._states.items()
        )
        return resident, inflight

    def track_cpu_block(self, key: OffloadKey, block: BlockStatus) -> None:
        self._cpu_blocks[key] = block
        self._state(key).cpu_resident = True
        self.publish_resident(Tier.CPU, key)
        self._publish_prefix_physical_event(
            "cpu", key, ready=False, state="pending"
        )

    def mark_cpu_resident(self, key: OffloadKey, resident: bool) -> None:
        self._state(key).cpu_resident = bool(resident)
        if resident:
            self.publish_resident(Tier.CPU, key)
            self._publish_prefix_physical_event(
                "cpu", key, ready=False, state="pending"
            )
        else:
            self.retire_resident(Tier.CPU, key)
            self._cpu_blocks.pop(key, None)
            self._urgent_backing.pop(key, None)
            self._publish_prefix_physical_event(
                "cpu", key, ready=False, state="not_ready"
            )

    def complete_cpu_store(self, keys: Iterable[OffloadKey]) -> None:
        if self.prefix_closure_index is None:
            return
        for key in keys:
            ready = self.cpu_is_ready(key)
            self._publish_prefix_physical_event(
                "cpu",
                key,
                ready=ready,
                state="ready" if ready else "failed",
            )

    def cpu_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        if state is None or not state.cpu_resident:
            return False
        block = self._cpu_blocks.get(key)
        return block is None or block.is_ready

    def gpu_is_ready(self, key: OffloadKey) -> bool:
        probe = self._gpu_residency_probe
        return probe is not None and probe(key)

    def set_gpu_residency_probe(
        self,
        probe: Callable[[OffloadKey], bool] | None,
    ) -> None:
        self._gpu_residency_probe = probe

    def request_owner_counts(
        self,
        keys: Iterable[OffloadKey],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for key in keys:
            state = self._states.get(key)
            if state is None or not state.latest_request_id:
                continue
            request_id = state.latest_request_id
            counts[request_id] = counts.get(request_id, 0) + 1
        return counts

    def key_by_text(self, key_text: str) -> OffloadKey | None:
        return self._keys_by_text.get(key_text)

    def ssd_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        return state is not None and state.ssd_resident

    def mark_ssd_pending(self, key: OffloadKey) -> None:
        state = self._state(key)
        state.ssd_backing_state = "pending"
        self._inflight_backing.add(key)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="pending"
        )

    def mark_ssd_result(self, key: OffloadKey, *, success: bool) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = bool(success)
        state.ssd_backing_state = "resident" if success else "failed"
        if success:
            self.publish_resident(Tier.SSD, key)
            state.ssd_backing_attempts = 0
            self._urgent_backing.pop(key, None)
        else:
            self.retire_resident(Tier.SSD, key)
            state.ssd_backing_attempts += 1
            if state.ssd_backing_attempts >= self.backing_retry_limit:
                self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd",
            key,
            ready=bool(success),
            state="ready" if success else "failed",
        )

    def mark_ssd_cancelled(self, key: OffloadKey) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_backing_state = "failed"
        self.retire_resident(Tier.SSD, key)
        state.ssd_backing_attempts += 1
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="cancelled"
        )

    def mark_ssd_skipped(self, key: OffloadKey, *, reason: str) -> None:
        if str(reason).lower() in {"canceled", "cancelled"}:
            self.mark_ssd_cancelled(key)
            return
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = False
        state.ssd_backing_state = "failed"
        self.retire_resident(Tier.SSD, key)
        state.ssd_backing_attempts += 1
        if state.ssd_backing_attempts >= self.backing_retry_limit:
            self._urgent_backing.pop(key, None)
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="failed"
        )

    def observe_ssd_resident(self, key: OffloadKey) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = True
        state.ssd_backing_state = "resident"
        state.ssd_backing_attempts = 0
        self._urgent_backing.pop(key, None)
        self.publish_resident(Tier.SSD, key)
        self._publish_prefix_physical_event(
            "ssd", key, ready=True, state="ready"
        )

    def mark_ssd_absent(self, key: OffloadKey) -> None:
        state = self._state(key)
        was_resident = state.ssd_resident or state.ssd_backing_state == "resident"
        state.ssd_resident = False
        state.ssd_backing_state = "not_requested"
        self.retire_resident(Tier.SSD, key)
        if was_resident:
            state.ssd_backing_attempts = 0
        self._publish_prefix_physical_event(
            "ssd", key, ready=False, state="not_ready"
        )

    def mark_ssd_absent_by_id(self, key_id: str) -> None:
        key = self._keys_by_text.get(key_id)
        if key is not None:
            self.mark_ssd_absent(key)

    def mark_load_result(
        self, keys: Iterable[OffloadKey], *, success: bool
    ) -> None:
        if success:
            for key in keys:
                self.observe_ssd_resident(key)

    def update_cpu_pressure(self, pressure: float) -> None:
        self._cpu_pressure = min(1.0, max(0.0, float(pressure)))

    def placement_takeover_active(self, *, req_id: str) -> bool:
        return bool(
            self.eviction_engine is not None
            and self.eviction_engine.placement_takeover_active(
                pressure=self._cpu_pressure,
                generation=self._chain_generations.get(req_id),
            )
        )

    def placement_priority(
        self, key: OffloadKey, *, req_id: str
    ) -> tuple[float, int]:
        engine = self.eviction_engine
        return cast(
            tuple[float, int],
            engine.placement_priority(
                self.content_id(key),
                pressure=self._cpu_pressure,
                generation=self._chain_generations.get(req_id),
            ),
        )

    def update_ssd_stats(self, stats: dict[str, Any]) -> None:
        del stats

    def record_ssd_latency(
        self, direction: str, latency_us: float, *, blocks: int = 1
    ) -> None:
        per_block = float(latency_us) / max(1, int(blocks))
        attribute = (
            "_ssd_load_cost_us" if direction == "load" else "_ssd_store_cost_us"
        )
        current = getattr(self, attribute)
        setattr(
            self,
            attribute,
            per_block if current is None else 0.8 * current + 0.2 * per_block,
        )

    def active_request_count(self) -> int:
        return len(self._active_request_ids)

    def advance_step(self) -> None:
        self._step += 1

    def rank_eviction_candidates(
        self,
        candidates: list[tuple[OffloadKey, BlockStatus]],
        n: int,
        generation: int | None,
    ) -> list[OffloadKey]:
        if self.eviction_engine is None:
            return [key for key, _block in candidates[:n]]
        projected = self._chain_candidates(candidates)
        decision = self.eviction_engine.select_victims(
            projected,
            n,
            pressure=self._cpu_pressure,
            generation=generation,
        )
        selected = list(decision.physical_keys)
        if decision.lru_fallback or len(selected) != n:
            return [key for key, _block in candidates[:n]]
        candidate_keys = {key for key, _block in candidates}
        if len(set(selected)) != n or any(key not in candidate_keys for key in selected):
            return [key for key, _block in candidates[:n]]
        return selected

    def _chain_candidates(
        self, candidates: Iterable[tuple[OffloadKey, BlockStatus]]
    ) -> tuple[ChainSurvivalCandidate, ...]:
        grouped: OrderedDict[bytes, tuple[list[OffloadKey], list[int]]] = (
            OrderedDict()
        )
        for key, _block in candidates:
            keys, groups = grouped.setdefault(self.content_id(key), ([], []))
            keys.append(key)
            groups.append(int(get_offload_group_idx(key)))
        return tuple(
            ChainSurvivalCandidate(
                content,
                tuple(keys),
                len(keys),
                self.expected_kv_groups,
                tuple(groups),
            )
            for content, (keys, groups) in grouped.items()
        )

    def close_eviction(
        self,
        selected: Iterable[OffloadKey],
        applied: Iterable[OffloadKey],
        generation: int | None,
    ) -> int:
        if self.eviction_engine is None:
            return 0
        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        groups = tuple(
            ChainSurvivalEvictionGroup(
                candidate.logical_content_id,
                candidate.physical_keys,
                candidate.release_units,
                candidate.expected_group_count,
                candidate.group_indices,
            )
            for candidate in self._chain_candidates(
                (key, None) for key in selected_keys  # type: ignore[arg-type]
            )
            if candidate.complete
        )
        committed = self.eviction_engine.close_eviction_decision(
            generation,
            groups,
            applied_keys,
            selected_physical_keys=selected_keys,
        )
        return committed

    def record_eviction(self, key: OffloadKey) -> None:
        self.mark_cpu_resident(key, False)

    def reset(self) -> None:
        self._states.clear()
        self._cpu_blocks.clear()
        self._keys_by_text.clear()
        self._keys_by_content.clear()
        self._request_keys.clear()
        self._request_order.clear()
        self._request_positions.clear()
        self._request_authoritative_positions.clear()
        self._active_request_ids.clear()
        self._initial_gpu_prefix_blocks.clear()
        self._ready_keys.clear()
        self._ready_groups.clear()
        self._request_reused.clear()
        self._chain_generations.clear()
        self._gpu_access_staged.clear()
        self._recompute_feedback_epochs.clear()
        self._recompute_started_ns.clear()
        if self._regret2_hot_path_profiles is not None:
            self._regret2_hot_path_profiles.clear()
        self._urgent_backing.clear()
        self._inflight_backing.clear()
        self._recompute_profiles.clear()
        self._content_epochs.clear()
        self._content_epoch_sequence = 0
        if self._prefix_closure is not None:
            self._prefix_closure.reset()
        self._cpu_load_cost_us = None
        self._ssd_load_cost_us = None
        self._ssd_store_cost_us = None
        self._recompute_cost_us = None
        self.resident_candidates.clear()
        if self.eviction_engine is not None:
            self.eviction_engine.reset()
        if self.regret2_engine is not None:
            self.regret2_engine.reset()

    def native_run_telemetry_summary(self) -> dict[str, Any]:
        return {
            "prefix_closure_shadow": (
                self._prefix_closure.telemetry_summary()
                if self._prefix_closure is not None
                else None
            ),
            "regret2_policy": (
                self.regret2_engine.state_summary()
                if self.regret2_engine is not None
                else None
            ),
        }

    def emit_feature_summary(self) -> None:
        if self.regret2_engine is None or self.metrics is None:
            return
        summary = self.regret2_engine.state_summary()
        self.metrics.record(
            "regret2_policy_summary",
            success=True,
            state=summary,
            observed_cost_us={
                "cpu_load_per_block": self._cpu_load_cost_us,
                "ssd_load_per_block": self._ssd_load_cost_us,
                "recompute_per_logical_group": self._recompute_cost_us,
            },
            loss_semantics=self.regret2_engine.loss_semantics,
            cost_feedback_enabled=self.regret2_engine.cost_feedback_enabled,
            loss_components=self.regret2_engine.loss_components,
            applied_loss_semantic_counts=(
                self.regret2_engine.applied_loss_semantic_counts
            ),
        )


class SAVERAdvisoryCachePolicy(CachePolicy):
    """vLLM-owned block map with an oldest-64 advisory victim window."""

    def __init__(
        self,
        cache_capacity: int,
        coordinator: SAVERPolicyCoordinator | None = None,
    ) -> None:
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.coordinator = coordinator or SAVERPolicyCoordinator(
            block_tokens=16, policy_mode="chain"
        )
        self.cache_capacity = int(cache_capacity)
        self._pending_source_slot_offer: PromotionSourceSlotOffer | None = None
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation: int | None = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False
        self._eviction_shortfall: dict[str, int | str] | None = None
        self._promotion_eviction_action: dict[str, int] | None = None
        self._promotion_source_slot_offer: PromotionSourceSlotOffer | None = None

    def stage_eviction_once(
        self,
        req_id: str,
        plan: PromotionSourceSlotOffer | None = None,
        *,
        promotion: bool = False,
        destructive_promotion: bool = False,
    ) -> None:
        self._pending_eviction_request_id = req_id
        self._pending_eviction_generation = self.coordinator._chain_generations.get(
            req_id
        )
        self._pending_source_slot_offer = plan
        self._pending_promotion_eviction = promotion
        self._pending_destructive_promotion = destructive_promotion

    def discard_staged_eviction(self) -> None:
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation = None
        self._pending_source_slot_offer = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False

    def pop_eviction_shortfall(self) -> dict[str, int | str] | None:
        summary = self._eviction_shortfall
        self._eviction_shortfall = None
        return summary

    def pop_promotion_eviction_action(self) -> dict[str, int] | None:
        summary = self._promotion_eviction_action
        self._promotion_eviction_action = None
        return summary

    def pop_promotion_source_slot_offer(
        self,
    ) -> PromotionSourceSlotOffer | None:
        offer = self._promotion_source_slot_offer
        self._promotion_source_slot_offer = None
        return offer

    def _build_promotion_source_slot_offer(
        self,
        candidates: list[tuple[OffloadKey, BlockStatus]],
        safe: list[tuple[OffloadKey, BlockStatus]],
    ) -> PromotionSourceSlotOffer | None:
        victim_keys = tuple(key for key, block in candidates if block.is_ready)
        if len(victim_keys) != len(candidates):
            return None
        victim_set = set(victim_keys)
        exchange: list[OffloadKey] = []
        visited: set[OffloadKey] = set()
        for key in victim_keys:
            if key in visited or self.coordinator.ssd_is_ready(key):
                continue
            complete = self.coordinator.complete_content_keys(key)
            if complete is None or any(item not in victim_set for item in complete):
                return None
            visited.update(complete)
            exchange.extend(
                item for item in complete if not self.coordinator.ssd_is_ready(item)
            )
        return PromotionSourceSlotOffer(
            victim_keys=victim_keys,
            exchange_keys=tuple(exchange),
            initial_safe_blocks=len(safe),
        )

    def _capture_eviction_shortfall(
        self,
        n: int,
        protected: set[OffloadKey],
        candidates: list[tuple[OffloadKey, BlockStatus]] | None = None,
        safe: list[tuple[OffloadKey, BlockStatus]] | None = None,
    ) -> None:
        eligible = {
            key
            for key, block in self.blocks.items()
            if block.ref_cnt == 0 and key not in protected
        }
        safety_class = {
            key: self.coordinator.eviction_safety_class(key) for key in eligible
        }
        safe_eligible = {
            key for key, safety in safety_class.items() if safety != "unsafe"
        }
        unsafe_eligible = eligible - safe_eligible
        candidate_keys = (
            {key for key, _block in candidates} if candidates is not None else set()
        )
        exchangeable_blocks = 0
        global_exchangeable_blocks = 0
        visited: set[OffloadKey] = set()
        for key in self.blocks:
            if key in visited:
                continue
            complete_keys = self.coordinator.complete_content_keys(key)
            if complete_keys is None:
                continue
            visited.update(complete_keys)
            if all(group_key in unsafe_eligible for group_key in complete_keys):
                global_exchangeable_blocks += len(complete_keys)
                if all(group_key in candidate_keys for group_key in complete_keys):
                    exchangeable_blocks += len(complete_keys)
        safe_candidate_blocks = len(safe) if safe is not None else 0
        self._eviction_shortfall = {
            "failure_class": (
                "candidate_shortage"
                if len(eligible) < n
                else "backing_shortage"
            ),
            "required_evictions": n,
            "eligible_eviction_blocks": len(eligible),
            "safe_candidate_blocks": safe_candidate_blocks,
            "unsafe_shortfall_blocks": (
                n - safe_candidate_blocks if safe is not None else 0
            ),
            "global_safe_eligible_blocks": len(safe_eligible),
            "ssd_backed_safe_candidate_blocks": sum(
                safety_class[key] == "ssd_backed" for key in candidate_keys
            ),
            "global_ssd_backed_safe_eligible_blocks": sum(
                safety == "ssd_backed" for safety in safety_class.values()
            ),
            "droppable_safe_candidate_blocks": sum(
                safety_class[key] == "droppable" for key in candidate_keys
            ),
            "global_droppable_safe_eligible_blocks": sum(
                safety == "droppable" for safety in safety_class.values()
            ),
            "retry_exhausted_safe_candidate_blocks": sum(
                safety_class[key] == "retry_exhausted" for key in candidate_keys
            ),
            "global_retry_exhausted_safe_eligible_blocks": sum(
                safety == "retry_exhausted" for safety in safety_class.values()
            ),
            "exchangeable_complete_blocks": exchangeable_blocks,
            "global_exchangeable_complete_blocks": global_exchangeable_blocks,
        }

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        block_tokens: int,
        req_id: str = "policy-direct",
    ) -> None:
        self.coordinator.observe_request(keys, req_id, block_tokens)

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.blocks.get(key)

    def insert(self, key: OffloadKey, block: BlockStatus) -> None:
        self.blocks[key] = block
        self.coordinator.track_cpu_block(key, block)

    def remove(self, key: OffloadKey) -> None:
        del self.blocks[key]
        self.coordinator.mark_cpu_resident(key, False)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        touched: list[OffloadKey] = []
        for key in reversed(tuple(keys)):
            if key in self.blocks:
                self.blocks.move_to_end(key)
                touched.append(key)
        self.coordinator.touch_resident(Tier.CPU, touched)

    def first_admission_reference(
        self,
        offered: Collection[OffloadKey],
        *,
        req_id: str,
    ) -> tuple[tuple[OffloadKey, ...], tuple[float, int]] | None:
        offered_keys = set(offered)
        grouped: OrderedDict[
            bytes, list[tuple[OffloadKey, BlockStatus]]
        ] = OrderedDict()
        for key, block in islice(
            self.blocks.items(), CHAIN_SURVIVAL_CANDIDATE_WINDOW
        ):
            grouped.setdefault(self.coordinator.content_id(key), []).append(
                (key, block)
            )
        expected = self.coordinator.expected_kv_groups
        for entries in grouped.values():
            keys = tuple(key for key, _block in entries)
            if (
                len(keys) == expected
                and {int(get_offload_group_idx(key)) for key in keys}
                == set(range(expected))
                and all(
                    block.ref_cnt == 0 and key not in offered_keys
                    for key, block in entries
                )
                and all(
                    self.coordinator.can_evict_without_backing(key)
                    for key in keys
                )
            ):
                return (
                    keys,
                    self.coordinator.placement_priority(
                        keys[0], req_id=req_id
                    ),
                )
        return None

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        self._eviction_shortfall = None
        self._promotion_eviction_action = None
        self._promotion_source_slot_offer = None
        exact_plan = self._pending_source_slot_offer
        request_id = self._pending_eviction_request_id
        generation = self._pending_eviction_generation
        promotion = self._pending_promotion_eviction
        destructive_promotion = self._pending_destructive_promotion
        self._pending_source_slot_offer = None
        self._pending_eviction_request_id = ""
        self._pending_eviction_generation = None
        self._pending_promotion_eviction = False
        self._pending_destructive_promotion = False
        if n == 0:
            if exact_plan is None:
                return []
            self._capture_eviction_shortfall(n, protected)
            return None
        self.coordinator.update_cpu_pressure(
            len(self.blocks) / max(1, self.cache_capacity)
        )
        indexed_regret2 = None
        indexed_cold_last_copy = None
        if (
            exact_plan is None
            and self.coordinator.policy_mode == "regret2"
        ):

            def legal(candidate: ResidentCandidate) -> bool:
                for key in candidate.physical_keys:
                    block = self.blocks.get(key)
                    if (
                        block is None
                        or block.ref_cnt != 0
                        or key in protected
                        or (
                            not destructive_promotion
                            and not self.coordinator.can_evict_without_backing(key)
                        )
                    ):
                        return False
                return True

            if destructive_promotion:
                indexed_cold_last_copy = (
                    self.coordinator.select_indexed_cold_last_copy(
                        n,
                        tier=Tier.CPU,
                        legal=legal,
                    )
                )
            if destructive_promotion and indexed_cold_last_copy is None:
                return None
        physical_window = (
            ()
            if indexed_cold_last_copy is not None
            else tuple(
                islice(self.blocks.items(), CHAIN_SURVIVAL_CANDIDATE_WINDOW)
            )
        )
        window_candidates = [
            (key, block)
            for key, block in physical_window
            if block.ref_cnt == 0 and key not in protected
        ]
        if exact_plan is not None:
            selected = list(exact_plan.victim_keys)
            selected_set = set(selected)
            valid = exact_plan.required_victims == n and len(selected_set) == n
            if valid:
                for key in selected:
                    block = self.blocks.get(key)
                    if (
                        block is None
                        or not block.is_ready
                        or block.ref_cnt != 0
                        or key in protected
                    ):
                        valid = False
                        break
                    complete = self.coordinator.complete_content_keys(key)
                    if complete is None or any(
                        item not in selected_set for item in complete
                    ):
                        valid = False
                        break
            if not valid:
                self._capture_eviction_shortfall(n, protected)
                return None
        elif indexed_cold_last_copy is not None:
            selected = list(indexed_cold_last_copy)
            regret2_token = None
        else:
            selected: list[OffloadKey] | None = None
            regret2_token: int | None = None
            chain_window = (
                self.coordinator.policy_mode == "chain"
                and (
                    len(window_candidates) >= n
                    or (
                        promotion
                        and self.coordinator.backing_mode == "deferred"
                        and n <= CHAIN_SURVIVAL_CANDIDATE_WINDOW
                    )
                )
            )
            candidates = window_candidates
            if promotion and self.coordinator.policy_mode == "regret2":
                candidates = [
                    (key, block)
                    for key, block in self.blocks.items()
                    if block.ref_cnt == 0 and key not in protected
                ]
            elif not chain_window:
                candidates = list(
                    islice(
                        (
                            (key, block)
                            for key, block in self.blocks.items()
                            if block.ref_cnt == 0 and key not in protected
                        ),
                        n,
                    )
                )
            if len(candidates) < n:
                self._capture_eviction_shortfall(n, protected)
                return None
            if self.coordinator.backing_mode == "deferred":
                safe = [
                    candidate
                    for candidate in candidates
                    if self.coordinator.can_evict_without_backing(candidate[0])
                ]
                if promotion and chain_window:
                    safe_keys = {key for key, _block in safe}
                    complete_safe = [
                        candidate
                        for candidate in safe
                        if (
                            complete := self.coordinator.complete_content_keys(
                                candidate[0]
                            )
                        )
                        is not None
                        and all(key in safe_keys for key in complete)
                    ]
                    if len(complete_safe) >= n:
                        candidates = complete_safe
                    else:
                        self.coordinator.request_urgent_backing(
                            key
                            for key, _block in candidates
                            if key not in safe_keys
                        )
                        offer_candidates = candidates[:n]
                        offer_safe = [
                            candidate
                            for candidate in offer_candidates
                            if candidate[0] in safe_keys
                        ]
                        offer = self._build_promotion_source_slot_offer(
                            offer_candidates,
                            offer_safe,
                        )
                        if offer is not None:
                            self._promotion_source_slot_offer = offer
                            return None
                        self._capture_eviction_shortfall(
                            n,
                            protected,
                            candidates,
                            safe,
                        )
                        return None
                elif len(safe) < n:
                    safe_keys = {key for key, _block in safe}
                    self.coordinator.request_urgent_backing(
                        key
                        for key, _block in candidates
                        if key not in safe_keys
                    )
                    if promotion and self.coordinator.policy_mode in {
                        "lru",
                        "regret2",
                    }:
                        selected = list(
                            islice(
                                (
                                    key
                                    for key, block in self.blocks.items()
                                    if block.ref_cnt == 0
                                    and key not in protected
                                    and self.coordinator.ssd_is_ready(key)
                                ),
                                n,
                            )
                        )
                    if selected is None or len(selected) < n:
                        offer_allowed = promotion and (
                            self.coordinator.policy_mode in {"lru", "regret2"}
                            or n > CHAIN_SURVIVAL_CANDIDATE_WINDOW
                        )
                        if offer_allowed:
                            offer = self._build_promotion_source_slot_offer(
                                candidates,
                                safe,
                            )
                            if offer is not None:
                                self._promotion_source_slot_offer = offer
                                return None
                        self._capture_eviction_shortfall(
                            n,
                            protected,
                            candidates,
                            safe,
                        )
                        return None
                    self._promotion_eviction_action = {
                        "required_evictions": n,
                        "initial_safe_blocks": len(safe),
                        "selected_ssd_backed_blocks": len(selected),
                    }
                else:
                    candidates = safe
            if selected is None:
                selected = (
                    self.coordinator.rank_eviction_candidates(
                        candidates,
                        n,
                        generation,
                    )
                    if chain_window
                    else [key for key, _block in candidates[:n]]
                )
        if (
            exact_plan is None
            and indexed_cold_last_copy is None
            and self.coordinator.policy_mode == "regret2"
        ):
            baseline = self.coordinator.make_regret2_baseline_plan(
                "lru", selected
            )
            if baseline is not None:
                reuse_plan = self.coordinator.make_regret2_reuse_plan(
                    Tier.CPU,
                    baseline.release_units,
                    legal,
                )
                indexed_regret2 = (
                    self.coordinator.select_indexed_regret2_eviction(
                        baseline,
                        reuse_plan,
                        tier=Tier.CPU,
                        request_id=request_id,
                        legal=legal,
                    )
                )
                if indexed_regret2 is not None:
                    indexed_selected, regret2_token, _indexed_reason = (
                        indexed_regret2
                    )
                    selected = list(indexed_selected)
        if exact_plan is not None:
            regret2_token = None

        victims = [(key, self.blocks[key]) for key in selected]
        applied: list[OffloadKey] = []
        for key, _block in victims:
            del self.blocks[key]
            self.coordinator.record_eviction(key)
            applied.append(key)
        self.coordinator.close_regret2_eviction(
            regret2_token,
            selected,
            applied,
        )
        self.coordinator.close_eviction(selected, applied, generation)
        return victims

    def clear(self) -> None:
        self.discard_staged_eviction()
        self.blocks.clear()
        self.coordinator.reset()


__all__ = [
    "PolicySignals",
    "PolicySnapshot",
    "PromotionSourceSlotOffer",
    "SAVERAdvisoryCachePolicy",
    "SAVERDecision",
    "SAVERPolicyCoordinator",
]
