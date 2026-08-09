"""Small scheduler-side policy adapter for LRU and chain replacement."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import islice
from typing import Any, Iterable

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
from src.saver.engine.tier_exchange import TierExchangePlan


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
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ssd_backing_attempts: int = 0


@dataclass(frozen=True)
class _ReciprocalPair:
    lease_keys: tuple[OffloadKey, ...]
    victim_keys: tuple[OffloadKey, ...]
    persistent_union_gain_blocks: int


@dataclass(frozen=True)
class ReciprocalSelection:
    victim_keys: tuple[OffloadKey, ...]
    lease_keys: tuple[OffloadKey, ...]
    paired_keys: tuple[OffloadKey, ...]
    persistent_union_gain_blocks: int
    reason: str


@dataclass(frozen=True)
class _RecomputeProfile:
    total_cost_us: float
    token_count: int


class SAVERPolicyCoordinator:
    """Own request observations, SSD staging state and chain feedback."""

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
        promotion_reciprocal_cpu_victim_enabled: bool = False,
        max_entries: int = 64_000,
        policy_mode: str = "chain",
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
        self.promotion_reciprocal_cpu_victim_enabled = bool(
            promotion_reciprocal_cpu_victim_enabled
        )
        self.max_entries = max(1, int(max_entries))
        self.policy_mode = str(policy_mode).lower()
        if self.policy_mode not in {"lru", "chain"}:
            raise ValueError("policy_mode must be lru or chain")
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
        self._states: OrderedDict[OffloadKey, _SignalState] = OrderedDict()
        self._cpu_blocks: dict[OffloadKey, BlockStatus] = {}
        self._keys_by_text: dict[str, OffloadKey] = {}
        self._keys_by_content: dict[bytes, set[OffloadKey]] = {}
        self._request_keys: dict[str, set[OffloadKey]] = {}
        self._request_order: dict[str, list[bytes]] = {}
        self._request_positions: dict[str, dict[bytes, int]] = {}
        self._active_request_ids: set[str] = set()
        self._ready_keys: dict[str, set[OffloadKey]] = {}
        self._ready_groups: dict[str, dict[bytes, set[int]]] = {}
        self._request_reused: dict[str, dict[bytes, bool]] = {}
        self._chain_generations: dict[str, int] = {}
        self._chain_generation_seq = 0
        self._urgent_backing: OrderedDict[OffloadKey, None] = OrderedDict()
        self._inflight_backing: set[OffloadKey] = set()
        self._cpu_authoritative: set[OffloadKey] = set()
        self._reciprocal_pairs: OrderedDict[bytes, _ReciprocalPair] = OrderedDict()
        self._reciprocal_by_lease: dict[OffloadKey, bytes] = {}
        self._reciprocal_by_victim: dict[OffloadKey, bytes] = {}
        self._pending_reciprocal_canceled: set[tuple[OffloadKey, ...]] = set()
        self._pending_reciprocal_by_victim: dict[
            OffloadKey, tuple[OffloadKey, ...]
        ] = {}
        self._captured_backing: OrderedDict[OffloadKey, None] | None = None
        self._recompute_profiles: dict[str, _RecomputeProfile] = {}
        self._step = 0
        self._cpu_pressure: float | None = None
        self._ssd_load_cost_us: float | None = None
        self._ssd_store_cost_us: float | None = None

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

    def _complete_group(
        self, keys: Iterable[OffloadKey]
    ) -> tuple[OffloadKey, ...] | None:
        ordered = tuple(sorted(keys, key=get_offload_group_idx))
        if not ordered:
            return None
        content = self.content_id(ordered[0])
        if (
            len(ordered) != self.expected_kv_groups
            or any(self.content_id(key) != content for key in ordered)
            or {int(get_offload_group_idx(key)) for key in ordered}
            != set(range(self.expected_kv_groups))
        ):
            return None
        return ordered

    def _discard_reciprocal_pair(self, content: bytes) -> None:
        pair = self._reciprocal_pairs.pop(content, None)
        if pair is None:
            return
        for key in pair.lease_keys:
            self._reciprocal_by_lease.pop(key, None)
        for key in pair.victim_keys:
            self._reciprocal_by_victim.pop(key, None)

    def _discard_reciprocal_for_key(self, key: OffloadKey) -> None:
        content = self._reciprocal_by_lease.get(key)
        if content is None:
            content = self._reciprocal_by_victim.get(key)
        if content is not None:
            self._discard_reciprocal_pair(content)

    def publish_reciprocal_pair_by_id(
        self,
        lease_key_ids: Iterable[str],
        victim_keys: Iterable[OffloadKey],
        persistent_union_gain_blocks: int = 0,
    ) -> bool:
        if not self.promotion_reciprocal_cpu_victim_enabled:
            return False
        lease_ids = tuple(lease_key_ids)
        lease = self._complete_group(
            self._keys_by_text[key_id]
            for key_id in lease_ids
            if key_id in self._keys_by_text
        )
        victims = self._complete_group(victim_keys)
        if (
            lease is None
            or victims is None
            or any(key not in self._cpu_authoritative for key in lease)
            or any(not self.cpu_is_ready(key) for key in lease)
            or any(not self.cpu_is_ready(key) for key in victims)
            or any(not self.ssd_is_ready(key) for key in victims)
        ):
            for key_id in lease_ids:
                key = self._keys_by_text.get(key_id)
                if key is not None:
                    self._cpu_authoritative.discard(key)
            return False
        for key in (*lease, *victims):
            self._discard_reciprocal_for_key(key)
        content = self.content_id(lease[0])
        pair = _ReciprocalPair(
            lease, victims, int(persistent_union_gain_blocks)
        )
        self._reciprocal_pairs[content] = pair
        for key in lease:
            self._reciprocal_by_lease[key] = content
        for key in victims:
            self._reciprocal_by_victim[key] = content
        if self.metrics is not None:
            self.metrics.record(
                "promotion_reciprocal_pair_ready",
                success=True,
                blocks=len(lease),
                persistent_union_gain_blocks=pair.persistent_union_gain_blocks,
                lease_key_ids=[self._key_text(key) for key in lease],
                victim_key_ids=[self._key_text(key) for key in victims],
            )
        return True

    def discard_pending_reciprocal_by_id(
        self, lease_key_ids: Iterable[str]
    ) -> None:
        for key_id in lease_key_ids:
            key = self._keys_by_text.get(key_id)
            if key is None:
                continue
            self._cpu_authoritative.discard(key)
            self._discard_reciprocal_for_key(key)

    def register_pending_reciprocal(
        self, victim_keys: Iterable[OffloadKey]
    ) -> None:
        victims = tuple(victim_keys)
        for key in victims:
            self._pending_reciprocal_by_victim[key] = victims

    def consume_pending_reciprocal(
        self, victim_keys: Iterable[OffloadKey]
    ) -> bool:
        victims = tuple(victim_keys)
        canceled = victims in self._pending_reciprocal_canceled
        self._pending_reciprocal_canceled.discard(victims)
        for key in victims:
            if self._pending_reciprocal_by_victim.get(key) == victims:
                self._pending_reciprocal_by_victim.pop(key)
        return not canceled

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
                ),
                None,
            )
            if victim is None:
                return
            self._states.pop(victim)
            self._cpu_blocks.pop(victim, None)
            self._cpu_authoritative.discard(victim)
            self._discard_reciprocal_for_key(victim)
            self._keys_by_text.pop(self._key_text(victim), None)
            content = self.content_id(victim)
            keys = self._keys_by_content.get(content)
            if keys is not None:
                keys.discard(victim)
                if not keys:
                    self._keys_by_content.pop(content)

    def begin_request(self, req_id: str) -> bool:
        created = req_id not in self._active_request_ids
        self._active_request_ids.add(req_id)
        if created and self.eviction_engine is not None:
            self._chain_generation_seq += 1
            generation = self._chain_generation_seq
            self._chain_generations[req_id] = generation
            self.eviction_engine.begin_chain(generation)
        return created

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int | None = None,
    ) -> None:
        self.begin_request(req_id)
        self._observe_order(keys, req_id, int(block_tokens or self.block_tokens))

    def observe_lookup(self, key: OffloadKey, req_id: str) -> None:
        self.begin_request(req_id)
        self._observe_order((key,), req_id, self.block_tokens)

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
            request_keys.add(key)

    def touch(self, keys: Iterable[OffloadKey], req_id: str | None = None) -> None:
        key_list = list(keys)
        self._step += 1
        if req_id is not None:
            self.begin_request(req_id)
            self._observe_order(key_list, req_id, self.block_tokens)
        for key in key_list:
            pending = self._pending_reciprocal_by_victim.get(key)
            if pending is not None:
                self._pending_reciprocal_canceled.add(pending)
            if key in self._reciprocal_by_victim:
                self._discard_reciprocal_for_key(key)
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
        self._request_positions.pop(req_id, None)
        self._ready_keys.pop(req_id, None)
        self._ready_groups.pop(req_id, None)
        self._request_reused.pop(req_id, None)
        generation = self._chain_generations.pop(req_id, None)
        if generation is not None and self.eviction_engine is not None:
            self.eviction_engine.finish_chain(
                generation,
                commit_allowed=commit_allowed,
            )
        self._recompute_profiles.pop(req_id, None)
        self._trim_states()

    def rollback_request_start(
        self,
        req_id: str,
        *,
        created: bool,
        profile_existed: bool = True,
    ) -> None:
        if created:
            self._active_request_ids.discard(req_id)
            generation = self._chain_generations.pop(req_id, None)
            if generation is not None and self.eviction_engine is not None:
                self.eviction_engine.abort_chain(generation)
            self._request_order.pop(req_id, None)
            self._request_positions.pop(req_id, None)
            for key in self._request_keys.pop(req_id, set()):
                state = self._states.get(key)
                if state is not None:
                    state.request_positions.pop(req_id, None)
                    state.active_requests.discard(req_id)
            self._ready_keys.pop(req_id, None)
            self._ready_groups.pop(req_id, None)
            self._request_reused.pop(req_id, None)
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

    def _admit_by_frontier(self, state: _SignalState) -> bool:
        owners = state.finished_owners + len(state.active_requests)
        return bool(
            self.store_admission_mode == "all"
            or state.token_start < self._store_frontier(max(1, owners))
        )

    def decide_store_prefix(
        self,
        keys: Iterable[OffloadKey],
        *,
        req_id: str | None = None,
        backing_only: bool = False,
    ) -> dict[OffloadKey, SAVERDecision]:
        decisions: dict[OffloadKey, SAVERDecision] = {}
        for key in keys:
            state = self._state(key)
            admit = not backing_only and self._admit_by_frontier(state)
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
        for key in keys:
            if (
                key not in self._cpu_authoritative
                and self.should_persist(key)
                and not self.backing_is_satisfied(key)
            ):
                self._urgent_backing[key] = None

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
            and key not in self._cpu_authoritative
            and state.ssd_backing_attempts < self.backing_retry_limit
        )

    def backing_is_satisfied(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return state.ssd_resident or key in self._inflight_backing

    def can_evict_without_backing(self, key: OffloadKey) -> bool:
        state = self._state(key)
        return bool(
            key not in self._cpu_authoritative
            and (
                not self.should_persist(key)
                or state.ssd_resident
                or state.ssd_backing_attempts >= self.backing_retry_limit
            )
        )

    def request_tier_exchange_backing(
        self, keys: Iterable[OffloadKey], *, req_id: str | None = None
    ) -> None:
        del req_id
        key_list = tuple(keys)
        if self._captured_backing is not None:
            for key in key_list:
                self._captured_backing[key] = None
            return
        self.commit_backing_requests(key_list)

    def begin_backing_request_capture(self) -> None:
        self._captured_backing = OrderedDict()

    def finish_backing_request_capture(self) -> tuple[OffloadKey, ...]:
        captured = tuple(self._captured_backing or ())
        self._captured_backing = None
        return captured

    def commit_backing_requests(self, keys: Iterable[OffloadKey]) -> None:
        fallback: list[OffloadKey] = []
        for key in keys:
            if self._state(key).cpu_resident:
                if key in self._cpu_authoritative:
                    fallback.append(key)
                    self._discard_reciprocal_for_key(key)
                self._cpu_authoritative.discard(key)
                self._urgent_backing[key] = None
        if fallback and self.metrics is not None:
            self.metrics.record(
                "promotion_reciprocal_pair_fallback",
                success=True,
                blocks=len(fallback),
                key_ids=[self._key_text(key) for key in fallback],
            )

    def request_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        self.request_tier_exchange_backing(keys)

    def urgent_backing_keys(self) -> tuple[OffloadKey, ...]:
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

    def mark_cpu_resident(self, key: OffloadKey, resident: bool) -> None:
        self._state(key).cpu_resident = bool(resident)
        if not resident:
            self._cpu_blocks.pop(key, None)
            self._urgent_backing.pop(key, None)
            self._cpu_authoritative.discard(key)
            self._discard_reciprocal_for_key(key)

    def cpu_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        if state is None or not state.cpu_resident:
            return False
        block = self._cpu_blocks.get(key)
        return block is None or block.is_ready

    def cpu_is_ready_by_id(self, key_id: str) -> bool:
        key = self._keys_by_text.get(key_id)
        return key is not None and self.cpu_is_ready(key)

    def ssd_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        return state is not None and state.ssd_resident

    def mark_ssd_pending(self, key: OffloadKey) -> None:
        if key in self._reciprocal_by_lease:
            self._cpu_authoritative.discard(key)
            self._discard_reciprocal_for_key(key)
        state = self._state(key)
        state.ssd_backing_state = "pending"
        self._inflight_backing.add(key)

    def mark_ssd_result(self, key: OffloadKey, *, success: bool) -> None:
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = bool(success)
        state.ssd_backing_state = "resident" if success else "failed"
        if success:
            state.ssd_backing_attempts = 0
            self._urgent_backing.pop(key, None)
            self._cpu_authoritative.discard(key)
            if key in self._reciprocal_by_lease:
                self._discard_reciprocal_for_key(key)
        else:
            state.ssd_backing_attempts += 1
            if key in self._reciprocal_by_victim:
                self._discard_reciprocal_for_key(key)

    def mark_ssd_skipped(self, key: OffloadKey, *, reason: str) -> None:
        del reason
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = False
        state.ssd_backing_state = "failed"
        state.ssd_backing_attempts += 1
        if key in self._reciprocal_by_victim:
            self._discard_reciprocal_for_key(key)

    def observe_ssd_resident(self, key: OffloadKey) -> None:
        if key in self._reciprocal_by_victim:
            self._discard_reciprocal_for_key(key)
        if key in self._reciprocal_by_lease:
            self._cpu_authoritative.discard(key)
            self._discard_reciprocal_for_key(key)
        state = self._state(key)
        state.ssd_resident = True
        state.ssd_backing_state = "resident"
        state.ssd_backing_attempts = 0

    def mark_ssd_absent(self, key: OffloadKey) -> None:
        state = self._state(key)
        was_resident = state.ssd_resident or state.ssd_backing_state == "resident"
        state.ssd_resident = False
        state.ssd_backing_state = "not_requested"
        if was_resident:
            state.ssd_backing_attempts = 0
        if key in self._reciprocal_by_victim:
            self._discard_reciprocal_for_key(key)

    def mark_ssd_absent_by_id(self, key_id: str) -> None:
        key = self._keys_by_text.get(key_id)
        if key is not None:
            self.mark_ssd_absent(key)

    def mark_ssd_lease_consumed_by_id(self, key_id: str) -> None:
        key = self._keys_by_text.get(key_id)
        if key is None:
            return
        self.mark_ssd_absent(key)
        if self._state(key).cpu_resident:
            self._cpu_authoritative.add(key)

    def _reciprocal_pair_ready(
        self,
        pair: _ReciprocalPair,
        protected: set[OffloadKey],
    ) -> bool:
        return bool(
            all(
                key in self._cpu_authoritative and self.cpu_is_ready(key)
                for key in pair.lease_keys
            )
            and all(
                key not in protected
                and self.ssd_is_ready(key)
                and (block := self._cpu_blocks.get(key)) is not None
                and block.is_ready
                and block.ref_cnt == 0
                for key in pair.victim_keys
            )
        )

    def select_reciprocal_victims(
        self,
        native_keys: Iterable[OffloadKey],
        protected: set[OffloadKey],
        *,
        reason: str,
    ) -> ReciprocalSelection | None:
        if not self.promotion_reciprocal_cpu_victim_enabled:
            return None
        native = tuple(native_keys)
        unsafe = tuple(
            key for key in native if not self.can_evict_without_backing(key)
        )
        if not unsafe:
            return None
        pair_contents: list[bytes] = []
        for key in unsafe:
            content = self._reciprocal_by_lease.get(key)
            if content is None:
                return None
            if content not in pair_contents:
                pair_contents.append(content)
        pairs = tuple(self._reciprocal_pairs[content] for content in pair_contents)
        lease_keys = tuple(key for pair in pairs for key in pair.lease_keys)
        paired_keys = tuple(key for pair in pairs for key in pair.victim_keys)
        if (
            any(not self._reciprocal_pair_ready(pair, protected) for pair in pairs)
            or any(key not in native for key in lease_keys)
        ):
            return None
        lease_set = set(lease_keys)
        victims = tuple(key for key in native if key not in lease_set) + paired_keys
        if len(victims) != len(native) or len(set(victims)) != len(victims):
            return None
        union_gain = sum(pair.persistent_union_gain_blocks for pair in pairs)
        selection = ReciprocalSelection(
            victims, lease_keys, paired_keys, union_gain, reason
        )
        if self.metrics is not None:
            self.metrics.record(
                "promotion_reciprocal_selected",
                success=True,
                reason=reason,
                blocks=len(paired_keys),
                persistent_union_gain_blocks=union_gain,
                lease_key_ids=[self._key_text(key) for key in lease_keys],
                victim_key_ids=[self._key_text(key) for key in paired_keys],
            )
        return selection

    def select_promotion_pressure_release(
        self,
        needed: int,
        protected: set[OffloadKey],
    ) -> ReciprocalSelection | None:
        if not self.promotion_reciprocal_cpu_victim_enabled or needed <= 0:
            return None
        selected: list[_ReciprocalPair] = []
        blocks = 0
        for pair in self._reciprocal_pairs.values():
            if blocks == needed:
                break
            if blocks + len(pair.victim_keys) > needed:
                continue
            if not self._reciprocal_pair_ready(pair, protected):
                continue
            selected.append(pair)
            blocks += len(pair.victim_keys)
        if blocks != needed:
            return None
        lease_keys = tuple(key for pair in selected for key in pair.lease_keys)
        paired_keys = tuple(key for pair in selected for key in pair.victim_keys)
        selection = ReciprocalSelection(
            paired_keys,
            lease_keys,
            paired_keys,
            sum(pair.persistent_union_gain_blocks for pair in selected),
            "promotion_pressure",
        )
        if self.metrics is not None:
            self.metrics.record(
                "promotion_reciprocal_selected",
                success=True,
                reason="promotion_pressure",
                blocks=len(paired_keys),
                persistent_union_gain_blocks=(
                    selection.persistent_union_gain_blocks
                ),
                lease_key_ids=[self._key_text(key) for key in lease_keys],
                victim_key_ids=[self._key_text(key) for key in paired_keys],
            )
        return selection

    def complete_reciprocal_selection(
        self,
        selection: ReciprocalSelection,
        applied: Iterable[OffloadKey],
    ) -> bool:
        applied_keys = tuple(applied)
        success = applied_keys == selection.victim_keys
        if not success:
            return False
        for key in selection.lease_keys:
            self._discard_reciprocal_for_key(key)
        if self.metrics is not None:
            event = (
                "promotion_reciprocal_pressure_release_applied"
                if selection.reason == "promotion_pressure"
                else "promotion_reciprocal_applied"
            )
            self.metrics.record(
                event,
                success=True,
                blocks=len(selection.paired_keys),
                persistent_union_gain_blocks=(
                    selection.persistent_union_gain_blocks
                ),
                lease_key_ids=[
                    self._key_text(key) for key in selection.lease_keys
                ],
                victim_key_ids=[
                    self._key_text(key) for key in selection.paired_keys
                ],
            )
        return True

    def mark_load_result(
        self, keys: Iterable[OffloadKey], *, success: bool
    ) -> None:
        if success:
            for key in keys:
                self.observe_ssd_resident(key)

    def update_cpu_pressure(self, pressure: float) -> None:
        self._cpu_pressure = min(1.0, max(0.0, float(pressure)))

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
        self._active_request_ids.clear()
        self._ready_keys.clear()
        self._ready_groups.clear()
        self._request_reused.clear()
        self._chain_generations.clear()
        self._urgent_backing.clear()
        self._inflight_backing.clear()
        self._cpu_authoritative.clear()
        self._reciprocal_pairs.clear()
        self._reciprocal_by_lease.clear()
        self._reciprocal_by_victim.clear()
        self._pending_reciprocal_canceled.clear()
        self._pending_reciprocal_by_victim.clear()
        self._captured_backing = None
        self._recompute_profiles.clear()
        if self.eviction_engine is not None:
            self.eviction_engine.reset()

    def emit_feature_summary(self) -> None:
        return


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
        self._pending_tier_exchange_plan: TierExchangePlan | None = None
        self._pending_eviction_generation: int | None = None

    def stage_eviction_once(
        self,
        req_id: str,
        plan: TierExchangePlan | None = None,
    ) -> None:
        self._pending_eviction_generation = self.coordinator._chain_generations.get(
            req_id
        )
        self._pending_tier_exchange_plan = plan

    def discard_staged_eviction(self) -> None:
        self._pending_eviction_generation = None
        self._pending_tier_exchange_plan = None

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
        for key in reversed(tuple(keys)):
            if key in self.blocks:
                self.blocks.move_to_end(key)

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        exact_plan = self._pending_tier_exchange_plan
        generation = self._pending_eviction_generation
        self._pending_tier_exchange_plan = None
        self._pending_eviction_generation = None
        if n == 0:
            return [] if exact_plan is None else None
        self.coordinator.update_cpu_pressure(
            len(self.blocks) / max(1, self.cache_capacity)
        )
        physical_window = tuple(
            islice(self.blocks.items(), CHAIN_SURVIVAL_CANDIDATE_WINDOW)
        )
        window_candidates = [
            (key, block)
            for key, block in physical_window
            if block.ref_cnt == 0 and key not in protected
        ]
        if exact_plan is not None:
            selected = list(exact_plan.victim_keys)
            candidate_keys = {key for key, _block in window_candidates}
            if (
                exact_plan.required_victims != n
                or len(set(selected)) != n
                or any(key not in candidate_keys for key in selected)
            ):
                return None
        else:
            chain_window = (
                self.coordinator.policy_mode == "chain"
                and len(window_candidates) >= n
            )
            candidates = window_candidates
            if not chain_window:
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
                return None
            reciprocal = None
            if self.coordinator.backing_mode == "deferred":
                native = candidates[:n]
                reciprocal = self.coordinator.select_reciprocal_victims(
                    (key for key, _block in native),
                    protected,
                    reason="normal_eviction",
                )
                if reciprocal is not None:
                    selected = list(reciprocal.victim_keys)
                else:
                    safe = [
                        candidate
                        for candidate in candidates
                        if self.coordinator.can_evict_without_backing(candidate[0])
                    ]
                    if len(safe) < n:
                        safe_keys = {key for key, _block in safe}
                        self.coordinator.request_urgent_backing(
                            key
                            for key, _block in candidates
                            if key not in safe_keys
                        )
                        return None
                    candidates = safe
            if reciprocal is None:
                selected = (
                    self.coordinator.rank_eviction_candidates(
                        candidates,
                        n,
                        generation,
                    )
                    if chain_window
                    else [key for key, _block in candidates[:n]]
                )
        if exact_plan is not None:
            reciprocal = None

        victims = [(key, self.blocks[key]) for key in selected]
        applied: list[OffloadKey] = []
        for key, _block in victims:
            del self.blocks[key]
            self.coordinator.record_eviction(key)
            applied.append(key)
        self.coordinator.close_eviction(selected, applied, generation)
        if reciprocal is not None:
            self.coordinator.complete_reciprocal_selection(reciprocal, applied)
        return victims

    def clear(self) -> None:
        self.discard_staged_eviction()
        self.blocks.clear()
        self.coordinator.reset()


__all__ = [
    "PolicySignals",
    "PolicySnapshot",
    "SAVERAdvisoryCachePolicy",
    "SAVERDecision",
    "SAVERPolicyCoordinator",
]
