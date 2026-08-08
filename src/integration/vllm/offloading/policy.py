"""Small scheduler-side policy adapter for LRU and chain replacement."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import islice
from typing import Any, Iterable, Sequence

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
    gpu_resident: bool = False
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ssd_backing_attempts: int = 0


@dataclass(frozen=True)
class _RecomputeProfile:
    total_cost_us: float
    token_count: int


@dataclass(frozen=True)
class _GPUAPCEvictionPlan:
    generation: int | None
    selected_keys: tuple[OffloadKey, ...]
    selected_groups: tuple[ChainSurvivalEvictionGroup, ...]
    selected_backing_classes: tuple[str, ...] = ()
    selected_logical_positions: tuple[int | None, ...] = ()
    request_id: str | None = None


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
        self.gpu_eviction_engine = (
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
        self._gpu_request_accesses: dict[
            str, OrderedDict[bytes, tuple[int, OffloadKey, bool]]
        ] = {}
        self._gpu_access_order: dict[str, list[bytes]] = {}
        self._gpu_completion_cursor: dict[str, int] = {}
        self._chain_generations: dict[str, int] = {}
        self._chain_generation_seq = 0
        self._current_chain_generation: int | None = None
        self._pending_eviction_generation: int | None = None
        self._urgent_backing: OrderedDict[OffloadKey, None] = OrderedDict()
        self._inflight_backing: set[OffloadKey] = set()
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
            self._current_chain_generation = generation
            self.eviction_engine.begin_chain(generation)
            assert self.gpu_eviction_engine is not None
            self.gpu_eviction_engine.begin_chain(generation)
        elif self.eviction_engine is not None:
            self._current_chain_generation = self._chain_generations.get(req_id)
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

    def stage_gpu_access(
        self,
        candidates: Sequence[tuple[int, OffloadKey]],
        req_id: str,
        *,
        reused: bool,
    ) -> None:
        self.begin_request(req_id)
        generation = self._chain_generations.get(req_id)
        if generation is None or self.gpu_eviction_engine is None:
            return
        accesses = self._gpu_request_accesses.setdefault(req_id, OrderedDict())
        order = self._gpu_access_order.setdefault(req_id, [])
        request_keys = self._request_keys.setdefault(req_id, set())
        for position, key in candidates:
            content = self.content_id(key)
            prior = accesses.get(content)
            if prior is None:
                self.gpu_eviction_engine.stage_access(
                    generation,
                    content,
                    int(position),
                    self.expected_kv_groups,
                )
                accesses[content] = (int(position), key, bool(reused))
                order.append(content)
            elif reused and not prior[2]:
                accesses[content] = (prior[0], prior[1], True)
            state = self._state(key)
            state.token_start = int(position) * self.block_tokens
            state.token_count = self.block_tokens
            state.logical_position_known = True
            state.request_positions.setdefault(req_id, int(position))
            state.active_requests.add(req_id)
            request_keys.add(key)

    def complete_gpu_access(self, req_id: str, completed_blocks: int) -> int:
        generation = self._chain_generations.get(req_id)
        if generation is None or self.gpu_eviction_engine is None:
            return 0
        accesses = self._gpu_request_accesses.get(req_id, {})
        order = self._gpu_access_order.get(req_id, ())
        cursor = self._gpu_completion_cursor.get(req_id, 0)
        completed_now = 0
        reused_now = 0
        recalled_now = 0
        while cursor < len(order):
            content = order[cursor]
            position, _key, reused = accesses[content]
            if position >= int(completed_blocks):
                break
            ghost_recalled = self.gpu_eviction_engine.complete_access(
                generation,
                content,
                reused=reused,
            )
            cursor += 1
            completed_now += 1
            reused_now += int(reused)
            recalled_now += int(ghost_recalled)
        self._gpu_completion_cursor[req_id] = cursor
        if completed_now and self.metrics is not None:
            self.metrics.record(
                "gpu_apc_access_completed",
                success=True,
                request_id=req_id,
                blocks=completed_now,
                reused_blocks=reused_now,
                ghost_recalled_blocks=recalled_now,
            )
        return completed_now

    def finish_gpu_request(self, req_id: str, *, commit_allowed: bool) -> bool:
        self._gpu_request_accesses.pop(req_id, None)
        self._gpu_access_order.pop(req_id, None)
        self._gpu_completion_cursor.pop(req_id, None)
        generation = self._chain_generations.get(req_id)
        if generation is None or self.gpu_eviction_engine is None:
            return False
        committed = self.gpu_eviction_engine.finish_chain(
            generation,
            commit_allowed=commit_allowed,
        )
        if self.metrics is not None:
            summary = self.gpu_eviction_engine.state_summary()
            self.metrics.record(
                "gpu_apc_request_terminal",
                success=True,
                request_id=req_id,
                commit_allowed=commit_allowed,
                committed=committed,
                actual_evicted_blocks=summary["ghost"][
                    "actual_evicted_physical_blocks"
                ],
                ghost_recall_count=summary["ghost"]["successful_recall_count"],
                takeover_active=summary["takeover"]["active"],
                takeover_decisions=summary["takeover"]["decision_count"],
            )
        return committed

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

    def finish_request(self, req_id: str) -> None:
        self._active_request_ids.discard(req_id)
        self._request_order.pop(req_id, None)
        for key in self._request_keys.pop(req_id, set()):
            state = self._states.get(key)
            if state is None:
                continue
            state.request_positions.pop(req_id, None)
            state.active_requests.discard(req_id)
            state.finished_owners += 1
        self._request_positions.pop(req_id, None)
        self._ready_keys.pop(req_id, None)
        self._ready_groups.pop(req_id, None)
        self._request_reused.pop(req_id, None)
        generation = self._chain_generations.pop(req_id, None)
        if generation is not None and self.eviction_engine is not None:
            self.eviction_engine.finish_chain(generation, commit_allowed=True)
            if self._current_chain_generation == generation:
                self._current_chain_generation = None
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
                assert self.gpu_eviction_engine is not None
                self.gpu_eviction_engine.abort_chain(generation)
                if self._current_chain_generation == generation:
                    self._current_chain_generation = None
                if self._pending_eviction_generation == generation:
                    self._pending_eviction_generation = None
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
            self._gpu_request_accesses.pop(req_id, None)
            self._gpu_access_order.pop(req_id, None)
            self._gpu_completion_cursor.pop(req_id, None)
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
            gpu_resident=state.gpu_resident,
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

    def decide_gpu_admission(
        self,
        keys: Iterable[OffloadKey],
        *,
        request_id: str | None,
    ) -> dict[OffloadKey, SAVERDecision]:
        del request_id
        return {
            key: SAVERDecision(
                action="keep",
                admit=True,
                target_tier=Tier.GPU,
                score=0.0,
                reason="gpu_complete_block",
            )
            for key in keys
        }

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
            if self.should_persist(key) and not self.backing_is_satisfied(key):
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

    def request_tier_exchange_backing(
        self, keys: Iterable[OffloadKey], *, req_id: str | None = None
    ) -> None:
        del req_id
        for key in keys:
            if self._state(key).cpu_resident:
                self._urgent_backing[key] = None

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

    def cpu_is_ready(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        if state is None or not state.cpu_resident:
            return False
        block = self._cpu_blocks.get(key)
        return block is None or block.is_ready

    def gpu_backing_class(self, keys: Sequence[OffloadKey]) -> str:
        if keys and all(self.cpu_is_ready(key) for key in keys):
            return "cpu_ready"
        if keys and all(
            (state := self._states.get(key)) is not None and state.ssd_resident
            for key in keys
        ):
            return "ssd_ready"
        return "unbacked"

    def gpu_candidate_backing_classes(
        self, candidates: Sequence[tuple[int, OffloadKey]]
    ) -> tuple[str, ...]:
        grouped: OrderedDict[bytes, list[tuple[int, OffloadKey, int]]] = (
            OrderedDict()
        )
        for handle, key in candidates[:CHAIN_SURVIVAL_CANDIDATE_WINDOW]:
            grouped.setdefault(self.content_id(key), []).append(
                (int(handle), key, int(get_offload_group_idx(key)))
            )
        classes: dict[int, str] = {}
        expected_groups = set(range(self.expected_kv_groups))
        for entries in grouped.values():
            keys = tuple(key for _handle, key, _group in entries)
            complete = (
                len(entries) == self.expected_kv_groups
                and {group for _handle, _key, group in entries}
                == expected_groups
            )
            backing_class = (
                self.gpu_backing_class(keys) if complete else "incomplete"
            )
            for handle, _key, _group in entries:
                classes[handle] = backing_class
        return tuple(
            classes.get(int(handle), "outside_window")
            for handle, _key in candidates
        )

    def logical_block_position(self, key: OffloadKey) -> int | None:
        state = self._states.get(key)
        if state is None or not state.logical_position_known:
            return None
        return state.token_start // self.block_tokens

    def mark_gpu_resident(self, key: OffloadKey, resident: bool) -> None:
        self._state(key).gpu_resident = bool(resident)

    def mark_ssd_pending(self, key: OffloadKey) -> None:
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
        else:
            state.ssd_backing_attempts += 1

    def mark_ssd_skipped(self, key: OffloadKey, *, reason: str) -> None:
        del reason
        state = self._state(key)
        self._inflight_backing.discard(key)
        state.ssd_resident = False
        state.ssd_backing_state = "failed"
        state.ssd_backing_attempts += 1

    def observe_ssd_resident(self, key: OffloadKey) -> None:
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
    ) -> list[OffloadKey]:
        if self.eviction_engine is None:
            return [key for key, _block in candidates[:n]]
        projected = self._chain_candidates(candidates)
        decision = self.eviction_engine.select_victims(
            projected,
            n,
            pressure=self._cpu_pressure,
            generation=self._current_chain_generation,
        )
        selected = list(decision.physical_keys)
        if decision.lru_fallback or len(selected) != n:
            return [key for key, _block in candidates[:n]]
        candidate_keys = {key for key, _block in candidates}
        if len(set(selected)) != n or any(key not in candidate_keys for key in selected):
            return [key for key, _block in candidates[:n]]
        return selected

    def select_gpu_eviction(
        self,
        candidates: Sequence[tuple[int, OffloadKey]],
        signals: PolicySignals,
    ) -> tuple[_GPUAPCEvictionPlan | None, tuple[int, ...], str]:
        if self.gpu_eviction_engine is None:
            return None, (), "gpu_apc_native_lru"
        generation = (
            self._chain_generations.get(signals.request_id)
            if signals.request_id is not None
            else None
        )
        if generation is None:
            return None, (), "gpu_apc_missing_request_owner_native_lru"

        grouped: OrderedDict[
            bytes, tuple[list[int], list[OffloadKey], list[int]]
        ] = OrderedDict()
        for handle, key in candidates[:CHAIN_SURVIVAL_CANDIDATE_WINDOW]:
            handles, keys, groups = grouped.setdefault(
                self.content_id(key), ([], [], [])
            )
            handles.append(int(handle))
            keys.append(key)
            groups.append(int(get_offload_group_idx(key)))

        projected = tuple(
            (
                ChainSurvivalCandidate(
                    content,
                    tuple(handles),
                    len(handles),
                    self.expected_kv_groups,
                    tuple(groups),
                ),
                tuple(keys),
                tuple(groups),
                self.gpu_backing_class(keys),
            )
            for content, (handles, keys, groups) in grouped.items()
        )
        complete = tuple(item for item in projected if item[0].complete)
        required = int(signals.required_units)
        if sum(item[0].release_units for item in complete) < required:
            return None, (), "gpu_apc_incomplete_group_window_native_lru"

        selected: list[
            tuple[
                ChainSurvivalCandidate,
                tuple[OffloadKey, ...],
                tuple[int, ...],
                str,
            ]
        ] = []
        ranking_reasons: list[str] = []
        remaining = required
        for backing_class in ("cpu_ready", "ssd_ready", "unbacked"):
            class_candidates = tuple(
                item for item in complete if item[3] == backing_class
            )
            if not class_candidates:
                continue
            available = sum(item[0].release_units for item in class_candidates)
            if available <= remaining:
                selected.extend(class_candidates)
                remaining -= available
                ranking_reasons.append(f"{backing_class}_all")
                if remaining == 0:
                    break
                continue

            decision = self.gpu_eviction_engine.select_victims(
                tuple(item[0] for item in class_candidates),
                remaining,
                pressure=signals.pressure,
                generation=generation,
            )
            if decision.lru_fallback:
                released = 0
                chosen = []
                for item in class_candidates:
                    chosen.append(item)
                    released += item[0].release_units
                    if released >= remaining:
                        break
                ranking_reasons.append(
                    f"{backing_class}_lru_{decision.reason}"
                )
            else:
                by_content = {
                    item[0].logical_content_id: item for item in class_candidates
                }
                chosen = [
                    by_content[content]
                    for content in decision.logical_content_ids
                ]
                released = sum(item[0].release_units for item in chosen)
                ranking_reasons.append(f"{backing_class}_chain")
            if released != remaining:
                return None, (), "gpu_apc_incomplete_group_selection_native_lru"
            selected.extend(chosen)
            remaining = 0
            break

        if remaining:
            return None, (), "gpu_apc_incomplete_group_selection_native_lru"

        selected_handles = tuple(
            int(handle)
            for candidate, _keys, _groups, _backing_class in selected
            for handle in candidate.physical_keys
        )
        if len(selected_handles) != required:
            return None, (), "gpu_apc_incomplete_selection"
        key_by_handle = {int(handle): key for handle, key in candidates}
        selected_keys = tuple(key_by_handle[handle] for handle in selected_handles)
        selected_groups = tuple(
            ChainSurvivalEvictionGroup(
                candidate.logical_content_id,
                keys,
                candidate.release_units,
                self.expected_kv_groups,
                groups,
            )
            for candidate, keys, groups, _backing_class in selected
        )
        selected_backing_classes = tuple(
            backing_class
            for candidate, _keys, _groups, backing_class in selected
            for _handle in candidate.physical_keys
        )
        return (
            _GPUAPCEvictionPlan(
                generation=generation,
                selected_keys=selected_keys,
                selected_groups=selected_groups,
                selected_backing_classes=selected_backing_classes,
                selected_logical_positions=tuple(
                    self.logical_block_position(key) for key in selected_keys
                ),
                request_id=signals.request_id,
            ),
            selected_handles,
            "gpu_apc_tiered_" + "_then_".join(ranking_reasons),
        )

    def close_gpu_eviction(
        self,
        plan: _GPUAPCEvictionPlan,
        applied: Sequence[OffloadKey],
    ) -> int:
        if self.gpu_eviction_engine is None:
            return 0
        applied_keys = tuple(applied)
        committed = self.gpu_eviction_engine.close_eviction_decision(
            plan.generation,
            plan.selected_groups,
            applied_keys,
            selected_physical_keys=plan.selected_keys,
        )
        for key in applied_keys:
            self.mark_gpu_resident(key, False)
        return committed

    def close_gpu_native_eviction(
        self,
        req_id: str,
        selected: Sequence[OffloadKey],
        applied: Sequence[OffloadKey],
    ) -> int:
        selected_keys = tuple(selected)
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
        return self.close_gpu_eviction(
            _GPUAPCEvictionPlan(
                self._chain_generations.get(req_id),
                selected_keys,
                groups,
                request_id=req_id,
            ),
            applied,
        )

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
        self, selected: Iterable[OffloadKey], applied: Iterable[OffloadKey]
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
            self._pending_eviction_generation,
            groups,
            applied_keys,
            selected_physical_keys=selected_keys,
        )
        self._pending_eviction_generation = None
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
        self._gpu_request_accesses.clear()
        self._gpu_access_order.clear()
        self._gpu_completion_cursor.clear()
        self._chain_generations.clear()
        self._urgent_backing.clear()
        self._inflight_backing.clear()
        self._recompute_profiles.clear()
        if self.eviction_engine is not None:
            self.eviction_engine.reset()
        if self.gpu_eviction_engine is not None:
            self.gpu_eviction_engine.reset()

    def emit_feature_summary(self) -> None:
        return


class SAVERGPUAPCHook:
    """Scheduler-side adapter for vLLM's bounded GPU APC hook."""

    def __init__(self, coordinator: SAVERPolicyCoordinator) -> None:
        self.coordinator = coordinator

    @staticmethod
    def _key(value: bytes) -> OffloadKey:
        return OffloadKey(bytes(value))

    def admit(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, bytes]],
    ) -> tuple[bool, ...]:
        started = time.perf_counter()
        positioned = tuple(
            (int(position), self._key(key)) for position, key in candidates
        )
        offload_keys = tuple(key for _position, key in positioned)
        self.coordinator.stage_gpu_access(positioned, request_id, reused=False)
        decisions = self.coordinator.decide_gpu_admission(
            offload_keys,
            request_id=request_id,
        )
        admitted = tuple(decisions[key].admit for key in offload_keys)
        if self.coordinator.metrics is not None:
            self.coordinator.metrics.record(
                "gpu_apc_admission_decision",
                success=True,
                latency_s=time.perf_counter() - started,
                blocks=len(offload_keys),
                admitted_blocks=sum(admitted),
                bypassed_blocks=len(admitted) - sum(admitted),
                request_id=request_id,
            )
        return admitted

    def close_admission(
        self,
        request_id: str,
        admitted: Sequence[bytes],
        bypassed: Sequence[bytes],
    ) -> None:
        del request_id
        for key in admitted:
            self.coordinator.mark_gpu_resident(self._key(key), True)
        for key in bypassed:
            self.coordinator.mark_gpu_resident(self._key(key), False)

    def stage_hits(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, bytes]],
    ) -> None:
        self.coordinator.stage_gpu_access(
            tuple((int(position), self._key(key)) for position, key in candidates),
            request_id,
            reused=True,
        )

    def complete_access(self, request_id: str, completed_blocks: int) -> None:
        self.coordinator.complete_gpu_access(request_id, int(completed_blocks))

    def select_victims(
        self,
        request_id: str,
        candidates: Sequence[tuple[int, bytes]],
        required: int,
    ) -> tuple[_GPUAPCEvictionPlan, tuple[int, ...]] | None:
        started = time.perf_counter()
        policy_candidates = tuple(
            (int(handle), self._key(key)) for handle, key in candidates
        )
        candidate_classes = self.coordinator.gpu_candidate_backing_classes(
            policy_candidates
        )
        plan, handles, reason = self.coordinator.select_gpu_eviction(
            policy_candidates,
            PolicySignals(Tier.GPU, 1.0, int(required), request_id),
        )
        if self.coordinator.metrics is not None:
            self.coordinator.metrics.record(
                "gpu_apc_victim_decision",
                success=True,
                latency_s=time.perf_counter() - started,
                blocks=len(policy_candidates),
                candidate_blocks=len(policy_candidates),
                selected_blocks=len(handles),
                required_blocks=int(required),
                lru_fallback=plan is None or "_lru_" in reason,
                reason=reason,
                request_id=request_id,
                cpu_ready_candidate_blocks=candidate_classes.count("cpu_ready"),
                ssd_ready_candidate_blocks=candidate_classes.count("ssd_ready"),
                unbacked_candidate_blocks=candidate_classes.count("unbacked"),
                incomplete_candidate_blocks=candidate_classes.count("incomplete"),
                cpu_ready_selected_blocks=(
                    0
                    if plan is None
                    else plan.selected_backing_classes.count("cpu_ready")
                ),
                ssd_ready_selected_blocks=(
                    0
                    if plan is None
                    else plan.selected_backing_classes.count("ssd_ready")
                ),
                unbacked_selected_blocks=(
                    0
                    if plan is None
                    else plan.selected_backing_classes.count("unbacked")
                ),
                selected_logical_positions=(
                    [] if plan is None else plan.selected_logical_positions
                ),
                position_basis="absolute_prefix_block_index",
            )
        if plan is None:
            return None
        return plan, handles

    def close_native_victims(
        self,
        request_id: str,
        selected: Sequence[bytes],
        applied: Sequence[bytes],
    ) -> None:
        selected_keys = tuple(self._key(key) for key in selected)
        applied_keys = tuple(self._key(key) for key in applied)
        committed = self.coordinator.close_gpu_native_eviction(
            request_id,
            selected_keys,
            applied_keys,
        )
        if self.coordinator.metrics is not None:
            self.coordinator.metrics.record(
                "gpu_apc_native_victim_applied",
                success=selected_keys == applied_keys,
                blocks=len(applied_keys),
                selected_blocks=len(selected_keys),
                applied_blocks=len(applied_keys),
                committed_groups=committed,
                request_id=request_id,
            )

    def finish_request(self, request_id: str, *, commit_allowed: bool) -> None:
        self.coordinator.finish_gpu_request(
            request_id,
            commit_allowed=commit_allowed,
        )

    def close_victims(
        self,
        token: object,
        applied: Sequence[bytes],
    ) -> None:
        plan: _GPUAPCEvictionPlan = token  # type: ignore[assignment]
        applied_keys = tuple(self._key(key) for key in applied)
        committed = self.coordinator.close_gpu_eviction(plan, applied_keys)
        backing_by_key = dict(
            zip(plan.selected_keys, plan.selected_backing_classes)
        )
        applied_classes = tuple(
            backing_by_key.get(key, "unbacked") for key in applied_keys
        )
        cpu_ready = applied_classes.count("cpu_ready")
        ssd_ready = applied_classes.count("ssd_ready")
        unbacked = applied_classes.count("unbacked")
        if self.coordinator.metrics is not None:
            self.coordinator.metrics.record(
                "gpu_apc_victim_applied",
                success=tuple(applied_keys) == plan.selected_keys,
                blocks=len(applied_keys),
                selected_blocks=len(plan.selected_keys),
                applied_blocks=len(applied_keys),
                demoted_blocks=cpu_ready + ssd_ready,
                dropped_blocks=unbacked,
                cpu_ready_blocks=cpu_ready,
                ssd_ready_blocks=ssd_ready,
                unbacked_blocks=unbacked,
                committed_groups=committed,
                request_id=plan.request_id,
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
        self._pending_tier_exchange_plan: TierExchangePlan | None = None

    def stage_tier_exchange_plan_once(self, plan: TierExchangePlan) -> None:
        self._pending_tier_exchange_plan = plan

    def discard_tier_exchange_plan(self) -> None:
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
        self._pending_tier_exchange_plan = None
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
            if self.coordinator.backing_mode == "deferred":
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
            selected = (
                self.coordinator.rank_eviction_candidates(candidates, n)
                if chain_window
                else [key for key, _block in candidates[:n]]
            )

        self.coordinator._pending_eviction_generation = (
            self.coordinator._current_chain_generation
        )
        victims = [(key, self.blocks[key]) for key in selected]
        applied: list[OffloadKey] = []
        for key, _block in victims:
            del self.blocks[key]
            self.coordinator.record_eviction(key)
            applied.append(key)
        self.coordinator.close_eviction(selected, applied)
        return victims

    def clear(self) -> None:
        self._pending_tier_exchange_plan = None
        self.blocks.clear()
        self.coordinator.reset()


__all__ = [
    "PolicySignals",
    "PolicySnapshot",
    "SAVERAdvisoryCachePolicy",
    "SAVERDecision",
    "SAVERGPUAPCHook",
    "SAVERPolicyCoordinator",
]
