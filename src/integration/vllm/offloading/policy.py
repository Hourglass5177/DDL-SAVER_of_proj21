"""Scheduler-owned policy coordination for SAVER offloading."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field, fields as dataclass_fields, replace
from itertools import islice
from typing import Any, Iterable

from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.engine.tier_joint import TierJointPlan
from src.saver.engine.tier_exchange import TierExchangePlan
from src.saver.runtime.admission import (
    AdmissionDecision,
    AdmissionSignals,
    SAVERAdmissionPolicy,
)
from src.saver.runtime.policy_engine import (
    PolicySignals,
    SAVERDecision,
    SAVERPolicyEngine,
)
from src.saver.scoring.features import (
    SAVER_DIMS,
    TOKEN_BODY_BOUNDARY,
    TOKEN_PREFIX_BOUNDARY,
)
from src.saver.scoring.pace_learner import (
    PACE_COMPILED_STATE_CONTRACT,
    PACE_MISS_EWMA_ALPHA,
    PACE_POLICY_ID,
    PACE_PREFIX_BREAK_TRACKER_CAP,
    PACE_PREFIX_BREAK_UNKNOWN,
    PrefixBreakOutcomeTracker,
    pace_effective_pressure,
)
from src.saver.storage.base import Tier


@dataclass
class _SignalState:
    token_start: int = 0
    token_count: int = 0
    position_known: bool = False
    access_count: int = 0
    reuse_count: int = 0
    last_access_step: int = 0
    dependent_count: int = 0
    request_positions: dict[str, int] = field(default_factory=dict)
    active_requests: set[str] = field(default_factory=set)
    finished_owners: int = 0
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ssd_backing_attempts: int = 0
    last_action: str = ""
    last_action_success: bool | None = None


@dataclass(frozen=True)
class _RecomputeProfile:
    total_cost_us: float
    token_count: int
    source: str


@dataclass
class _StickyStoreDecision:
    decision: SAVERDecision
    request_seen_count: int
    reuse_count: int
    upgrade_count: int = 0


_MAX_STORE_FRONTIER_TOKENS = sys.maxsize
_GHOST_CLOCK_MODES = frozenset({"scheduler", "local_access"})
_NATIVE_EVICTION_DECISION_SCHEMA_VERSION = "saver.native-eviction-decision.v1"
_NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION = "saver.native-reference-snapshot.v1"


def _validate_ghost_clock_config(
    ghost_clock_mode: Any,
    *,
    policy_mode: Any,
    metrics_mode: Any,
    ghost_clock_ab: Any,
) -> str:
    """Validate the isolated ghost-clock A/B selector.

    ``local_access`` intentionally recreates the engine-local clock that
    existed before scheduler-step propagation.  It is diagnostic-only and
    needs an explicit runner acknowledgement so it cannot silently alter the
    online policy path.
    """
    mode = str(ghost_clock_mode).lower()
    if mode not in _GHOST_CLOCK_MODES:
        raise ValueError("ghost_clock_mode must be scheduler or local_access")
    if not isinstance(ghost_clock_ab, bool):
        raise ValueError("ghost_clock_ab must be boolean")
    if ghost_clock_ab and not (
        str(policy_mode).lower() == "saver"
        and str(metrics_mode).lower() == "diagnostic"
    ):
        raise ValueError(
            "ghost_clock_ab requires policy_mode=saver and "
            "metrics_mode=diagnostic"
        )
    if mode == "local_access" and not ghost_clock_ab:
        raise ValueError(
            "ghost_clock_mode=local_access requires ghost_clock_ab=true"
        )
    return mode


def _store_frontier_limit_tokens(
    base_tokens: int,
    owner_count: int,
    growth_factor: int,
) -> int:
    """Return a bounded canonical-owner store frontier.

    ``growth_factor=1`` deliberately retains the former linear compatibility
    rule.  Larger factors use ``base * factor ** (owner - 1)`` so the first
    canonical owner gets the probation window itself.  Saturation avoids a
    huge owner count turning a policy decision into an unbounded integer
    allocation or an expensive exponentiation.
    """
    base = max(1, min(_MAX_STORE_FRONTIER_TOKENS, int(base_tokens)))
    owners = max(1, int(owner_count))
    factor = int(growth_factor)
    if factor < 1:
        raise ValueError("store_frontier_growth_factor must be positive")
    if factor == 1:
        if owners > _MAX_STORE_FRONTIER_TOKENS // base:
            return _MAX_STORE_FRONTIER_TOKENS
        return base * owners

    # Saturating exponentiation by squaring keeps even corrupted or unusually
    # large owner counts bounded without relying on floating-point estimates.
    limit = base
    multiplier = factor
    exponent = owners - 1
    while exponent:
        if exponent & 1:
            if limit > _MAX_STORE_FRONTIER_TOKENS // multiplier:
                return _MAX_STORE_FRONTIER_TOKENS
            limit *= multiplier
        exponent >>= 1
        if exponent:
            if multiplier > _MAX_STORE_FRONTIER_TOKENS // multiplier:
                multiplier = _MAX_STORE_FRONTIER_TOKENS
            else:
                multiplier *= multiplier
    return limit


class _CanonicalOwnerFrontierAdmissionPolicy(SAVERAdmissionPolicy):
    """Default admission gate sharing the coordinator's frontier formula."""

    def __init__(
        self,
        *,
        store_probation_tokens: int | None,
        store_frontier_growth_factor: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._store_probation_tokens = store_probation_tokens
        self._store_frontier_growth_factor = store_frontier_growth_factor

    def decide_store(self, signals: AdmissionSignals) -> AdmissionDecision:
        if signals.token_count < self.min_store_tokens:
            return super().decide_store(signals)
        if self._store_probation_tokens is not None:
            store_limit = _store_frontier_limit_tokens(
                self._store_probation_tokens,
                signals.request_seen_count,
                self._store_frontier_growth_factor,
            )
            if signals.token_start >= store_limit:
                return AdmissionDecision(
                    False,
                    None,
                    (
                        "first_request_probation_limit"
                        if signals.request_seen_count <= 1
                        else "prefix_observation_budget"
                    ),
                )
        return super().decide_store(signals)


class SAVERPolicyCoordinator:
    """Single scheduler-side owner of signals, decisions and feedback."""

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
        diagnostic_force_ssd_backing: bool = False,
        max_entries: int = 64_000,
        engine: SAVERPolicyEngine | None = None,
        policy_mode: str = "saver",
        metrics_mode: str = "summary",
        ghost_clock_mode: str = "scheduler",
        ghost_clock_ab: bool = False,
    ) -> None:
        self.block_tokens = max(1, int(block_tokens))
        self.metrics = metrics
        self.ssd_enabled = bool(ssd_enabled)
        self.backing_mode = str(backing_mode).lower()
        if self.backing_mode not in {"eager", "deferred"}:
            raise ValueError("backing_mode must be eager or deferred")
        self.backing_retry_limit = max(1, int(backing_retry_limit))
        self.store_admission_mode = str(store_admission_mode).lower()
        if self.store_admission_mode not in {"adaptive", "all"}:
            raise ValueError("store_admission_mode must be adaptive or all")
        if not isinstance(diagnostic_force_ssd_backing, bool):
            raise ValueError("diagnostic_force_ssd_backing must be boolean")
        self.diagnostic_force_ssd_backing = diagnostic_force_ssd_backing
        if self.diagnostic_force_ssd_backing and not (
            self.ssd_enabled
            and self.backing_mode == "eager"
            and self.store_admission_mode == "all"
        ):
            raise ValueError(
                "diagnostic_force_ssd_backing requires SSD, eager backing, "
                "and all admission"
            )
        self.store_probation_tokens = max(
            self.block_tokens,
            int(store_probation_tokens or self.block_tokens * 16),
        )
        if store_frontier_growth_factor is None:
            # Persistence is owned by the spec, which passes the run-path
            # geometric default explicitly.  Keep direct coordinator callers
            # on the established linear behavior when that context is absent.
            store_frontier_growth_factor = 1
        if isinstance(store_frontier_growth_factor, bool):
            raise ValueError("store_frontier_growth_factor must be positive")
        self.store_frontier_growth_factor = int(store_frontier_growth_factor)
        if self.store_frontier_growth_factor < 1:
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
        self.expected_kv_groups = max(1, int(expected_kv_groups))
        self.max_entries = max(1, int(max_entries))
        self.policy_mode = str(policy_mode).lower()
        if self.policy_mode == "ghost-pace":
            self.policy_mode = "pace"
        if self.policy_mode not in {"saver", "pace", "chain", "lru", "arc"}:
            raise ValueError(
                "policy_mode must be saver, pace, chain, lru, or arc"
            )
        self.metrics_mode = str(metrics_mode).lower()
        self.ghost_clock_mode = _validate_ghost_clock_config(
            ghost_clock_mode,
            policy_mode=self.policy_mode,
            metrics_mode=self.metrics_mode,
            ghost_clock_ab=ghost_clock_ab,
        )
        self.ghost_clock_ab = ghost_clock_ab
        self.learning_enabled = self.policy_mode in {"saver", "pace"}
        admission = _CanonicalOwnerFrontierAdmissionPolicy(
            min_store_tokens=self.block_tokens,
            min_ssd_saved_tokens=self.block_tokens,
            store_probation_tokens=(
                self.store_probation_tokens
                if self.store_admission_mode == "adaptive"
                else None
            ),
            store_frontier_growth_factor=self.store_frontier_growth_factor,
            pressure_demote_store=self.store_admission_mode != "adaptive",
        )
        self._uses_default_engine = engine is None
        self.engine = engine or SAVERPolicyEngine(admission)
        if self.policy_mode == "pace":
            self.eviction_engine = PACEEvictionEngine()
        elif self.policy_mode == "chain":
            self.eviction_engine = EvidenceGatedChainSurvivalEngine()
        elif self.policy_mode == "saver":
            self.eviction_engine = SAVEREvictionEngine(
                exploration_rate=0.0,
                shared_state=False,
            )
        else:
            self.eviction_engine = None
        self._states: OrderedDict[OffloadKey, _SignalState] = OrderedDict()
        self._keys_by_text: dict[str, OffloadKey] = {}
        self._keys_by_content: dict[bytes, set[OffloadKey]] = {}
        self._request_keys: dict[str, set[OffloadKey]] = {}
        self._active_request_ids: set[str] = set()
        self._lookup_order: dict[str, list[bytes]] = {}
        self._request_positions: dict[str, dict[bytes, int]] = {}
        self._ready_accesses: dict[str, set[OffloadKey]] = {}
        self._pace_ready_feedback_contents: dict[str, set[bytes]] = {}
        self._pace_ready_group_observations: dict[
            str, dict[bytes, set[int]]
        ] = {}
        self._store_decisions: OrderedDict[bytes, _StickyStoreDecision] = OrderedDict()
        self._eviction_meta: dict[OffloadKey, dict[str, Any]] = {}
        self._eviction_decision_ids: dict[OffloadKey, str] = {}
        self._diagnostic_last_request_bindings: dict[
            OffloadKey, tuple[str, int]
        ] = {}
        self._pending_eviction_diagnostic: dict[str, Any] | None = None
        self._eviction_decision_seq = 0
        self._urgent_backing: OrderedDict[OffloadKey, None] = OrderedDict()
        self._backed_cpu_keys: set[OffloadKey] = set()
        self._inflight_cpu_backing_keys: set[OffloadKey] = set()
        self._step = 0
        self._cpu_pressure: float | None = None
        self._pace_recent_miss_pressure: float | None = None
        self._pace_pressure_samples = 0
        self._pace_cpu_group_observations: dict[
            str, dict[bytes, set[OffloadKey]]
        ] = {}
        self._pace_cpu_sampled_contents: dict[str, set[bytes]] = {}
        self._pace_incomplete_pressure_observations = 0
        self._pace_prefix_break_tracker = PrefixBreakOutcomeTracker()
        self._pace_prefix_break_generations: OrderedDict[str, int] = (
            OrderedDict()
        )
        self._chain_generations: OrderedDict[str, int] = OrderedDict()
        self._chain_generation_seq = 0
        self._chain_current_generation: int | None = None
        self._pending_chain_eviction_generation: int | None = None
        self._ssd_pressure: float | None = None
        self._pending_ssd_jobs: int | None = None
        self._pending_ssd_read_jobs: int | None = None
        self._pending_ssd_write_jobs: int | None = None
        self._pending_ssd_write_bytes: int | None = None
        self._max_pending_ssd_write_jobs: int | None = None
        self._max_pending_ssd_write_bytes: int | None = None
        self._ssd_store_cost_us: float | None = None
        self._ssd_load_cost_us: float | None = None
        self._recompute_profiles: dict[str, _RecomputeProfile] = {}
        self._finished_requests = 0
        self._feature_stats: dict[str, dict[str, float]] = {}

    @staticmethod
    def key_text(key: OffloadKey) -> str:
        return (
            f"{get_offload_block_hash(key).hex()}:"
            f"g{int(get_offload_group_idx(key))}"
        )

    @staticmethod
    def content_id(key: OffloadKey) -> bytes:
        return bytes(get_offload_block_hash(key))

    def _state(self, key: OffloadKey) -> _SignalState:
        state = self._states.get(key)
        if state is None:
            state = _SignalState(
                token_count=self.block_tokens,
                last_access_step=self._step,
                ssd_backing_state=("not_requested" if self.ssd_enabled else "unavailable"),
            )
            self._states[key] = state
            self._keys_by_text[self.key_text(key)] = key
            self._keys_by_content.setdefault(self.content_id(key), set()).add(key)
            self._trim_states(protected=key)
        else:
            self._states.move_to_end(key)
        return state

    def _observed_dependent_count(self, state: _SignalState) -> int:
        """Return the exact prefix frontier visible at the current step."""

        active_dependencies = [
            len(self._lookup_order.get(req_id, ())) - position - 1
            for req_id, position in state.request_positions.items()
        ]
        return (
            max(state.dependent_count, *active_dependencies)
            if active_dependencies
            else state.dependent_count
        )

    def _trim_states(self, *, protected: OffloadKey | None = None) -> None:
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
                break
            self._states.pop(victim, None)
            self._diagnostic_last_request_bindings.pop(victim, None)
            self._backed_cpu_keys.discard(victim)
            self._inflight_cpu_backing_keys.discard(victim)
            self._keys_by_text.pop(self.key_text(victim), None)
            content_id = self.content_id(victim)
            content_keys = self._keys_by_content.get(content_id)
            if content_keys is not None:
                content_keys.discard(victim)
            if not content_keys:
                self._keys_by_content.pop(content_id, None)
                self._store_decisions.pop(content_id, None)

    def observe_request(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int | None = None,
    ) -> None:
        self.begin_request(req_id)
        if self.policy_mode == "chain":
            self._chain_current_generation = self._chain_generations.get(req_id)
        tokens = max(1, int(block_tokens or self.block_tokens))
        self._observe_request_order(keys, req_id, tokens)

    def observe_lookup(self, key: OffloadKey, req_id: str) -> None:
        self.begin_request(req_id)
        if self.policy_mode == "chain":
            self._chain_current_generation = self._chain_generations.get(req_id)
        self._observe_request_order([key], req_id, self.block_tokens)
        if self.policy_mode == "pace":
            state = self._state(key)
            content_id = self.content_id(key)
            if req_id in self._pace_prefix_break_generations:
                self._pace_prefix_break_generations.move_to_end(req_id)
            self._observe_pace_cpu_group(
                req_id,
                content_id,
                key,
                cpu_resident=state.cpu_resident,
            )
            self._pace_prefix_break_tracker.observe_group_result(
                req_id,
                content_id,
                generation=self._pace_prefix_break_generations.get(req_id, -1),
                logical_position=self._request_positions[req_id][content_id],
                group_index=int(get_offload_group_idx(key)),
                expected_groups=self.expected_kv_groups,
                missed=not state.cpu_resident,
            )

    def begin_request(self, req_id: str) -> bool:
        """Account for ownership before a block exists and report creation."""
        created = req_id not in self._active_request_ids
        self._active_request_ids.add(req_id)
        if created and self.policy_mode == "pace":
            self._pace_prefix_break_generations[req_id] = (
                self._pace_prefix_break_tracker.start(req_id)
            )
            while (
                len(self._pace_prefix_break_generations)
                > PACE_PREFIX_BREAK_TRACKER_CAP
            ):
                _old_request, old_generation = (
                    self._pace_prefix_break_generations.popitem(last=False)
                )
                if isinstance(self.eviction_engine, PACEEvictionEngine):
                    self.eviction_engine.abort_feedback_chain(
                        old_generation, "generation_map_capacity_eviction"
                    )
            if isinstance(self.eviction_engine, PACEEvictionEngine):
                for aborted_generation, reason in (
                    self._pace_prefix_break_tracker.drain_aborted_generations()
                ):
                    self.eviction_engine.abort_feedback_chain(
                        aborted_generation, reason
                    )
        elif created and self.policy_mode == "chain":
            assert isinstance(
                self.eviction_engine, EvidenceGatedChainSurvivalEngine
            )
            self._chain_generation_seq += 1
            generation = self._chain_generation_seq
            self._chain_generations[req_id] = generation
            self._chain_current_generation = generation
            self.eviction_engine.begin_chain(generation)
        elif self.policy_mode == "chain":
            self._chain_current_generation = self._chain_generations.get(req_id)
        return created

    def has_recompute_profile(self, req_id: str) -> bool:
        """Return whether request startup inherited an existing cost profile."""
        return req_id in self._recompute_profiles

    def bind_tier_joint_eviction_decision(self, req_id: str) -> int | None:
        """Bind an exact TierJoint application to the active request chain."""

        if not isinstance(
            self.eviction_engine, EvidenceGatedChainSurvivalEngine
        ):
            return None
        generation = self._chain_generations.get(req_id)
        if generation is None or self._pending_chain_eviction_generation is not None:
            return None
        self._pending_chain_eviction_generation = generation
        return generation

    def abort_tier_joint_eviction_decision(self, generation: int) -> None:
        """Prevent a failed exact application from publishing chain evidence."""

        if self._pending_chain_eviction_generation == generation:
            self._pending_chain_eviction_generation = None
        if isinstance(
            self.eviction_engine, EvidenceGatedChainSurvivalEngine
        ):
            self.eviction_engine.abort_chain(generation)

    def rollback_request_start(
        self,
        req_id: str,
        *,
        created: bool,
        profile_existed: bool = True,
    ) -> None:
        """Undo an interrupted manager callback without removing prior state."""
        if created:
            self._active_request_ids.discard(req_id)
            self._pace_cpu_group_observations.pop(req_id, None)
            self._pace_cpu_sampled_contents.pop(req_id, None)
            self._pace_ready_feedback_contents.pop(req_id, None)
            self._pace_ready_group_observations.pop(req_id, None)
            generation = self._pace_prefix_break_generations.pop(req_id, None)
            if generation is not None:
                self._pace_prefix_break_tracker.finish(
                    req_id, generation=generation, rollback=True
                )
                if isinstance(self.eviction_engine, PACEEvictionEngine):
                    self.eviction_engine.abort_feedback_chain(
                        generation, "request_start_rollback"
                    )
                    for aborted_generation, reason in (
                        self._pace_prefix_break_tracker.drain_aborted_generations()
                    ):
                        self.eviction_engine.abort_feedback_chain(
                            aborted_generation, reason
                        )
            chain_generation = self._chain_generations.pop(req_id, None)
            if chain_generation is not None and isinstance(
                self.eviction_engine, EvidenceGatedChainSurvivalEngine
            ):
                self.eviction_engine.abort_chain(chain_generation)
                if self._chain_current_generation == chain_generation:
                    self._chain_current_generation = None
        if not profile_existed:
            self._recompute_profiles.pop(req_id, None)

    def observe_recompute_profile(
        self,
        req_id: str,
        params: dict[str, Any] | None,
    ) -> None:
        """Accept a measured cold-prefill cost carried by the request.

        The benchmark/client owns calibration. The scheduler only accepts a
        finite positive duration paired with the token count measured by the
        same cold request, then scales it to the physically reusable prefix.
        """
        if req_id in self._recompute_profiles or not params:
            return
        raw_cost = params.get("saver_recompute_cost_us")
        raw_tokens = params.get("saver_recompute_tokens")
        if raw_cost is None and raw_tokens is None:
            return
        valid_cost = (
            isinstance(raw_cost, (int, float))
            and not isinstance(raw_cost, bool)
            and math.isfinite(float(raw_cost))
            and float(raw_cost) > 0.0
        )
        valid_tokens = (
            isinstance(raw_tokens, int)
            and not isinstance(raw_tokens, bool)
            and raw_tokens > 0
        )
        if not valid_cost or not valid_tokens:
            self._record(
                "recompute_profile_rejected",
                success=False,
                request_id=req_id,
                reason="invalid_cost_or_token_count",
            )
            return
        source = str(params.get("saver_recompute_source") or "request")[:96]
        profile = _RecomputeProfile(float(raw_cost), int(raw_tokens), source)
        self._recompute_profiles[req_id] = profile
        self._record(
            "recompute_profile_observed",
            success=True,
            request_id=req_id,
            total_cost_us=profile.total_cost_us,
            token_count=profile.token_count,
            source=profile.source,
        )

    def estimate_recompute_cost_us(
        self,
        req_id: str,
        saved_tokens: int,
    ) -> float | None:
        profile = self._recompute_profiles.get(req_id)
        if profile is None or saved_tokens <= 0:
            return None
        return profile.total_cost_us * min(saved_tokens, profile.token_count) / max(
            1, profile.token_count
        )

    def estimate_load_cost_us(self, block_count: int) -> float | None:
        if self._ssd_load_cost_us is None or block_count <= 0:
            return None
        return self._ssd_load_cost_us * block_count

    def estimate_store_cost_us(self, block_count: int) -> float | None:
        if self._ssd_store_cost_us is None or block_count <= 0:
            return None
        return self._ssd_store_cost_us * block_count

    def _observe_request_order(
        self,
        keys: Iterable[OffloadKey],
        req_id: str,
        block_tokens: int,
    ) -> None:
        order = self._lookup_order.setdefault(req_id, [])
        positions = self._request_positions.setdefault(req_id, {})
        request_keys = self._request_keys.setdefault(req_id, set())
        for key in keys:
            content_id = self.content_id(key)
            position = positions.get(content_id)
            if position is None:
                position = len(order)
                order.append(content_id)
                positions[content_id] = position
                if self.policy_mode == "chain":
                    generation = self._chain_generations.get(req_id)
                    if generation is not None:
                        assert isinstance(
                            self.eviction_engine,
                            EvidenceGatedChainSurvivalEngine,
                        )
                        self.eviction_engine.stage_access(
                            generation,
                            content_id,
                            position,
                            self.expected_kv_groups,
                        )
            state = self._state(key)
            if not state.position_known:
                state.token_start = position * block_tokens
                state.position_known = True
            state.token_count = block_tokens
            state.request_positions.setdefault(req_id, position)
            if self.metrics_mode == "diagnostic":
                self._diagnostic_last_request_bindings[key] = (
                    req_id,
                    position,
                )
            state.active_requests.add(req_id)
            request_keys.add(key)

    def record_ready(self, key: OffloadKey, req_id: str) -> None:
        if self.policy_mode == "chain":
            self.begin_request(req_id)
            self._chain_current_generation = self._chain_generations.get(req_id)
            self._observe_request_order([key], req_id, self.block_tokens)
        ready = self._ready_accesses.setdefault(req_id, set())
        if key in ready:
            return
        ready.add(key)
        state = self._state(key)
        self._record_access(
            key, state, reused=state.access_count > 0, request_id=req_id
        )

    def touch(self, keys: Iterable[OffloadKey], req_id: str | None = None) -> None:
        self._step += 1
        key_list = list(keys)
        if self.policy_mode == "chain" and req_id is not None:
            self.begin_request(req_id)
            self._chain_current_generation = self._chain_generations.get(req_id)
            # GPU-local APC hits reach touch without an external lookup.  They
            # still belong to the same staged request chain as CPU/SSD loads.
            self._observe_request_order(key_list, req_id, self.block_tokens)
        ready = self._ready_accesses.setdefault(req_id, set()) if req_id else None
        for key in key_list:
            if ready is not None:
                if key in ready:
                    continue
                ready.add(key)
            state = self._state(key)
            self._record_access(
                key, state, reused=state.access_count > 0, request_id=req_id
            )

    def _record_access(
        self,
        key: OffloadKey,
        state: _SignalState,
        *,
        reused: bool,
        request_id: str | None = None,
    ) -> None:
        if self.policy_mode == "chain":
            state.access_count += 1
            state.last_access_step = self._step
            feedback_ready = self._pace_logical_ready_for_feedback(
                key, request_id
            )
            ghost_recalled = False
            if feedback_ready and request_id is not None:
                generation = self._chain_generations.get(request_id)
                if generation is not None:
                    assert isinstance(
                        self.eviction_engine,
                        EvidenceGatedChainSurvivalEngine,
                    )
                    ghost_recalled = self.eviction_engine.complete_access(
                        generation,
                        self.content_id(key),
                        reused=reused,
                    )
            state.reuse_count += int(reused or ghost_recalled)
            self._record(
                "policy_feedback",
                key_id=self.key_text(key),
                policy_mode=self.policy_mode,
                feedback=(
                    "ghost_hit"
                    if ghost_recalled
                    else ("reuse" if reused else "access")
                ),
                success=True,
                request_id=request_id,
                logical_feedback_ready=feedback_ready,
                ghost_feedback_scope="logical_content_chain",
                logical_content_id=self.content_id(key).hex(),
            )
            return
        if not self.learning_enabled:
            state.access_count += 1
            state.last_access_step = self._step
            state.reuse_count += int(reused)
            return
        assert self.eviction_engine is not None
        pace_engine = isinstance(self.eviction_engine, PACEEvictionEngine)
        feedback_key: Any = self.content_id(key) if pace_engine else key
        feedback_ready = (
            self._pace_logical_ready_for_feedback(key, request_id)
            if pace_engine
            else True
        )
        might_be_ghost = bool(
            feedback_ready
            and feedback_key in self.eviction_engine.ghosts.evicted_registry
        )
        before = (
            self._weight_snapshot()
            if might_be_ghost and not pace_engine
            else None
        )
        state.access_count += 1
        state.last_access_step = self._step
        ghost_hit = False
        prefix_break_recall = PACE_PREFIX_BREAK_UNKNOWN
        access_role = "unknown"
        if feedback_ready:
            if pace_engine and request_id is not None:
                chain_generation = self._pace_prefix_break_generations.get(
                    request_id
                )
                completed_result = (
                    self._pace_prefix_break_tracker.consume_result(
                        request_id,
                        self.content_id(key),
                        generation=(
                            chain_generation
                            if chain_generation is not None
                            else -1
                        ),
                    )
                )
                prefix_break_recall = completed_result.prefix_break_recall
                access_role = completed_result.access_role
                if chain_generation is not None:
                    request_position = self._request_positions.get(
                        request_id, {}
                    ).get(self.content_id(key))
                    token_start = (
                        state.token_start
                        if request_position is None
                        else request_position * self.block_tokens
                    )
                    self.eviction_engine.stage_access_role(
                        feedback_key,
                        token_start=token_start,
                        access_role=access_role,
                        observation_step=self._step,
                        chain_generation=chain_generation,
                    )
            feedback_metadata = (
                {
                    "prefix_break_recall": prefix_break_recall,
                    "pace_chain_generation": (
                        self._pace_prefix_break_generations.get(
                            request_id, -1
                        )
                    ),
                }
                if pace_engine
                else self._meta(state)
            )
            if pace_engine:
                self.eviction_engine.observe_pressure(self._pace_pressure())
            if self.ghost_clock_mode == "local_access":
                ghost_hit = self.eviction_engine.on_access(
                    feedback_key, feedback_metadata
                )
            else:
                ghost_hit = self.eviction_engine.on_access(
                    feedback_key,
                    feedback_metadata,
                    current_step=self._step,
                )
        raw_ghost_feedback_weight = (
            self.eviction_engine.ghosts.last_feedback_weight
            if ghost_hit
            else 0.0
        )
        prefix_break_feedback_scale = (
            self.eviction_engine.ghosts.last_feedback_scale
            if ghost_hit and pace_engine
            else None
        )
        ghost_feedback_weight = (
            0.0
            if pace_engine and prefix_break_feedback_scale is None
            else (
                float(prefix_break_feedback_scale)
                if pace_engine
                else raw_ghost_feedback_weight
            )
        )
        effective_reuse = reused or ghost_hit
        state.reuse_count += int(effective_reuse)
        self.engine.record_feedback(
            self.key_text(key),
            # PACE Ghost feedback is a separate selected-blame learner.  Keep
            # the pre-existing generic reuse observation, but do not turn an
            # unknown Prefix-Break class into a generic Ghost/reuse update.
            reused=reused if pace_engine else effective_reuse,
            ghost_hit=(
                ghost_hit
                if not pace_engine
                else prefix_break_feedback_scale is not None
            ),
            ghost_feedback_weight=ghost_feedback_weight,
        )
        after = (
            self._weight_snapshot()
            if ghost_hit and not pace_engine
            else None
        )
        feedback_fields: dict[str, Any] = {
            "key_id": self.key_text(key),
            "policy_mode": self.policy_mode,
            "feedback": (
                "ghost_hit"
                if ghost_hit
                else ("reuse" if effective_reuse else "access")
            ),
            "success": True,
            "ghost_feedback_weight": ghost_feedback_weight,
        }
        if request_id:
            feedback_fields["request_id"] = request_id
        if pace_engine:
            feedback_fields["ghost_feedback_scope"] = "logical_content"
            feedback_fields["logical_feedback_ready"] = feedback_ready
            feedback_fields["logical_content_id"] = self.content_id(key).hex()
            feedback_fields["prefix_break_recall"] = prefix_break_recall
            feedback_fields["pace_access_role"] = access_role
            feedback_fields["prefix_break_feedback_scale"] = (
                prefix_break_feedback_scale
            )
        self._record("policy_feedback", **feedback_fields)
        if ghost_hit and not pace_engine and before != after:
            weight_fields: dict[str, Any] = {
                "key_id": self.key_text(key),
                "policy_mode": self.policy_mode,
                "old_weights": before,
                "new_weights": after,
            }
            if request_id:
                weight_fields["request_id"] = request_id
            if pace_engine:
                weight_fields["ghost_feedback_scope"] = "logical_content"
                weight_fields["logical_content_id"] = self.content_id(key).hex()
            self._record("policy_weight_update", **weight_fields)

    def _pace_logical_ready_for_feedback(
        self,
        key: OffloadKey,
        request_id: str | None,
    ) -> bool:
        """Return true once one request has all physical groups genuinely ready."""

        if self.expected_kv_groups == 1:
            return True
        if request_id is None:
            # Without request ownership there is no safe same-event boundary
            # for combining physical ready callbacks into one logical recall.
            return False
        content_id = self.content_id(key)
        completed = self._pace_ready_feedback_contents.setdefault(
            request_id, set()
        )
        if content_id in completed:
            return False
        group_index = int(get_offload_group_idx(key))
        if not 0 <= group_index < self.expected_kv_groups:
            return False
        request_groups = self._pace_ready_group_observations.setdefault(
            request_id, {}
        )
        ready_groups = request_groups.setdefault(content_id, set())
        ready_groups.add(group_index)
        if len(ready_groups) < self.expected_kv_groups:
            return False
        request_groups.pop(content_id, None)
        if not request_groups:
            self._pace_ready_group_observations.pop(request_id, None)
        completed.add(content_id)
        return True

    def finish_request(self, req_id: str) -> None:
        self._active_request_ids.discard(req_id)
        request_length = len(self._lookup_order.get(req_id, ()))
        finished_keys = self._request_keys.pop(req_id, set())
        for key in finished_keys:
            state = self._states.get(key)
            if state is None:
                continue
            position = state.request_positions.pop(req_id, None)
            if position is not None:
                state.dependent_count = max(
                    state.dependent_count,
                    request_length - position - 1,
                )
            state.active_requests.discard(req_id)
            state.finished_owners += 1
        self._lookup_order.pop(req_id, None)
        self._request_positions.pop(req_id, None)
        self._ready_accesses.pop(req_id, None)
        self._pace_ready_feedback_contents.pop(req_id, None)
        self._pace_ready_group_observations.pop(req_id, None)
        incomplete = self._pace_cpu_group_observations.pop(req_id, None)
        if incomplete:
            self._pace_incomplete_pressure_observations += len(incomplete)
        self._pace_cpu_sampled_contents.pop(req_id, None)
        generation = self._pace_prefix_break_generations.pop(req_id, None)
        if generation is not None:
            finish_result = self._pace_prefix_break_tracker.finish(
                req_id, generation=generation
            )
            if isinstance(self.eviction_engine, PACEEvictionEngine):
                chain_present = self.eviction_engine.has_feedback_chain(
                    generation
                )
                before = self._weight_snapshot() if chain_present else None
                commits = self.eviction_engine.finish_feedback_chain(
                    generation,
                    commit_allowed=finish_result.commit,
                    current_pressure=self._pace_pressure(),
                )
                if commits:
                    after = self._weight_snapshot()
                    self._record(
                        "policy_weight_update",
                        request_id=req_id,
                        policy_mode=self.policy_mode,
                        ghost_feedback_scope="logical_content_chain",
                        chain_generation=generation,
                        transaction_commits=list(commits),
                        old_weights=before,
                        new_weights=after,
                    )
                for aborted_generation, reason in (
                    self._pace_prefix_break_tracker.drain_aborted_generations()
                ):
                    self.eviction_engine.abort_feedback_chain(
                        aborted_generation, reason
                    )
        chain_generation = self._chain_generations.pop(req_id, None)
        if chain_generation is not None and isinstance(
            self.eviction_engine, EvidenceGatedChainSurvivalEngine
        ):
            self.eviction_engine.finish_chain(
                chain_generation, commit_allowed=True
            )
            if self._chain_current_generation == chain_generation:
                self._chain_current_generation = None
        self._recompute_profiles.pop(req_id, None)
        if self.learning_enabled:
            for key in finished_keys:
                if key in self._states:
                    self.snapshot(key)
        self._finished_requests += 1
        if self.learning_enabled:
            self.emit_feature_summary()
        self._trim_states()

    def advance_step(self) -> None:
        self._step += 1

    def active_request_count(self) -> int:
        return len(self._active_request_ids)

    def update_cpu_pressure(self, pressure: float) -> None:
        self._cpu_pressure = min(1.0, max(0.0, float(pressure)))

    def _observe_pace_cpu_miss(self, missed: bool) -> None:
        sample = float(bool(missed))
        current = self._pace_recent_miss_pressure
        self._pace_recent_miss_pressure = (
            sample
            if current is None
            else (1.0 - PACE_MISS_EWMA_ALPHA) * current
            + PACE_MISS_EWMA_ALPHA * sample
        )
        self._pace_pressure_samples += 1

    def _observe_pace_cpu_group(
        self,
        req_id: str,
        content_id: bytes,
        key: OffloadKey,
        *,
        cpu_resident: bool,
    ) -> None:
        """Observe one logical CPU hit/miss without inventing missing groups.

        One absent physical group is sufficient to prove a logical miss.  A
        logical hit is recorded only after every frozen KV group has been
        observed resident for this request.  If lookup stops before that point,
        request finalization records an incomplete observation and contributes
        no pressure sample.
        """

        sampled = self._pace_cpu_sampled_contents.setdefault(req_id, set())
        if content_id in sampled:
            return
        request_observations = self._pace_cpu_group_observations.setdefault(
            req_id, {}
        )
        resident_keys = request_observations.setdefault(content_id, set())
        if not cpu_resident:
            self._observe_pace_cpu_miss(True)
            sampled.add(content_id)
            request_observations.pop(content_id, None)
        else:
            resident_keys.add(key)
            if len(resident_keys) >= self.expected_kv_groups:
                self._observe_pace_cpu_miss(False)
                sampled.add(content_id)
                request_observations.pop(content_id, None)
        if not request_observations:
            self._pace_cpu_group_observations.pop(req_id, None)

    def _pace_pressure(self) -> float:
        return pace_effective_pressure(
            self._cpu_pressure,
            self._pace_recent_miss_pressure,
        )

    def update_ssd_stats(self, stats: dict[str, Any]) -> None:
        capacity = int(stats.get("capacity_bytes", 0) or 0)
        used = int(stats.get("used_bytes", 0) or 0)
        reserved = int(stats.get("reserved_bytes", 0) or 0)
        self._ssd_pressure = (
            min(1.0, max(0.0, (used + reserved) / capacity))
            if capacity > 0
            else None
        )
        optional_int = lambda name: (
            int(stats[name])
            if name in stats and stats[name] is not None
            else None
        )
        self._pending_ssd_jobs = optional_int("pending_jobs")
        self._pending_ssd_read_jobs = optional_int("pending_read_jobs")
        self._pending_ssd_write_jobs = optional_int("pending_write_jobs")
        self._pending_ssd_write_bytes = optional_int("pending_write_bytes")
        self._max_pending_ssd_write_jobs = optional_int(
            "max_pending_write_jobs"
        )
        self._max_pending_ssd_write_bytes = optional_int(
            "max_pending_write_bytes"
        )

    def record_ssd_latency(
        self,
        direction: str,
        latency_us: float,
        *,
        blocks: int = 1,
    ) -> None:
        if direction not in {"load", "store"} or latency_us < 0:
            return
        per_block_us = float(latency_us) / max(1, int(blocks))
        attribute = (
            "_ssd_load_cost_us" if direction == "load" else "_ssd_store_cost_us"
        )
        current = getattr(self, attribute)
        if current is None:
            setattr(self, attribute, per_block_us)
        else:
            setattr(self, attribute, 0.8 * current + 0.2 * per_block_us)

    def snapshot(
        self,
        key: OffloadKey,
        *,
        ref_count: int = 0,
        recompute_cost_us: float | None = None,
        load_cost_us: float | None = None,
    ) -> PolicySignals:
        state = self._state(key)
        observed_dependent_count = self._observed_dependent_count(state)
        signals = PolicySignals(
            key=self.key_text(key),
            token_start=state.token_start,
            token_count=state.token_count,
            access_count=state.access_count,
            reuse_count=state.reuse_count,
            request_seen_count=state.finished_owners + len(state.active_requests),
            recency_steps=max(0, self._step - state.last_access_step),
            is_complete=state.finished_owners > 0 and not state.active_requests,
            active_request_count=len(state.active_requests),
            shared_prefix_degree=max(0, len(state.active_requests) - 1),
            dependent_count=observed_dependent_count,
            ref_count=max(0, int(ref_count)),
            cpu_resident=state.cpu_resident,
            ssd_resident=state.ssd_resident,
            ssd_backing_state=state.ssd_backing_state,
            cpu_pressure=self._cpu_pressure,
            ssd_pressure=self._ssd_pressure,
            pending_ssd_jobs=self._pending_ssd_jobs,
            pending_ssd_read_jobs=self._pending_ssd_read_jobs,
            pending_ssd_write_jobs=self._pending_ssd_write_jobs,
            pending_ssd_write_bytes=self._pending_ssd_write_bytes,
            max_pending_ssd_write_jobs=self._max_pending_ssd_write_jobs,
            max_pending_ssd_write_bytes=self._max_pending_ssd_write_bytes,
            ssd_store_cost_us=self._ssd_store_cost_us,
            recompute_cost_us=recompute_cost_us,
            load_cost_us=(
                self._ssd_load_cost_us if load_cost_us is None else load_cost_us
            ),
            last_action=state.last_action,
            last_action_success=state.last_action_success,
        )
        if self.learning_enabled:
            self._accumulate(signals)
        return signals

    def _evaluate_store(
        self,
        key: OffloadKey,
        signals: PolicySignals | None = None,
        *,
        request_id: str | None = None,
    ) -> tuple[SAVERDecision, PolicySignals]:
        signals = signals or self.snapshot(key)
        try:
            decision = self.engine.decide_store(signals)
            if decision.action != "store":
                raise ValueError("store decision returned the wrong action")
            if decision.admit:
                if decision.target_tier not in {Tier.CPU, Tier.SSD}:
                    raise ValueError("store decision returned an invalid target tier")
                if decision.backing_tier not in {None, Tier.SSD}:
                    raise ValueError("store decision returned an invalid backing tier")
                decision = replace(
                    decision,
                    target_tier=Tier.CPU,
                    backing_tier=(
                        Tier.SSD
                        if decision.target_tier == Tier.SSD
                        else decision.backing_tier
                    ),
                )
            elif decision.target_tier is not None or decision.backing_tier is not None:
                raise ValueError("rejected store decision returned a target tier")
        except Exception as exc:
            decision = SAVERDecision(
                "store",
                True,
                Tier.CPU,
                0.0,
                "safe_fallback",
                metadata={"fallback_reason": type(exc).__name__},
                backing_tier=Tier.SSD if self.ssd_enabled else None,
            )
            fields: dict[str, Any] = {
                "action": "store",
                "reason": type(exc).__name__,
            }
            if request_id:
                fields["request_id"] = request_id
            self._record("policy_fallback", **fields)
        if not self.ssd_enabled and decision.backing_tier is not None:
            decision = replace(decision, backing_tier=None)
        if self.store_admission_mode == "adaptive" and decision.admit:
            decision = replace(decision, target_tier=Tier.CPU, backing_tier=None)
        if self.diagnostic_force_ssd_backing:
            original_target = (
                decision.target_tier.name if decision.target_tier is not None else None
            )
            original_backing = (
                decision.backing_tier.name if decision.backing_tier is not None else None
            )
            decision = replace(
                decision,
                admit=True,
                target_tier=Tier.CPU,
                backing_tier=Tier.SSD,
                reason="capacity_diagnostic_forced_ssd_backing",
                metadata={
                    **decision.metadata,
                    "diagnostic_force_ssd_backing": True,
                    "diagnostic_original_admit": decision.admit,
                    "diagnostic_original_reason": decision.reason,
                    "diagnostic_original_target_tier": original_target,
                    "diagnostic_original_backing_tier": original_backing,
                },
            )
        return decision, signals

    def _fast_budget_rejection(
        self,
        key: OffloadKey,
        state: _SignalState,
        request_seen_count: int,
    ) -> tuple[SAVERDecision, int] | None:
        """Skip full feature construction when the prefix budget is decisive."""
        if self.store_admission_mode != "adaptive" or not self._uses_default_engine:
            return None
        store_limit = self._store_limit_tokens(request_seen_count)
        if not state.position_known or state.token_start < store_limit:
            return None
        signals = PolicySignals(
            key=self.key_text(key),
            reuse_count=state.reuse_count,
            recency_steps=max(0, self._step - state.last_access_step),
            shared_prefix_degree=max(0, len(state.active_requests) - 1),
        )
        return (
            SAVERDecision(
                "store",
                False,
                None,
                self.engine.predict_reuse(signals),
                (
                    "first_request_probation_limit"
                    if request_seen_count <= 1
                    else "prefix_observation_budget"
                ),
            ),
            store_limit,
        )

    def _store_limit_tokens(self, request_seen_count: int) -> int:
        """Use the same canonical-owner frontier as final admission."""
        return _store_frontier_limit_tokens(
            self.store_probation_tokens,
            request_seen_count,
            self.store_frontier_growth_factor,
        )

    def _fast_store_unavailable_fields(self) -> list[str]:
        values = {
            "cpu_pressure": self._cpu_pressure,
            "ssd_pressure": self._ssd_pressure,
            "pending_ssd_jobs": self._pending_ssd_jobs,
            "pending_ssd_read_jobs": self._pending_ssd_read_jobs,
            "pending_ssd_write_jobs": self._pending_ssd_write_jobs,
            "pending_ssd_write_bytes": self._pending_ssd_write_bytes,
            "max_pending_ssd_write_jobs": self._max_pending_ssd_write_jobs,
            "max_pending_ssd_write_bytes": self._max_pending_ssd_write_bytes,
            "ssd_store_cost_us": self._ssd_store_cost_us,
            "recompute_cost_us": None,
            "load_cost_us": self._ssd_load_cost_us,
            "apc_tokens": None,
        }
        return [name for name, value in values.items() if value is None]

    def _upgrade_store_record(
        self,
        content_id: bytes,
        record: _StickyStoreDecision,
        decision: SAVERDecision,
        *,
        reason: str,
        request_id: str | None = None,
    ) -> None:
        if record.upgrade_count >= 2:
            return
        previous = record.decision
        record.decision = decision
        record.upgrade_count += 1
        fields: dict[str, Any] = {
            "content_id": content_id.hex(),
            "reason": reason,
            "upgrade_count": record.upgrade_count,
            "previous_admit": previous.admit,
            "previous_backing": (
                previous.backing_tier.name if previous.backing_tier else "none"
            ),
            "admit": decision.admit,
            "backing": (decision.backing_tier.name if decision.backing_tier else "none"),
        }
        if request_id:
            fields["request_id"] = request_id
        self._record("sticky_store_upgrade", **fields)

    def decide_store_prefix(
        self,
        keys: Iterable[OffloadKey],
        *,
        req_id: str | None = None,
        backing_only: bool = False,
    ) -> dict[OffloadKey, SAVERDecision]:
        groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in keys:
            groups.setdefault(self.content_id(key), []).append(key)
        records: dict[bytes, _StickyStoreDecision] = {}
        evidence_by_content: dict[bytes, tuple[int, int]] = {}
        fast_rejection_batches: dict[tuple[str, int], dict[str, int]] = {}
        for content_id, group_keys in groups.items():
            representative = group_keys[0]
            state = self._state(representative)
            request_seen_count = state.finished_owners + len(state.active_requests)
            reuse_count = state.reuse_count
            record = self._store_decisions.get(content_id)
            if record is None:
                if backing_only:
                    continue
                fast_rejection = self._fast_budget_rejection(
                    representative,
                    state,
                    request_seen_count,
                )
                if fast_rejection is None:
                    current_signals = self.snapshot(representative)
                    decision, current_signals = self._evaluate_store(
                        representative, current_signals, request_id=req_id
                    )
                else:
                    decision, store_limit = fast_rejection
                record = _StickyStoreDecision(
                    decision,
                    request_seen_count,
                    reuse_count,
                )
                self._store_decisions[content_id] = record
                if fast_rejection is None:
                    self._record_decision(
                        representative, decision, current_signals, request_id=req_id
                    )
                else:
                    batch = fast_rejection_batches.setdefault(
                        (decision.reason, store_limit),
                        {
                            "logical_blocks": 0,
                            "physical_blocks": 0,
                            "token_start_min": state.token_start,
                            "token_start_max": state.token_start,
                            "owner_count_min": request_seen_count,
                            "owner_count_max": request_seen_count,
                        },
                    )
                    batch["logical_blocks"] += 1
                    batch["physical_blocks"] += len(group_keys)
                    batch["token_start_min"] = min(
                        batch["token_start_min"], state.token_start
                    )
                    batch["token_start_max"] = max(
                        batch["token_start_max"], state.token_start
                    )
                    batch["owner_count_min"] = min(
                        batch["owner_count_min"], request_seen_count
                    )
                    batch["owner_count_max"] = max(
                        batch["owner_count_max"], request_seen_count
                    )
            elif (
                not backing_only
                and not record.decision.admit
                and record.upgrade_count < 2
                and request_seen_count > record.request_seen_count
            ):
                expanded_budget_reject = (
                    self.store_admission_mode == "adaptive"
                    and self._uses_default_engine
                    and record.decision.reason
                    in {
                        "first_request_probation_limit",
                        "prefix_observation_budget",
                    }
                    and state.position_known
                    and state.token_start
                    >= self._store_limit_tokens(request_seen_count)
                )
                if not expanded_budget_reject:
                    current_signals = self.snapshot(representative)
                    candidate, current_signals = self._evaluate_store(
                        representative, current_signals, request_id=req_id
                    )
                    if candidate.admit:
                        self._upgrade_store_record(
                            content_id,
                            record,
                            replace(candidate, backing_tier=None),
                            reason="repeat_request_cpu_admission",
                            request_id=req_id,
                        )
            self._store_decisions.move_to_end(content_id)
            records[content_id] = record
            evidence_by_content[content_id] = (request_seen_count, reuse_count)

        for (reason, store_limit), batch in fast_rejection_batches.items():
            fields: dict[str, Any] = {
                "action": "store",
                "accepted": False,
                "target_tier": "none",
                "backing_tier": "none",
                "score": None,
                "reason": reason,
                "recompute_cost_us": None,
                "load_cost_us": self._ssd_load_cost_us,
                "unavailable_fields": self._fast_store_unavailable_fields(),
                "decision_count": batch["logical_blocks"],
                "logical_blocks": batch["logical_blocks"],
                "physical_blocks": batch["physical_blocks"],
                "token_start_min": batch["token_start_min"],
                "token_start_max": batch["token_start_max"],
                "canonical_owner_count_min": batch["owner_count_min"],
                "canonical_owner_count_max": batch["owner_count_max"],
                "store_limit_tokens": store_limit,
                "store_frontier_mode": self.store_frontier_mode,
                "store_frontier_growth_factor": self.store_frontier_growth_factor,
                "batched": True,
            }
            if req_id:
                fields["request_id"] = req_id
            self._record("policy_decision", **fields)

        if self.store_admission_mode == "adaptive" and self.ssd_enabled:
            candidates = [
                content_id
                for content_id, record in records.items()
                if record.decision.admit
                and record.decision.backing_tier is None
                and record.upgrade_count < 2
                and evidence_by_content[content_id][0] >= 2
                and (
                    evidence_by_content[content_id][0] > record.request_seen_count
                    or evidence_by_content[content_id][1] > record.reuse_count
                )
            ]
            if candidates:
                saved_tokens = len(candidates) * self.block_tokens
                physical_blocks = sum(
                    len(self._keys_by_content.get(content_id, groups[content_id]))
                    for content_id in candidates
                )
                representative_id = candidates[0]
                representative = groups[representative_id][0]
                aggregate = replace(
                    self.snapshot(representative),
                    token_count=saved_tokens,
                    request_seen_count=min(
                        evidence_by_content[item][0] for item in candidates
                    ),
                    reuse_count=max(
                        evidence_by_content[item][1] for item in candidates
                    ),
                    recompute_cost_us=(
                        self.estimate_recompute_cost_us(req_id, saved_tokens)
                        if req_id is not None
                        else None
                    ),
                    load_cost_us=self.estimate_load_cost_us(physical_blocks),
                    ssd_store_cost_us=self.estimate_store_cost_us(physical_blocks),
                )
                backing = self.engine.decide_backing(
                    aggregate,
                    saved_tokens=saved_tokens,
                )
                backing_fields: dict[str, Any] = {
                    "accepted": backing.admit,
                    "reason": backing.reason,
                    "logical_blocks": len(candidates),
                    "physical_blocks": physical_blocks,
                    "saved_tokens": saved_tokens,
                    "recompute_cost_us": aggregate.recompute_cost_us,
                    "load_cost_us": aggregate.load_cost_us,
                    "store_cost_us": aggregate.ssd_store_cost_us,
                }
                if req_id:
                    backing_fields["request_id"] = req_id
                self._record("backing_admission", **backing_fields)
                for content_id in candidates:
                    record = records[content_id]
                    if backing.admit and backing.target_tier == Tier.SSD:
                        self._upgrade_store_record(
                            content_id,
                            record,
                            replace(
                                record.decision,
                                backing_tier=Tier.SSD,
                                metadata={
                                    **record.decision.metadata,
                                    "backing_reason": backing.reason,
                                },
                            ),
                            reason=backing.reason,
                            request_id=req_id,
                        )

        for content_id, record in records.items():
            request_seen_count, reuse_count = evidence_by_content[content_id]
            record.request_seen_count = max(
                record.request_seen_count, request_seen_count
            )
            record.reuse_count = max(record.reuse_count, reuse_count)
            for key in self._keys_by_content.get(content_id, groups[content_id]):
                state = self._state(key)
                state.last_action = "store"
                state.last_action_success = None
                state.ssd_backing_state = (
                    "requested"
                    if record.decision.backing_tier == Tier.SSD
                    else "not_requested"
                )
        while len(self._store_decisions) > self.max_entries:
            self._store_decisions.popitem(last=False)
        return {
            key: records[content_id].decision
            for content_id, group_keys in groups.items()
            if content_id in records
            for key in group_keys
        }

    def decide_store(self, key: OffloadKey) -> SAVERDecision:
        return self.decide_store_prefix([key])[key]

    def upgrade_backing_for_reuse(
        self, keys: Iterable[OffloadKey], req_id: str
    ) -> None:
        self.decide_store_prefix(keys, req_id=req_id, backing_only=True)

    def decide_load(
        self,
        key: OffloadKey,
        *,
        saved_tokens: int,
        req_id: str | None = None,
        physical_blocks: int | None = None,
    ) -> SAVERDecision:
        block_count = max(
            1,
            int(physical_blocks)
            if physical_blocks is not None
            else math.ceil(saved_tokens / self.block_tokens),
        )
        signals = self.snapshot(
            key,
            recompute_cost_us=(
                self.estimate_recompute_cost_us(req_id, saved_tokens)
                if req_id is not None
                else None
            ),
            load_cost_us=self.estimate_load_cost_us(block_count),
        )
        try:
            decision = self.engine.decide_load(signals, saved_tokens=saved_tokens)
            if decision.action != "load":
                raise ValueError("load decision returned the wrong action")
            expected_target = Tier.GPU if decision.admit else None
            if decision.target_tier != expected_target or decision.backing_tier is not None:
                raise ValueError("load decision returned invalid tier fields")
        except Exception as exc:
            decision = SAVERDecision(
                "load",
                True,
                Tier.GPU,
                0.0,
                "safe_fallback",
                metadata={"fallback_reason": type(exc).__name__},
            )
            fields: dict[str, Any] = {
                "action": "load",
                "reason": type(exc).__name__,
            }
            if req_id:
                fields["request_id"] = req_id
            self._record("policy_fallback", **fields)
        state = self._state(key)
        state.last_action = "load"
        state.last_action_success = None
        self._record_decision(key, decision, signals, request_id=req_id)
        return decision

    def should_persist(self, key: OffloadKey) -> bool:
        record = self._store_decisions.get(self.content_id(key))
        if record is None:
            return self.store_admission_mode == "all"
        return record.decision.backing_tier == Tier.SSD

    def should_schedule_backing(self, key: OffloadKey) -> bool:
        state = self._states.get(key)
        return bool(
            self.should_persist(key)
            and state is not None
            and state.cpu_resident
            and not state.ssd_resident
            and state.ssd_backing_state not in {"inflight", "resident"}
            and state.ssd_backing_attempts < self.backing_retry_limit
        )

    def complete_content_keys(
        self, key: OffloadKey
    ) -> tuple[OffloadKey, ...] | None:
        """Return the validated physical KV-group set for one logical block."""
        keys = tuple(
            sorted(
                self._keys_by_content.get(self.content_id(key), {key}),
                key=self.key_text,
            )
        )
        groups = {int(get_offload_group_idx(item)) for item in keys}
        if groups != set(range(self.expected_kv_groups)):
            return None
        return keys

    def backing_is_satisfied(self, key: OffloadKey) -> bool:
        """Return whether SSD already owns or is writing this physical key."""
        state = self._states.get(key)
        return bool(
            state is not None
            and (
                state.ssd_resident
                or state.ssd_backing_state in {"inflight", "resident"}
            )
        )

    def can_evict_without_backing(self, key: OffloadKey) -> bool:
        if self.backing_mode != "deferred" or not self.ssd_enabled:
            return True
        state = self._state(key)
        if state.ssd_resident or not self.should_persist(key):
            return True
        return state.ssd_backing_attempts >= self.backing_retry_limit

    def request_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if self.should_schedule_backing(key):
                self._urgent_backing[key] = None
                self._urgent_backing.move_to_end(key)
                self._record(
                    "ssd_backing_requested",
                    key_id=self.key_text(key),
                    reason="eviction_pressure",
                )

    def request_tier_exchange_backing(
        self, keys: Iterable[OffloadKey], *, req_id: str
    ) -> None:
        """Stage one protected CPU group in the existing urgent backing path."""

        groups: OrderedDict[bytes, list[OffloadKey]] = OrderedDict()
        for key in keys:
            groups.setdefault(self.content_id(key), []).append(key)
        for content_id, group_keys in groups.items():
            record = self._store_decisions.get(content_id)
            if record is None or not record.decision.admit:
                continue
            if record.decision.backing_tier is None:
                self._upgrade_store_record(
                    content_id,
                    record,
                    replace(record.decision, backing_tier=Tier.SSD),
                    reason="tier_exchange_demote_pending",
                    request_id=req_id,
                )
            if record.decision.backing_tier == Tier.SSD:
                for key in group_keys:
                    self._state(key).ssd_backing_state = "requested"
                self.request_urgent_backing(group_keys)

    def urgent_backing_keys(self) -> tuple[OffloadKey, ...]:
        stale = [
            key
            for key in self._urgent_backing
            if not self.should_schedule_backing(key)
        ]
        for key in stale:
            self._urgent_backing.pop(key, None)
        return tuple(self._urgent_backing)

    def backing_reserve_counts(self) -> tuple[int, int]:
        """Return CPU-resident backed and in-flight block counts."""
        return len(self._backed_cpu_keys), len(self._inflight_cpu_backing_keys)

    def _refresh_backing_reserve_key(
        self, key: OffloadKey, state: _SignalState
    ) -> None:
        self._backed_cpu_keys.discard(key)
        self._inflight_cpu_backing_keys.discard(key)
        if not state.cpu_resident:
            return
        if state.ssd_resident:
            self._backed_cpu_keys.add(key)
        elif state.ssd_backing_state == "inflight":
            self._inflight_cpu_backing_keys.add(key)

    def consume_urgent_backing(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            self._urgent_backing.pop(key, None)

    def mark_cpu_resident(self, key: OffloadKey, resident: bool) -> None:
        state = self._state(key)
        state.cpu_resident = bool(resident)
        self._refresh_backing_reserve_key(key, state)
        if not resident:
            self._urgent_backing.pop(key, None)

    def mark_ssd_pending(self, key: OffloadKey) -> None:
        state = self._state(key)
        state.ssd_backing_state = "inflight"
        self._refresh_backing_reserve_key(key, state)

    def mark_ssd_result(self, key: OffloadKey, *, success: bool) -> None:
        state = self._state(key)
        state.ssd_resident = bool(success)
        state.ssd_backing_state = "resident" if success else "failed"
        if success:
            state.ssd_backing_attempts = 0
        else:
            state.ssd_backing_attempts += 1
        state.last_action = "ssd_store"
        state.last_action_success = bool(success)
        if self.learning_enabled:
            outcome_feedback = getattr(self.engine, "record_action_outcome", None)
            if callable(outcome_feedback):
                outcome_feedback("store", success=bool(success))
        self._refresh_backing_reserve_key(key, state)

    def mark_ssd_skipped(self, key: OffloadKey, *, reason: str) -> None:
        state = self._state(key)
        state.ssd_resident = False
        state.ssd_backing_state = "failed"
        state.ssd_backing_attempts += 1
        state.last_action = "ssd_store_skipped"
        state.last_action_success = True
        if self.learning_enabled:
            outcome_feedback = getattr(self.engine, "record_action_outcome", None)
            if callable(outcome_feedback):
                outcome_feedback(
                    "store",
                    success=False,
                    resource_skipped=True,
                )
        self._refresh_backing_reserve_key(key, state)
        if self.learning_enabled:
            self._record(
                "policy_feedback",
                key_id=self.key_text(key),
                feedback="ssd_store_skipped",
                success=True,
                reason=reason,
            )

    def observe_ssd_resident(self, key: OffloadKey) -> None:
        state = self._state(key)
        state.ssd_resident = True
        state.ssd_backing_state = "resident"
        self._refresh_backing_reserve_key(key, state)

    def mark_load_result(self, keys: Iterable[OffloadKey], *, success: bool) -> None:
        key_list = list(keys)
        for key in key_list:
            state = self._state(key)
            state.last_action = "load"
            state.last_action_success = bool(success)
            if self.learning_enabled:
                self._record(
                    "policy_feedback",
                    key_id=self.key_text(key),
                    feedback="load_result",
                    success=bool(success),
                )
        if key_list and self.learning_enabled:
            outcome_feedback = getattr(self.engine, "record_action_outcome", None)
            if callable(outcome_feedback):
                outcome_feedback("load", success=bool(success))

    def mark_ssd_absent(self, key: OffloadKey) -> None:
        state = self._state(key)
        state.ssd_resident = False
        if state.ssd_backing_state == "resident":
            state.ssd_backing_state = "evicted"
            state.ssd_backing_attempts = 0
        self._refresh_backing_reserve_key(key, state)

    def mark_ssd_absent_by_id(self, key_id: str) -> None:
        key = self._keys_by_text.get(key_id)
        if key is not None:
            self.mark_ssd_absent(key)

    @staticmethod
    def _policy_signals_snapshot(signals: PolicySignals) -> dict[str, Any]:
        """Return every policy input, preserving unavailable values as null."""
        return {
            definition.name: getattr(signals, definition.name)
            for definition in dataclass_fields(PolicySignals)
        }

    def _diagnostic_policy_state_snapshot(
        self,
        *,
        candidate_count: int,
        requested_victims: int,
    ) -> dict[str, Any]:
        """Capture the pre-decision state needed to reproduce victim ranking.

        Ghost registry entries are deliberately excluded. They cannot affect
        the current selection after the multiplicative weights have been
        captured; the separately audited ghost event stream owns later
        learning transitions.
        """
        base: dict[str, Any] = {
            "policy_mode": self.policy_mode,
            "metrics_mode": self.metrics_mode,
            "coordinator_step": int(self._step),
            "selection_tier": Tier.CPU.name,
            "candidate_order_tie_break": "stable_input_order",
            "consistency_model": "scheduler_single_owner_serial",
            "block_tokens": int(self.block_tokens),
            "expected_kv_groups": int(self.expected_kv_groups),
            "ssd_enabled": bool(self.ssd_enabled),
            "backing_mode": self.backing_mode,
            "backing_retry_limit": int(self.backing_retry_limit),
            "ghost_clock_mode": self.ghost_clock_mode,
            "learning_enabled": bool(self.learning_enabled),
        }
        engine = self.eviction_engine
        if engine is None:
            base.update(
                {
                    "eviction_engine": None,
                    "ftrl": None,
                    "ghost": {
                        "registry_included": False,
                        "registry_required_for_current_decision": False,
                        "event_stream_audited_separately": True,
                    },
                    "rng": {
                        "required": False,
                        "state": None,
                        "unavailable_reason": "lru_does_not_use_rng",
                    },
                }
            )
            return base

        if isinstance(engine, PACEEvictionEngine):
            pace = engine.snapshot(
                self._pace_pressure(),
                pressure_available=(
                    self._cpu_pressure is not None
                    or self._pace_recent_miss_pressure is not None
                ),
            )
            base.update(
                {
                    "eviction_engine": {
                        "snapshot_version": pace["snapshot_version"],
                        "algorithm": pace["algorithm"],
                        "selection_contract": pace[
                            "selection_contract"
                        ],
                        "ghost_key_scope": pace["ghost_key_scope"],
                        "scoring_contract": pace["scoring_contract"],
                        "compiled_state_contract": pace[
                            "compiled_state_contract"
                        ],
                        "requested_victims": int(requested_victims),
                        "candidate_count": int(candidate_count),
                        "selection_count": int(pace["selection_count"]),
                        "fallback_count": int(pace["fallback_count"]),
                        "lru_bypass_count": int(pace["lru_bypass_count"]),
                        "pending_proposal_count": int(
                            pace["pending_proposal_count"]
                        ),
                        "current_step": int(pace["current_step"]),
                    },
                    "pace": {
                        "policy_id": PACE_POLICY_ID,
                        "pressure_available": pace["pressure_available"],
                        "pressure": pace["pressure"],
                        "weights": pace["weights"],
                        "compiled_weights": pace["compiled_weights"],
                        "learner": pace["learner"],
                        "pressure_episode": pace["pressure_episode"],
                        "expert_selector": pace["expert_selector"],
                        "chain_credit": pace["chain_credit"],
                        "chain_anchor_recency": pace[
                            "chain_anchor_recency"
                        ],
                        "resident_shadow": pace["resident_shadow"],
                        "last_applied_prefix_break_feedback": pace[
                            "last_applied_prefix_break_feedback"
                        ],
                        "lru_bypass_pressure": pace["lru_bypass_pressure"],
                        "pressure_components": {
                            "cpu_pressure": self._cpu_pressure,
                            "recent_cpu_miss_ewma": (
                                self._pace_recent_miss_pressure
                            ),
                            "sample_count": self._pace_pressure_samples,
                            "incomplete_logical_observation_count": (
                                self._pace_incomplete_pressure_observations
                            ),
                            "pending_incomplete_logical_observation_count": sum(
                                len(contents)
                                for contents in self._pace_cpu_group_observations.values()
                            ),
                            "source": (
                                "complete_logical_cpu_miss_ewma_0.05_with_"
                                "cpu_occupancy_floor_0.15"
                            ),
                        },
                        "prefix_break_tracker": (
                            self._pace_prefix_break_tracker.snapshot()
                        ),
                    },
                    "ftrl": None,
                    "ghost": {
                        **pace["ghost"],
                        "registry_included": False,
                        "registry_required_for_current_decision": False,
                        "event_stream_audited_separately": True,
                    },
                    "rng": {
                        "required": False,
                        "state": None,
                        "unavailable_reason": "pace_is_deterministic",
                    },
                }
            )
            return base

        if isinstance(engine, EvidenceGatedChainSurvivalEngine):
            summary = engine.state_summary()
            base.update(
                {
                    "eviction_engine": {
                        "policy_id": engine.policy_id,
                        "algorithm": engine.policy_config["algorithm"],
                        "requested_victims": int(requested_victims),
                        "candidate_count": int(candidate_count),
                        "candidate_window": CHAIN_SURVIVAL_CANDIDATE_WINDOW,
                    },
                    "chain_survival": summary,
                    "ftrl": None,
                    "ghost": {
                        **summary["ghost"],
                        "registry_included": False,
                        "registry_required_for_current_decision": True,
                        "event_stream_audited_separately": True,
                    },
                    "rng": {
                        "required": False,
                        "state": None,
                        "unavailable_reason": "chain_survival_is_deterministic",
                    },
                }
            )
            return base

        with engine._counter_lock:
            exploration_ready = (
                engine.exploration_rate > 0.0
                and self._step >= engine.cold_start_steps
                and candidate_count > 1
            )
            random_state = engine._random.getstate() if exploration_ready else None
            if random_state is None:
                if engine.exploration_rate <= 0.0:
                    rng_reason = "exploration_disabled"
                elif self._step < engine.cold_start_steps:
                    rng_reason = "cold_start_not_reached"
                else:
                    rng_reason = "candidate_pool_has_at_most_one_key"
                serialized_random_state = None
            else:
                rng_reason = None
                serialized_random_state = {
                    "version": int(random_state[0]),
                    "internal_state": [
                        int(value) for value in random_state[1]
                    ],
                    "gauss_next": random_state[2],
                }
            ghost = engine.ghosts
            ftrl = engine.ftrl
            base.update(
                {
                    "eviction_engine": {
                        "sample_size": int(engine.sample_size),
                        "update_interval": int(engine.update_interval),
                        "cold_start_steps": int(engine.cold_start_steps),
                        "exploration_rate": float(engine.exploration_rate),
                        "requested_victims": int(requested_victims),
                        "candidate_count": int(candidate_count),
                        "eviction_counter": int(engine._eviction_counter),
                        "engine_current_step": int(engine._current_step),
                        "ftrl_updates_enabled": bool(
                            engine._ftrl_updates_enabled
                        ),
                    },
                    "ftrl": {
                        "dimension_order": list(SAVER_DIMS),
                        "group_boundaries": {
                            "prefix_end": int(TOKEN_PREFIX_BOUNDARY),
                            "body_end": int(TOKEN_BODY_BOUNDARY),
                        },
                        "num_groups": int(ftrl.num_groups),
                        "eta": float(ftrl.eta),
                        "uniform_prior": float(ftrl.uniform_prior),
                        "min_weight": float(ftrl.min_weight),
                        "prior_recovery_rate": float(
                            ftrl.prior_recovery_rate
                        ),
                        "weights": {
                            f"group_{index}": (
                                ftrl.get_weights(index).tolist()
                            )
                            for index in range(ftrl.num_groups)
                        },
                    },
                    "ghost": {
                        "max_registry": int(ghost.max_registry),
                        "blame_top_k": int(ghost.blame_top_k),
                        "feedback_half_life_steps": float(
                            ghost.feedback_half_life_steps
                        ),
                        "min_feedback_weight": float(
                            ghost.min_feedback_weight
                        ),
                        "total_evictions": int(ghost.total_evictions),
                        "last_feedback_weight": float(
                            ghost.last_feedback_weight
                        ),
                        "registry_entry_count": len(
                            ghost.evicted_registry
                        ),
                        "registry_included": False,
                        "registry_required_for_current_decision": False,
                        "event_stream_audited_separately": True,
                    },
                    "rng": {
                        "required": bool(exploration_ready),
                        "state": serialized_random_state,
                        "unavailable_reason": rng_reason,
                    },
                }
            )
        return base

    def _diagnostic_producer_context(
        self,
        *,
        capacity_blocks: int,
    ) -> dict[str, Any]:
        run_id = getattr(self.metrics, "run_id", None)
        role = getattr(self.metrics, "role", None)
        return {
            "run_id": (
                str(run_id) if isinstance(run_id, str) and run_id else None
            ),
            "role": str(role) if isinstance(role, str) and role else None,
            "git_commit": None,
            "git_dirty": None,
            "model": None,
            "revision": None,
            "geometry": {
                "block_tokens": int(self.block_tokens),
                "kv_group_count": int(self.expected_kv_groups),
                "row_bytes": None,
                "logical_block_bytes": None,
            },
            "capacity_blocks": int(capacity_blocks),
            "event_envelope_source": "OffloadMetrics.record",
            "required_event_envelope_fields": [
                "schema_version",
                "run_id",
                "role",
                "pid",
                "timestamp_ns",
                "event",
            ],
            "missing_authoritative_fields": [
                "git_commit",
                "git_dirty",
                "model",
                "revision",
                "geometry.row_bytes",
                "geometry.logical_block_bytes",
                "resident.logical_content_id",
                "resident.logical_bytes",
            ],
            "required_authoritative_joins": [
                "process_start_and_runner_manifest",
                "spec_namespace_geometry",
                "trace_token_chain_to_native_key_mapping",
            ],
            "consumer_must_fail_closed_without_joins": True,
            "future_gpu_or_ssd_completion_is_policy_input": False,
        }

    def _diagnostic_resident_rows(
        self,
        *,
        resident_blocks: Iterable[tuple[OffloadKey, BlockStatus]],
        protected: set[OffloadKey],
        candidate_signals: dict[OffloadKey, dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        native_mapping: list[dict[str, Any]] = []
        for key, block in resident_blocks:
            state = self._states.get(key)
            ref_count = int(block.ref_cnt)
            filter_reasons: list[str] = []
            if ref_count != 0:
                filter_reasons.append("ref_count_nonzero")
            if key in protected:
                filter_reasons.append("protected")

            backing_tier: str | None = None
            in_flight: bool | None = None
            if state is None:
                filter_reasons.append("signal_state_unavailable")
            else:
                persists_to_ssd = (
                    self.ssd_enabled and self.should_persist(key)
                )
                if persists_to_ssd:
                    backing_tier = Tier.SSD.name
                in_flight = state.ssd_backing_state == "inflight"
                if (
                    not filter_reasons
                    and self.backing_mode == "deferred"
                    and not state.ssd_resident
                    and persists_to_ssd
                    and state.ssd_backing_attempts < self.backing_retry_limit
                ):
                    filter_reasons.append("ssd_backing_required")

            request_positions = (
                {
                    request_id: int(position)
                    for request_id, position in sorted(
                        state.request_positions.items()
                    )
                }
                if state is not None
                else {}
            )
            last_request_binding = self._diagnostic_last_request_bindings.get(
                key
            )
            unique_positions = set(request_positions.values())
            if len(unique_positions) == 1:
                logical_position = next(iter(unique_positions))
            elif not request_positions and last_request_binding is not None:
                logical_position = int(last_request_binding[1])
            else:
                logical_position = None
            key_id = self.key_text(key)
            signals_snapshot = candidate_signals.get(key)
            if signals_snapshot is None:
                signals_snapshot = {
                    "snapshot_status": "not_ranked",
                    "unavailable_reason": (
                        "filtered_before_policy_signal_construction"
                        if filter_reasons
                        else "outside_bounded_candidate_window"
                    ),
                }
            rows.append(
                {
                    "native_key_id": key_id,
                    "logical_content_id": None,
                    "request_positions": request_positions,
                    "group_index": int(get_offload_group_idx(key)),
                    "logical_position": logical_position,
                    "logical_bytes": None,
                    "token_count": (
                        int(state.token_count) if state is not None else None
                    ),
                    "protected": key in protected,
                    "ref_count": ref_count,
                    "backing_tier": backing_tier,
                    "in_flight": in_flight,
                    "eligible": not filter_reasons,
                    "filter_reasons": filter_reasons,
                    "signals": signals_snapshot,
                }
            )
            native_mapping.append(
                {
                    "native_key_id": key_id,
                    "native_content_hash": self.content_id(key).hex(),
                    "group_index": int(get_offload_group_idx(key)),
                    "request_positions": request_positions,
                    "last_request_binding": (
                        {
                            "request_id": last_request_binding[0],
                            "logical_position": int(
                                last_request_binding[1]
                            ),
                        }
                        if last_request_binding is not None
                        else None
                    ),
                    "logical_content_id": None,
                    "mapping_status": (
                        "requires_external_trace_token_chain_join"
                        if request_positions
                        or last_request_binding is not None
                        else "unavailable_no_request_binding"
                    ),
                }
            )
        return rows, native_mapping

    def _chain_project_candidates(
        self,
        candidates: Iterable[tuple[OffloadKey, BlockStatus]],
    ) -> tuple[ChainSurvivalCandidate, ...]:
        grouped: OrderedDict[bytes, tuple[list[OffloadKey], list[int]]] = (
            OrderedDict()
        )
        for key, _block in candidates:
            content_id = self.content_id(key)
            keys, group_indices = grouped.setdefault(content_id, ([], []))
            keys.append(key)
            group_indices.append(int(get_offload_group_idx(key)))
        return tuple(
            ChainSurvivalCandidate(
                logical_content_id=content_id,
                physical_keys=tuple(keys),
                release_units=len(keys),
                expected_group_count=self.expected_kv_groups,
                group_indices=tuple(group_indices),
            )
            for content_id, (keys, group_indices) in grouped.items()
        )

    def _chain_eviction_groups(
        self, keys: Iterable[OffloadKey]
    ) -> tuple[ChainSurvivalEvictionGroup, ...]:
        statuses = ((key, None) for key in keys)
        candidates = self._chain_project_candidates(statuses)  # type: ignore[arg-type]
        return tuple(
            ChainSurvivalEvictionGroup(
                logical_content_id=candidate.logical_content_id,
                physical_keys=candidate.physical_keys,
                release_units=candidate.release_units,
                expected_group_count=candidate.expected_group_count,
                group_indices=candidate.group_indices,
            )
            for candidate in candidates
            if candidate.complete
        )

    def rank_eviction_candidates(
        self,
        candidates: list[tuple[OffloadKey, BlockStatus]],
        n: int,
    ) -> list[OffloadKey]:
        self._pending_eviction_diagnostic = None
        self._pending_chain_eviction_generation = (
            self._chain_current_generation
            if self.policy_mode == "chain"
            else None
        )
        # Scheduler ownership is serial.  Any proposal that survived to a new
        # decision was never physically applied and must not train later.
        self._eviction_meta.clear()
        self._eviction_decision_ids.clear()
        discard = getattr(
            self.eviction_engine, "discard_pending_proposals", None
        )
        if callable(discard):
            discard()
        diagnostic = self.metrics_mode == "diagnostic"
        if n <= 0 or len(candidates) < n:
            return []
        policy_state = (
            self._diagnostic_policy_state_snapshot(
                candidate_count=len(candidates),
                requested_victims=n,
            )
            if diagnostic
            else None
        )
        started_ns = time.perf_counter_ns() if diagnostic else None
        trusted_single_group_pace = bool(
            self.policy_mode == "pace"
            and not diagnostic
            and n == 1
            and self.expected_kv_groups == 1
            and isinstance(self.eviction_engine, PACEEvictionEngine)
        )
        payload = []
        diagnostic_payload = []
        signals_by_key: dict[OffloadKey, PolicySignals] = {}
        if (self.policy_mode != "lru" or diagnostic) and not (
            trusted_single_group_pace
        ):
            for key, block in candidates:
                state = self._state(key)
                if self.policy_mode == "pace":
                    meta = self._pace_candidate_meta(key, state)
                else:
                    raw_meta = self._meta(state)
                    raw_meta["ref_count"] = block.ref_cnt
                    raw_meta["cpu_pressure"] = self._cpu_pressure
                    meta = raw_meta
                payload.append((key, meta))
                if diagnostic:
                    signals = self.snapshot(key, ref_count=block.ref_cnt)
                    signals_by_key[key] = signals
                    raw_meta = self._meta(state)
                    raw_meta["ref_count"] = block.ref_cnt
                    raw_meta["cpu_pressure"] = self._cpu_pressure
                    diagnostic_meta = (
                        {
                            **raw_meta,
                            "dependent_count": self._observed_dependent_count(
                                state
                            ),
                            "position_known": state.position_known,
                            "logical_content_id": self.content_id(key),
                            "group_index": int(get_offload_group_idx(key)),
                            "expected_kv_groups": int(self.expected_kv_groups),
                            "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                            "pace_chain_anchor_recency_clock": (
                                self.eviction_engine.chain_anchor_recency_clock(
                                    self.content_id(key),
                                    current_step=self._step,
                                )
                            ),
                        }
                        if self.policy_mode == "pace"
                        else raw_meta
                    )
                    diagnostic_payload.append((key, diagnostic_meta))
        if self.policy_mode == "lru":
            selected = [key for key, _block in candidates[:n]]
            if diagnostic:
                self._pending_eviction_diagnostic = {
                    "payload": diagnostic_payload,
                    "signals": signals_by_key,
                    "policy_state": policy_state,
                    "proposed": list(selected),
                    "fallback_reason": None,
                    "selection_cpu_ns": time.perf_counter_ns() - started_ns,
                }
            return selected
        fallback_reason: str | None = None
        try:
            assert self.eviction_engine is not None
            if self.policy_mode == "chain":
                assert isinstance(
                    self.eviction_engine,
                    EvidenceGatedChainSurvivalEngine,
                )
                chain_decision = self.eviction_engine.select_victims(
                    self._chain_project_candidates(
                        candidates[:CHAIN_SURVIVAL_CANDIDATE_WINDOW]
                    ),
                    n,
                    pressure=self._cpu_pressure,
                    generation=self._pending_chain_eviction_generation,
                )
                selected = (
                    []
                    if chain_decision.lru_fallback
                    else list(chain_decision.physical_keys)
                )
                if chain_decision.lru_fallback:
                    fallback_reason = chain_decision.reason
            elif trusted_single_group_pace:
                assert isinstance(self.eviction_engine, PACEEvictionEngine)
                selected = (
                    self.eviction_engine.select_trusted_single_group_victim(
                        (
                            (key, self.content_id(key))
                            for key, _block in candidates
                        ),
                        candidate_count=len(candidates),
                        current_step=self._step,
                        pressure=self._pace_pressure(),
                    )
                )
            else:
                selected = self.eviction_engine.select_victims(
                    payload,
                    n,
                    Tier.CPU,
                    current_step=self._step,
                    **(
                        {"pressure": self._pace_pressure()}
                        if self.policy_mode == "pace"
                        else {}
                    ),
                )
        except Exception as exc:
            fallback_reason = type(exc).__name__
            discard = getattr(
                self.eviction_engine, "discard_pending_proposals", None
            )
            if callable(discard):
                discard()
            self._record("policy_fallback", action="evict", reason=fallback_reason)
            if diagnostic:
                self._pending_eviction_diagnostic = {
                    "payload": diagnostic_payload,
                    "signals": signals_by_key,
                    "policy_state": policy_state,
                    "proposed": [],
                    "fallback_reason": fallback_reason,
                    "selection_cpu_ns": time.perf_counter_ns() - started_ns,
                }
            return []
        if self.policy_mode == "chain" and fallback_reason is not None:
            if diagnostic:
                self._pending_eviction_diagnostic = {
                    "payload": diagnostic_payload,
                    "signals": signals_by_key,
                    "policy_state": policy_state,
                    "proposed": [],
                    "fallback_reason": fallback_reason,
                    "selection_cpu_ns": time.perf_counter_ns() - started_ns,
                }
            return []
        if trusted_single_group_pace:
            invalid_selection = len(selected) != 1 or all(
                selected[0] != key for key, _block in candidates
            )
        else:
            allowed = {key for key, _block in candidates}
            invalid_selection = (
                len(selected) != n
                or len(set(selected)) != n
                or any(key not in allowed for key in selected)
            )
        if invalid_selection:
            fallback_reason = "invalid_candidates"
            discard = getattr(
                self.eviction_engine, "discard_pending_proposals", None
            )
            if callable(discard):
                discard()
            self._record("policy_fallback", action="evict", reason=fallback_reason)
            if diagnostic:
                self._pending_eviction_diagnostic = {
                    "payload": diagnostic_payload,
                    "signals": signals_by_key,
                    "policy_state": policy_state,
                    "proposed": list(selected),
                    "fallback_reason": fallback_reason,
                    "selection_cpu_ns": time.perf_counter_ns() - started_ns,
                }
            return []
        if trusted_single_group_pace:
            self._eviction_meta[selected[0]] = {}
        else:
            selected_set = set(selected)
            self._eviction_meta.update(
                {key: meta for key, meta in payload if key in selected_set}
            )
        if diagnostic:
            candidate_table = (
                self.eviction_engine.diagnostic_candidate_table(
                    payload,
                    list(selected),
                    current_step=self._step,
                    pressure=self._pace_pressure(),
                )
                if self.policy_mode == "pace"
                and isinstance(self.eviction_engine, PACEEvictionEngine)
                else None
            )
            self._pending_eviction_diagnostic = {
                "payload": diagnostic_payload,
                "signals": signals_by_key,
                "policy_state": policy_state,
                "proposed": list(selected),
                "candidate_table": candidate_table,
                "last_applied_prefix_break_feedback": (
                    self.eviction_engine.last_applied_prefix_break_feedback()
                    if isinstance(self.eviction_engine, PACEEvictionEngine)
                    else None
                ),
                "fallback_reason": None,
                "selection_cpu_ns": time.perf_counter_ns() - started_ns,
            }
        return list(selected)

    @staticmethod
    def _ordered_key_digest(key_ids: list[str]) -> str:
        encoded = json.dumps(
            key_ids,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def record_eviction_decision(
        self,
        *,
        resident_blocks: Iterable[tuple[OffloadKey, BlockStatus]],
        protected: set[OffloadKey],
        candidates: list[tuple[OffloadKey, BlockStatus]],
        selected: list[OffloadKey],
        n: int,
        capacity_blocks: int,
        candidate_limit: int,
        native_scan_window_truncated: bool,
    ) -> str | None:
        """Record one final diagnostic victim decision without changing policy state."""
        if self.metrics_mode != "diagnostic":
            self._pending_eviction_diagnostic = None
            return None
        context = self._pending_eviction_diagnostic or {
            "payload": [],
            "signals": {},
            "policy_state": {
                "snapshot_status": "unavailable",
                "unavailable_reason": "missing_rank_context",
            },
            "proposed": [],
            "candidate_table": None,
            "last_applied_prefix_break_feedback": None,
            "fallback_reason": "missing_rank_context",
            "selection_cpu_ns": None,
        }
        self._pending_eviction_diagnostic = None
        resident_block_list = list(resident_blocks)
        candidate_ids = [self.key_text(key) for key, _block in candidates]
        selected_ids = [self.key_text(key) for key in selected]
        proposed_ids = [self.key_text(key) for key in context["proposed"]]
        fallback_reason = context["fallback_reason"]
        fallback_applied = selected_ids != proposed_ids
        if fallback_applied and fallback_reason is None:
            fallback_reason = "empty_selection"
        signals_by_key: dict[OffloadKey, PolicySignals] = context["signals"]
        signal_snapshots = {
            key: self._policy_signals_snapshot(signals)
            for key, signals in signals_by_key.items()
        }
        if self.policy_mode == "pace":
            for key, _block in candidates:
                state = self._states.get(key)
                snapshot = signal_snapshots.get(key)
                if state is None or snapshot is None:
                    continue
                snapshot.update(
                    {
                        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                        "pace_compiled_only": True,
                        "pace_chain_anchor_recency_clock": (
                            self.eviction_engine.chain_anchor_recency_clock(
                                self.content_id(key),
                                current_step=self._step,
                            )
                        ),
                    }
                )
        resident_rows, native_key_mapping = self._diagnostic_resident_rows(
            resident_blocks=resident_block_list,
            protected=protected,
            candidate_signals=signal_snapshots,
        )
        resident_ids = [
            str(resident["native_key_id"]) for resident in resident_rows
        ]
        eligible_ids = [
            str(resident["native_key_id"])
            for resident in resident_rows
            if resident["eligible"]
        ]
        candidate_window_truncated = len(eligible_ids) > len(candidate_ids)
        producer_invariant_failures: list[str] = []
        if candidate_ids != eligible_ids[: len(candidate_ids)]:
            producer_invariant_failures.append(
                "candidate_window_is_not_eligible_resident_prefix"
            )
        if any(key not in signal_snapshots for key, _block in candidates):
            producer_invariant_failures.append(
                "candidate_policy_signals_missing"
            )
        if any(
            "signal_state_unavailable" in resident["filter_reasons"]
            for resident in resident_rows
        ):
            producer_invariant_failures.append(
                "resident_signal_state_unavailable"
            )
        if any(
            mapping["mapping_status"]
            == "unavailable_no_request_binding"
            for mapping in native_key_mapping
        ):
            producer_invariant_failures.append(
                "native_request_binding_unavailable"
            )
        candidate_signals = []
        for key, meta in context["payload"]:
            dimensions = dict(meta.get("_saver_dim_scores", {}))
            state = self._states.get(key)
            last_request_binding = self._diagnostic_last_request_bindings.get(
                key
            )
            policy_signals = signal_snapshots.get(
                key,
                {
                    "snapshot_status": "unavailable",
                    "unavailable_reason": "missing_rank_context",
                },
            )
            candidate_signals.append(
                {
                    "key_id": self.key_text(key),
                    "policy_signals": policy_signals,
                    "token_start": int(meta.get("token_start", 0)),
                    "token_count": int(meta.get("token_count", self.block_tokens)),
                    "last_access_step": int(meta.get("last_access_step", 0)),
                    "access_count": int(meta.get("access_count", 0)),
                    "ref_count": int(meta.get("ref_count", 0)),
                    "shared_prefix_degree": int(
                        meta.get("shared_prefix_degree", 0)
                    ),
                    "dependent_count": int(meta.get("dependent_count", 0)),
                    "is_complete": bool(meta.get("is_complete", False)),
                    "dimension_scores": dimensions,
                    "score": (
                        float(sum(dimensions.values())) if dimensions else None
                    ),
                    "request_positions": (
                        {
                            request_id: int(position)
                            for request_id, position in sorted(
                                state.request_positions.items()
                            )
                        }
                        if state is not None
                        else {}
                    ),
                    "active_request_ids": (
                        sorted(state.active_requests) if state is not None else []
                    ),
                    "last_request_binding": (
                        {
                            "request_id": last_request_binding[0],
                            "logical_position": last_request_binding[1],
                        }
                        if last_request_binding is not None
                        else None
                    ),
                }
            )
        raw_candidate_table = context.get("candidate_table")
        candidate_table = (
            None
            if raw_candidate_table is None
            else [
                {
                    **{
                        field: value
                        for field, value in table_row.items()
                        if field != "key"
                    },
                    "key_id": self.key_text(table_row["key"]),
                }
                for table_row in raw_candidate_table
            ]
        )
        self._eviction_decision_seq += 1
        decision_ordinal = self._eviction_decision_seq
        decision_id = f"eviction-{decision_ordinal:08d}"
        for key in selected:
            self._eviction_decision_ids[key] = decision_id
        policy_state = context["policy_state"]
        state_digest = hashlib.sha256(
            json.dumps(
                policy_state,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self._record(
            "policy_eviction_decision",
            decision_schema_version=_NATIVE_EVICTION_DECISION_SCHEMA_VERSION,
            reference_snapshot_schema_version=(
                _NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION
            ),
            decision_id=decision_id,
            decision_seq=decision_ordinal - 1,
            policy_mode=self.policy_mode,
            metrics_mode=self.metrics_mode,
            backing_mode=self.backing_mode,
            logical_step=self._step,
            step=self._step,
            requested_victim_keys=int(n),
            required_free_blocks=int(n),
            capacity_blocks=int(capacity_blocks),
            candidate_limit=int(candidate_limit),
            candidate_window_mode="bounded_native_eligible_prefix",
            candidate_window_truncated=bool(candidate_window_truncated),
            native_scan_window_truncated=bool(
                native_scan_window_truncated
            ),
            eligible_candidate_count=len(eligible_ids),
            resident_key_ids=resident_ids,
            resident_order_sha256=self._ordered_key_digest(resident_ids),
            resident_rows=resident_rows,
            native_key_mapping=native_key_mapping,
            candidate_key_ids=candidate_ids,
            candidate_order_sha256=self._ordered_key_digest(candidate_ids),
            candidate_signals=candidate_signals,
            candidate_table=candidate_table,
            last_applied_prefix_break_feedback=context.get(
                "last_applied_prefix_break_feedback"
            ),
            policy_state=policy_state,
            proposed_key_ids=proposed_ids,
            selected_key_ids=selected_ids,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            selection_cpu_ns=context["selection_cpu_ns"],
            state_digest=state_digest,
            policy_state_sha256=state_digest,
            applied_key_ids=None,
            application_status="pending",
            producer_context=self._diagnostic_producer_context(
                capacity_blocks=capacity_blocks
            ),
            producer_invariant_failures=producer_invariant_failures,
            consumer_must_fail_closed=True,
            future_gpu_or_ssd_completion_is_policy_input=False,
        )
        return decision_id

    def record_eviction_decision_closed(
        self,
        *,
        decision_id: str | None,
        selected: list[OffloadKey],
        applied: list[OffloadKey],
    ) -> None:
        """Emit the terminal selected→CPU-eviction closure for one decision."""
        terminal_feedback = {"ghosts": 0, "shadows": 0}
        if isinstance(self.eviction_engine, PACEEvictionEngine):
            terminal_feedback = self.eviction_engine.finalize_eviction_decision(
                selected=selected,
                applied=applied,
            )
            self._record(
                "policy_feedback_transaction_closed",
                policy_mode=self.policy_mode,
                feedback="eviction",
                learner_commit_count=terminal_feedback["ghosts"],
                resident_shadow_count=terminal_feedback["shadows"],
                success=applied == selected,
                decision_id=decision_id,
                future_gpu_or_ssd_completion_is_policy_input=False,
            )
        elif isinstance(
            self.eviction_engine, EvidenceGatedChainSurvivalEngine
        ):
            groups = self._chain_eviction_groups(selected)
            covered_selected = tuple(
                key for group in groups for key in group.physical_keys
            )
            learner_commits = self.eviction_engine.close_eviction_decision(
                self._pending_chain_eviction_generation,
                groups,
                applied,
                selected_physical_keys=selected,
            )
            self._pending_chain_eviction_generation = None
            self._record(
                "policy_feedback_transaction_closed",
                policy_mode=self.policy_mode,
                feedback="eviction",
                learner_commit_count=learner_commits,
                resident_shadow_count=0,
                success=(
                    bool(groups)
                    and len(selected) == len(covered_selected)
                    and set(selected) == set(covered_selected)
                    and applied == selected
                ),
                decision_id=decision_id,
                future_gpu_or_ssd_completion_is_policy_input=False,
            )
        if self.metrics_mode != "diagnostic" or decision_id is None:
            return
        selected_ids = [self.key_text(key) for key in selected]
        applied_ids = [self.key_text(key) for key in applied]
        self._record(
            "policy_eviction_decision_closed",
            decision_schema_version=_NATIVE_EVICTION_DECISION_SCHEMA_VERSION,
            reference_snapshot_schema_version=(
                _NATIVE_REFERENCE_SNAPSHOT_SCHEMA_VERSION
            ),
            decision_id=decision_id,
            policy_mode=self.policy_mode,
            selected_key_ids=selected_ids,
            applied_key_ids=applied_ids,
            selected_order_sha256=self._ordered_key_digest(selected_ids),
            applied_order_sha256=self._ordered_key_digest(applied_ids),
            success=applied_ids == selected_ids,
            application_status=(
                "closed" if applied_ids == selected_ids else "mismatch"
            ),
            future_gpu_or_ssd_completion_is_policy_input=False,
        )

    def record_eviction(
        self,
        key: OffloadKey,
        *,
        applied_index: int | None = None,
        applied_count: int | None = None,
    ) -> None:
        state = self._state(key)
        proposed_meta = self._eviction_meta.pop(key, None)
        learner_proposal_present = proposed_meta is not None
        meta = proposed_meta if proposed_meta is not None else self._meta(state)
        decision_id = self._eviction_decision_ids.pop(key, None)
        if self.metrics_mode == "diagnostic" and decision_id is not None:
            self._record(
                "policy_eviction_applied",
                decision_schema_version=(
                    _NATIVE_EVICTION_DECISION_SCHEMA_VERSION
                ),
                decision_id=decision_id,
                policy_mode=self.policy_mode,
                key_id=self.key_text(key),
                applied_index=applied_index,
                expected_applied_count=applied_count,
                success=True,
                future_gpu_or_ssd_completion_is_policy_input=False,
            )
        learner_staged = False
        learner_committed = False
        if self.learning_enabled and learner_proposal_present:
            assert self.eviction_engine is not None
            if self.ghost_clock_mode == "local_access":
                commit_result = self.eviction_engine.record_eviction(key, meta)
            else:
                commit_result = self.eviction_engine.record_eviction(
                    key,
                    meta,
                    observation_step=self._step,
                )
            learner_staged = commit_result is not False
            learner_committed = (
                learner_staged
                and not isinstance(self.eviction_engine, PACEEvictionEngine)
            )
        state.cpu_resident = False
        self._refresh_backing_reserve_key(key, state)
        state.last_action = "evict"
        state.last_action_success = True
        if (
            self.backing_mode == "deferred"
            and self.should_persist(key)
            and not state.ssd_resident
        ):
            self._record(
                "backing_failopen_drop",
                key_id=self.key_text(key),
                success=True,
                attempts=state.ssd_backing_attempts,
            )
        if self.learning_enabled:
            feedback_fields = {
                "key_id": self.key_text(key),
                "policy_mode": self.policy_mode,
                "feedback": "eviction",
                "success": True,
                "learner_staged": learner_staged,
                "learner_committed": learner_committed,
                "learner_proposal_present": learner_proposal_present,
                "dimension_scores": meta.get("_saver_dim_scores", {}),
            }
            if self.policy_mode == "pace":
                feedback_fields.update(
                    {
                        "ghost_feedback_scope": "logical_content",
                        "logical_content_id": self.content_id(key).hex(),
                    }
                )
            if decision_id is not None:
                feedback_fields["decision_id"] = decision_id
            self._record("policy_feedback", **feedback_fields)

    def reset(self) -> None:
        self.emit_feature_summary()
        self._states.clear()
        self._keys_by_text.clear()
        self._keys_by_content.clear()
        self._request_keys.clear()
        self._active_request_ids.clear()
        self._lookup_order.clear()
        self._request_positions.clear()
        self._ready_accesses.clear()
        self._pace_ready_feedback_contents.clear()
        self._pace_ready_group_observations.clear()
        self._store_decisions.clear()
        self._eviction_meta.clear()
        self._eviction_decision_ids.clear()
        self._diagnostic_last_request_bindings.clear()
        self._pending_eviction_diagnostic = None
        self._urgent_backing.clear()
        self._backed_cpu_keys.clear()
        self._inflight_cpu_backing_keys.clear()
        self._recompute_profiles.clear()
        self._feature_stats.clear()
        self._pace_recent_miss_pressure = None
        self._pace_pressure_samples = 0
        self._pace_cpu_group_observations.clear()
        self._pace_cpu_sampled_contents.clear()
        self._pace_incomplete_pressure_observations = 0
        self._pace_prefix_break_tracker.clear()
        self._pace_prefix_break_generations.clear()
        self._chain_generations.clear()
        self._chain_current_generation = None
        self._pending_chain_eviction_generation = None
        reset_key_history = getattr(self.engine, "reset_key_history", None)
        if callable(reset_key_history):
            reset_key_history()
        if self.eviction_engine is not None:
            reset_eviction_engine = getattr(self.eviction_engine, "reset", None)
            if callable(reset_eviction_engine):
                reset_eviction_engine()
            else:
                self.eviction_engine.ghosts.clear()

    def feature_summary(self) -> dict[str, dict[str, float]]:
        result = {}
        for name, values in self._feature_stats.items():
            count = values["count"]
            result[name] = {
                "count": count,
                "available": values["available"],
                "nonzero": values["nonzero"],
                "min": values["min"] if values["available"] else 0.0,
                "max": values["max"] if values["available"] else 0.0,
                "mean": (
                    values["sum"] / values["available"]
                    if values["available"]
                    else 0.0
                ),
            }
        return result

    def emit_feature_summary(self) -> None:
        summary = self.feature_summary()
        if summary:
            self._record("policy_feature_summary", features=summary)

    def _accumulate(self, signals: PolicySignals) -> None:
        fields = (
            "token_start",
            "token_count",
            "access_count",
            "reuse_count",
            "request_seen_count",
            "recency_steps",
            "is_complete",
            "active_request_count",
            "shared_prefix_degree",
            "dependent_count",
            "ref_count",
            "cpu_resident",
            "ssd_resident",
            "cpu_pressure",
            "ssd_pressure",
            "pending_ssd_jobs",
            "pending_ssd_read_jobs",
            "pending_ssd_write_jobs",
            "pending_ssd_write_bytes",
            "max_pending_ssd_write_jobs",
            "max_pending_ssd_write_bytes",
            "ssd_store_cost_us",
            "recompute_cost_us",
            "load_cost_us",
            "apc_tokens",
        )
        for name in fields:
            value = getattr(signals, name)
            stats = self._feature_stats.setdefault(
                name,
                {
                    "count": 0.0,
                    "available": 0.0,
                    "nonzero": 0.0,
                    "min": float("inf"),
                    "max": float("-inf"),
                    "sum": 0.0,
                },
            )
            stats["count"] += 1
            if value is None:
                continue
            number = float(value)
            stats["available"] += 1
            stats["nonzero"] += int(number != 0.0)
            stats["min"] = min(stats["min"], number)
            stats["max"] = max(stats["max"], number)
            stats["sum"] += number

    def _record_decision(
        self,
        key: OffloadKey,
        decision: SAVERDecision,
        signals: PolicySignals,
        *,
        request_id: str | None = None,
    ) -> None:
        unavailable = [
            name
            for name in (
                "cpu_pressure",
                "ssd_pressure",
                "pending_ssd_jobs",
                "pending_ssd_read_jobs",
                "pending_ssd_write_jobs",
                "pending_ssd_write_bytes",
                "max_pending_ssd_write_jobs",
                "max_pending_ssd_write_bytes",
                "ssd_store_cost_us",
                "recompute_cost_us",
                "load_cost_us",
                "apc_tokens",
            )
            if getattr(signals, name) is None
        ]
        fields: dict[str, Any] = {
            "key_id": self.key_text(key),
            "action": decision.action,
            "accepted": decision.admit,
            "target_tier": (decision.target_tier.name if decision.target_tier else "none"),
            "backing_tier": (
                decision.backing_tier.name if decision.backing_tier else "none"
            ),
            "score": decision.score,
            "reason": decision.reason,
            "recompute_cost_us": signals.recompute_cost_us,
            "load_cost_us": signals.load_cost_us,
            "metadata": decision.metadata,
            "unavailable_fields": unavailable,
        }
        if request_id:
            fields["request_id"] = request_id
        self._record("policy_decision", **fields)

    def _record(self, event: str, **fields: Any) -> None:
        if self.metrics is not None:
            self.metrics.record(event, **fields)

    def _weight_snapshot(self) -> dict[str, Any]:
        if self.eviction_engine is None:
            return {}
        if isinstance(self.eviction_engine, PACEEvictionEngine):
            return {
                "pace": self.eviction_engine.weight_snapshot(
                    self._pace_pressure()
                )
            }
        return {
            f"group_{index}": self.eviction_engine.ftrl.get_weights(index).tolist()
            for index in range(self.eviction_engine.ftrl.num_groups)
        }

    @staticmethod
    def _meta(state: _SignalState) -> dict[str, Any]:
        return {
            "token_start": state.token_start,
            "token_count": state.token_count,
            "last_access_step": state.last_access_step,
            "access_count": state.access_count,
            "reuse_count": state.reuse_count,
            "ref_count": 0,
            "shared_prefix_degree": max(0, len(state.active_requests) - 1),
            "dependent_count": state.dependent_count,
            "is_complete": state.finished_owners > 0 and not state.active_requests,
        }

    def _pace_candidate_meta(
        self,
        key: OffloadKey,
        state: _SignalState,
    ) -> dict[str, Any]:
        """Return only the compiled fields consumed by the PACE hot path."""

        if not isinstance(self.eviction_engine, PACEEvictionEngine):
            raise RuntimeError("PACE candidate metadata requires PACE engine")
        return {
            "last_access_step": state.last_access_step,
            "logical_content_id": self.content_id(key),
            "group_index": int(get_offload_group_idx(key)),
            "expected_kv_groups": int(self.expected_kv_groups),
            "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
            "pace_compiled_only": True,
            "pace_chain_anchor_recency_clock": (
                self.eviction_engine.chain_anchor_recency_clock(
                    self.content_id(key), current_step=self._step
                )
            ),
        }


class SAVERAdvisoryCachePolicy(CachePolicy):
    """SAVER ranking with deterministic LRU as the safety fallback."""

    def __init__(
        self,
        cache_capacity: int,
        coordinator: SAVERPolicyCoordinator | None = None,
    ) -> None:
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()
        self.coordinator = coordinator or SAVERPolicyCoordinator(block_tokens=16)
        self.cache_capacity = int(cache_capacity)
        self._pending_tier_joint_plan: TierJointPlan | None = None
        self._pending_tier_joint_request_id: str | None = None
        self._pending_tier_exchange_plan: TierExchangePlan | None = None

    def stage_tier_joint_plan_once(
        self, plan: TierJointPlan, *, request_id: str
    ) -> None:
        """Arm an exact advisory victim set for the next ``evict`` call."""

        if self._pending_tier_joint_plan is not None:
            raise RuntimeError("a tier-joint eviction plan is already pending")
        if plan.required_victims <= 0:
            raise ValueError("a pending tier-joint plan must name victims")
        self._pending_tier_joint_plan = plan
        self._pending_tier_joint_request_id = request_id

    def discard_tier_joint_plan(self) -> None:
        """Remove an unconsumed one-shot plan after its store callback."""

        self._pending_tier_joint_plan = None
        self._pending_tier_joint_request_id = None

    def stage_tier_exchange_plan_once(self, plan: TierExchangePlan) -> None:
        """Arm the exchange planner's exact victims for the next eviction."""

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
        self.coordinator.mark_cpu_resident(key, True)

    def remove(self, key: OffloadKey) -> None:
        del self.blocks[key]
        self.coordinator.mark_cpu_resident(key, False)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        key_list = list(keys)
        for key in reversed(key_list):
            if key in self.blocks:
                self.blocks.move_to_end(key)

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        pending_plan = self._pending_tier_joint_plan
        pending_request_id = self._pending_tier_joint_request_id
        pending_exchange = self._pending_tier_exchange_plan
        self._pending_tier_joint_plan = None
        self._pending_tier_joint_request_id = None
        self._pending_tier_exchange_plan = None
        exact_plan = pending_exchange if pending_exchange is not None else pending_plan
        if n == 0:
            return [] if exact_plan is None else None
        self.coordinator.update_cpu_pressure(
            len(self.blocks) / max(1, self.cache_capacity)
        )
        candidate_limit = (
            64 if exact_plan is not None else max(64, 4 * n)
        )
        diagnostic = self.coordinator.metrics_mode == "diagnostic"
        resident_window = (
            tuple(islice(self.blocks.items(), candidate_limit))
            if exact_plan is not None
            else None
        )
        candidates: list[tuple[OffloadKey, BlockStatus]] = []
        scan = (
            resident_window
            if resident_window is not None
            else self.blocks.items()
        )
        for key, block in scan:
            if block.ref_cnt != 0 or key in protected:
                continue
            candidates.append((key, block))
            if pending_plan is None and len(candidates) >= candidate_limit + int(
                diagnostic
            ):
                break
        candidate_window_truncated = (
            len(self.blocks) > candidate_limit
            if exact_plan is not None
            else len(candidates) > candidate_limit
        )
        if candidate_window_truncated:
            candidates = candidates[:candidate_limit]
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
                needed = n - len(safe)
                unbacked = [
                    key for key, _block in candidates if key not in safe_keys
                ][:needed]
                self.coordinator.request_urgent_backing(unbacked)
                return None
            candidates = safe
        if exact_plan is not None:
            selected = list(exact_plan.victim_keys)
            candidate_keys = {key for key, _block in candidates}
            if (
                exact_plan.required_victims != n
                or len(set(selected)) != n
                or any(key not in candidate_keys for key in selected)
            ):
                return None
            if pending_exchange is None and pending_request_id is None:
                return None
        else:
            selected = self.coordinator.rank_eviction_candidates(candidates, n)
            if not selected:
                selected = [key for key, _ in candidates[:n]]
        bound_generation = (
            self.coordinator.bind_tier_joint_eviction_decision(
                pending_request_id
            )
            if (
                pending_exchange is None
                and pending_plan is not None
                and pending_request_id is not None
            )
            else None
        )
        if (
            pending_exchange is None
            and pending_plan is not None
            and bound_generation is None
        ):
            return None
        try:
            decision_id = (
                None
                if pending_exchange is not None
                else self.coordinator.record_eviction_decision(
                    resident_blocks=(
                        resident_window
                        if resident_window is not None
                        else self.blocks.items()
                    ),
                    protected=protected,
                    candidates=candidates,
                    selected=selected,
                    n=n,
                    capacity_blocks=self.cache_capacity,
                    candidate_limit=candidate_limit,
                    native_scan_window_truncated=candidate_window_truncated,
                )
            )
            victims = [(key, self.blocks[key]) for key in selected]
            applied: list[OffloadKey] = []
            for applied_index, (key, _) in enumerate(victims):
                del self.blocks[key]
                self.coordinator.record_eviction(
                    key,
                    applied_index=applied_index,
                    applied_count=len(victims),
                )
                applied.append(key)
            if pending_exchange is None:
                self.coordinator.record_eviction_decision_closed(
                    decision_id=decision_id,
                    selected=selected,
                    applied=applied,
                )
            return victims
        except Exception:
            if bound_generation is not None:
                self.coordinator.abort_tier_joint_eviction_decision(
                    bound_generation
                )
            raise

    def clear(self) -> None:
        self._pending_tier_joint_plan = None
        self._pending_tier_joint_request_id = None
        self._pending_tier_exchange_plan = None
        self.blocks.clear()
        self.coordinator.reset()
