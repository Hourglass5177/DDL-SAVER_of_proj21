"""Feedback-compiled pressure-adaptive prefix eviction engine.

Selection only records a proposal.  The Ghost ledger changes after a real
eviction; later real recalls stage credit that updates the negative-entropy
multiplicative-weight learner only when its request chain closes cleanly.
Expired feedback remains censored.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Iterable, Mapping, NamedTuple

from src.saver.scoring.pace_learner import (
    PACE_ACCESS_PREFIX_HIT,
    PACE_ACCESS_ROLES,
    PACE_ACCESS_SCATTER_HIT,
    PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX,
    PACE_COMPILED_STATE_CONTRACT,
    PACE_EXPERTS,
    PACE_LRU_BYPASS_PRESSURE,
    PACE_PREFIX_BREAK_CLASSES,
    PACE_PREFIX_BREAK_TRACKER_CAP,
    PACE_PREFIX_BREAK_UNKNOWN,
    PACE_SCORING_CONTRACT,
    PACEChainCreditLedger,
    PACECompiledWeights,
    PACEExpertProposals,
    PACEExpertSelector,
    PACEGhostTracker,
    PACEResidentShadowTracker,
    PACEProposalCandidate,
    PACEPressureEpisodeTracker,
    PACEChainAnchorRecencyTracker,
    PressureAdaptiveExpertWeights,
    build_expert_proposals,
    build_single_victim_expert_proposals,
)
from src.saver.storage.base import Tier


class _PendingEviction(NamedTuple):
    logical_key: Any
    pressure: float
    selected_expert: str | None
    observation_step: int
    episode_generation: int


class _PendingExpertDecision(NamedTuple):
    proposals: PACEExpertProposals
    selected_expert: str
    selected_logical_keys: tuple[Any, ...]
    selected_physical_keys: tuple[Any, ...]
    logical_group_sizes: tuple[tuple[Any, int], ...]


class _GroupState:
    __slots__ = (
        "logical_key",
        "first_index",
        "physical_keys",
        "expected_groups",
        "seen_groups",
        "chain_anchor_recency_clock",
    )

    def __init__(
        self,
        logical_key: Any,
        first_index: int,
        physical_key: Any,
        expected_groups: int,
        group_index: int,
        chain_anchor_recency_clock: int,
    ) -> None:
        self.logical_key = logical_key
        self.first_index = first_index
        self.physical_keys = [physical_key]
        self.expected_groups = expected_groups
        self.seen_groups = 1 << group_index
        self.chain_anchor_recency_clock = chain_anchor_recency_clock


class PACEEvictionEngine:
    """Bounded chain-clock selection with transactional Ghost feedback."""

    algorithm = (
        "ghost_guided_negative_entropy_regularized_multiplicative_weights_"
        "bilateral_resident_shadow_chain_anchor_recency"
    )
    selection_contract = (
        "fixed_window_chain_anchor_recency_two_proposals_"
        "terminal_feedback.v10"
    )
    ghost_key_scope = "logical_content"
    scoring_contract = PACE_SCORING_CONTRACT
    compiled_state_contract = PACE_COMPILED_STATE_CONTRACT
    snapshot_version = 10

    def __init__(
        self,
        *,
        ghost_max_registry: int = 512,
        ghost_feedback_half_life_steps: float = 64.0,
        ghost_min_feedback_weight: float = 0.01,
        shadow_max_registry: int = 512,
        shadow_feedback_half_life_steps: float = 64.0,
        shadow_min_feedback_weight: float = 0.01,
        lru_bypass_pressure: float = PACE_LRU_BYPASS_PRESSURE,
        chain_anchor_recency_max_entries: int = 65_536,
        chain_anchor_recency_max_pending_chains: int = (
            PACE_PREFIX_BREAK_TRACKER_CAP
        ),
        chain_anchor_recency_max_pending_observations: int = (
            PACE_PREFIX_BREAK_TRACKER_CAP
        ),
    ) -> None:
        if (
            not math.isfinite(lru_bypass_pressure)
            or not 0.0 <= lru_bypass_pressure <= 1.0
        ):
            raise ValueError("lru_bypass_pressure must be finite and in [0, 1]")
        self.learner = PressureAdaptiveExpertWeights()
        self.ghosts = PACEGhostTracker(
            max_registry=ghost_max_registry,
            feedback_half_life_steps=ghost_feedback_half_life_steps,
            min_feedback_weight=ghost_min_feedback_weight,
        )
        self.shadows = PACEResidentShadowTracker(
            max_registry=shadow_max_registry,
            feedback_half_life_steps=shadow_feedback_half_life_steps,
            min_feedback_weight=shadow_min_feedback_weight,
        )
        self.pressure_episodes = PACEPressureEpisodeTracker(
            high_threshold=lru_bypass_pressure
        )
        self.chain_credit = PACEChainCreditLedger(
            high_threshold=lru_bypass_pressure
        )
        self.selector = PACEExpertSelector()
        self.chain_anchor_recency = PACEChainAnchorRecencyTracker(
            max_entries=chain_anchor_recency_max_entries,
            max_pending_chains=chain_anchor_recency_max_pending_chains,
            max_pending_observations=(
                chain_anchor_recency_max_pending_observations
            ),
        )
        self.lru_bypass_pressure = float(lru_bypass_pressure)
        self._lock = threading.RLock()
        self._pending_evictions: dict[Any, _PendingEviction] = {}
        self._applied_physical_evictions: dict[Any, _PendingEviction] = {}
        self._committed_logical_evictions: set[Any] = set()
        self._pending_expert_decision: _PendingExpertDecision | None = None
        self._selection_count = 0
        self._fallback_count = 0
        self._lru_bypass_count = 0
        self._current_step = 0
        self._last_applied_prefix_break_feedback: dict[str, Any] | None = None

    @staticmethod
    def _bounded_pressure(value: Any) -> float:
        if value is None:
            return 0.5
        try:
            pressure = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(pressure):
            return 0.0
        return min(1.0, max(0.0, pressure))

    @staticmethod
    def _strict_nonnegative_int(value: Any, name: str) -> int:
        if type(value) is not int:
            raise ValueError(f"PACE {name} must be an integer")
        if value < 0:
            raise ValueError(f"PACE {name} must be non-negative")
        return value

    def compiled_weights(self, pressure: float | None) -> PACECompiledWeights:
        """Public allocation-free interface for caller-precompiled expert weights."""

        with self._lock:
            return self.learner.compiled_weights(self._bounded_pressure(pressure))

    @staticmethod
    def _logical_geometry(
        physical_key: Any,
        metadata: Mapping[str, Any],
    ) -> tuple[Any, int, int]:
        logical_key = metadata.get("logical_content_id", physical_key)
        try:
            hash(logical_key)
            hash(physical_key)
        except TypeError as exc:
            raise ValueError("PACE physical/logical keys must be hashable") from exc
        expected_groups = PACEEvictionEngine._strict_nonnegative_int(
            metadata.get("expected_kv_groups", 1),
            "expected_kv_groups",
        )
        if expected_groups <= 0:
            raise ValueError("PACE expected_kv_groups must be positive")
        group_index = PACEEvictionEngine._strict_nonnegative_int(
            metadata.get("group_index", 0),
            "group_index",
        )
        if group_index >= expected_groups:
            raise ValueError("PACE physical group index is outside geometry")
        return logical_key, expected_groups, group_index

    def _record_proposal(
        self,
        physical_key: Any,
        logical_key: Any,
        *,
        pressure: float,
        selected_expert: str | None,
        step: int,
    ) -> None:
        self._pending_evictions[physical_key] = _PendingEviction(
            logical_key,
            pressure,
            selected_expert,
            step,
            self.pressure_episodes.current_generation,
        )

    def _candidate_anchor_recency_clock(
        self,
        logical_key: Any,
        metadata: Mapping[str, Any],
        *,
        current_step: int,
    ) -> int:
        legacy_fields = {
            "pace_protection",
            "pace_recency_tier",
            "pace_reuse_tier",
            "pace_frontier_tier",
            "pace_compiled_raw_state",
        }
        if any(field in metadata for field in legacy_fields):
            raise ValueError("PACE legacy compiled candidate state is read-only")
        supplied = metadata.get("pace_chain_anchor_recency_clock")
        if supplied is None:
            if any(
                field in metadata
                for field in (
                    "pace_compiled_contract",
                    "pace_compiled_only",
                )
            ):
                raise ValueError(
                    "PACE compiled chain anchor recency clock is missing"
                )
            return self.chain_anchor_recency.recency_clock(
                logical_key, step=current_step
            )
        if metadata.get("pace_compiled_contract") != PACE_COMPILED_STATE_CONTRACT:
            raise ValueError("PACE compiled candidate identity is invalid")
        if (
            metadata.get("pace_compiled_only") is not True
            or type(supplied) is not int
            or not 0 <= supplied <= PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX
        ):
            raise ValueError(
                "PACE compiled chain anchor recency clock is invalid"
            )
        if any(
            field in metadata
            for field in (
                "access_count",
                "reuse_count",
                "token_start",
                "token_count",
                "shared_prefix_degree",
                "dependent_count",
                "is_complete",
                "position_known",
            )
        ):
            raise ValueError("PACE compiled-only candidate contains raw state")
        return supplied

    def _select_single_victim_fast(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        *,
        compiled: PACECompiledWeights,
        pressure: float,
        step: int,
    ) -> list[Any]:
        """Single scan over the common n=1, one-group production window."""

        def proposal_rows():
            for physical_key, metadata in candidates:
                logical_key, expected_groups, group_index = self._logical_geometry(
                    physical_key, metadata
                )
                if expected_groups != 1 or group_index != 0:
                    raise ValueError("PACE fast path requires one complete group")
                yield (
                    (physical_key, logical_key),
                    self._candidate_anchor_recency_clock(
                        logical_key, metadata, current_step=step
                    ),
                    1,
                )

        pair_proposals = build_single_victim_expert_proposals(
            proposal_rows(), required_size=1
        )
        selected_expert = self.selector.choose_compiled(
            pair_proposals,
            pressure=pressure,
            compiled=compiled,
        )
        selected_pair = pair_proposals.for_expert(selected_expert)[0]
        physical_key, logical_key = selected_pair
        responsible = pair_proposals.responsible_expert(
            selected_pair, selected_expert=selected_expert
        )
        self._record_proposal(
            physical_key,
            logical_key,
            pressure=pressure,
            selected_expert=responsible,
            step=step,
        )
        proposals = PACEExpertProposals(
            tuple(pair[1] for pair in pair_proposals.recency),
            tuple(
                pair[1]
                for pair in pair_proposals.chain_anchor_recency
            ),
        )
        self._pending_expert_decision = _PendingExpertDecision(
            proposals,
            selected_expert,
            (logical_key,),
            (physical_key,),
            ((logical_key, 1),),
        )
        return [physical_key]

    def _select_two_proposals(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        *,
        compiled: PACECompiledWeights,
        pressure: float,
        step: int,
    ) -> list[Any]:
        """Generic O(window) path for n>1 or multiple physical groups."""

        groups: dict[Any, _GroupState] = {}
        physical_seen: set[Any] = set()
        for index, (physical_key, metadata) in enumerate(candidates):
            logical_key, expected_groups, group_index = self._logical_geometry(
                physical_key, metadata
            )
            if physical_key in physical_seen:
                raise ValueError("PACE candidate window repeats a physical key")
            physical_seen.add(physical_key)
            anchor_clock = self._candidate_anchor_recency_clock(
                logical_key, metadata, current_step=step
            )
            group = groups.get(logical_key)
            if group is None:
                groups[logical_key] = _GroupState(
                    logical_key,
                    index,
                    physical_key,
                    expected_groups,
                    group_index,
                    anchor_clock,
                )
                continue
            if group.expected_groups != expected_groups:
                raise ValueError("PACE logical group changes expected geometry")
            group_bit = 1 << group_index
            if group.seen_groups & group_bit:
                raise ValueError("PACE logical group repeats a physical group index")
            group.seen_groups |= group_bit
            group.physical_keys.append(physical_key)
            if group.chain_anchor_recency_clock != anchor_clock:
                raise ValueError(
                    "PACE logical group changes chain anchor recency clock"
                )

        complete_groups = tuple(
            group
            for group in groups.values()
            if len(group.physical_keys) == group.expected_groups
            and group.seen_groups == (1 << group.expected_groups) - 1
        )
        proposals = build_expert_proposals(
            tuple(
                PACEProposalCandidate(
                    group.logical_key,
                    group.expected_groups,
                    group.chain_anchor_recency_clock,
                )
                for group in complete_groups
            ),
            required_size=n,
        )
        if any(
            sum(groups[key].expected_groups for key in proposal) != n
            for proposal in (
                proposals.recency,
                proposals.chain_anchor_recency,
            )
        ):
            raise ValueError(
                "PACE cannot compose exact physical n from complete logical groups"
            )
        selected_expert = self.selector.choose_compiled(
            proposals,
            pressure=pressure,
            compiled=compiled,
        )
        selected_logical = proposals.for_expert(selected_expert)
        responsibility = proposals.responsibility(
            selected_expert=selected_expert
        )
        chosen_physical: set[Any] = set()
        for logical_key in selected_logical:
            group = groups[logical_key]
            chosen_physical.update(group.physical_keys)
        if len(chosen_physical) != n:
            raise ValueError(
                "PACE cannot compose exact physical n from complete logical groups"
            )

        selected: list[Any] = []
        for physical_key, metadata in candidates:
            if physical_key not in chosen_physical:
                continue
            logical_key = metadata.get("logical_content_id", physical_key)
            self._record_proposal(
                physical_key,
                logical_key,
                pressure=pressure,
                selected_expert=responsibility.get(logical_key),
                step=step,
            )
            selected.append(physical_key)
        self._pending_expert_decision = _PendingExpertDecision(
            proposals,
            selected_expert,
            tuple(selected_logical),
            tuple(selected),
            tuple(
                (logical_key, groups[logical_key].expected_groups)
                for logical_key in selected_logical
            ),
        )
        return selected

    def select_trusted_single_group_victim(
        self,
        candidates: Iterable[tuple[Any, Any]],
        *,
        candidate_count: int,
        current_step: int,
        pressure: float | None,
    ) -> list[Any]:
        """Select one victim from adapter-owned one-group LRU pairs.

        The production adapter has already bounded the window, established one
        complete KV group, and converted every physical key to its causal
        logical content key.  Keep the strict Mapping path for diagnostics and
        native reconstruction; this path performs only the shared semantic
        scan and transaction staging.
        """

        if type(candidate_count) is not int or candidate_count < 0:
            raise ValueError("PACE trusted candidate count is invalid")
        if candidate_count > 64:
            raise ValueError("PACE candidate window exceeds max(64, 4*n)")
        step = self._strict_nonnegative_int(current_step, "current_step")
        observed_pressure = self._bounded_pressure(pressure)
        with self._lock:
            self._current_step = max(self._current_step, step)
            self.pressure_episodes.observe(observed_pressure)
            self._pending_evictions.clear()
            self._applied_physical_evictions.clear()
            self._committed_logical_evictions.clear()
            self._pending_expert_decision = None
            if candidate_count == 0:
                return []

            generation = self.chain_anchor_recency._current_generation(step)
            recency_physical: Any | None = None
            recency_logical: Any | None = None
            coverage_physical: Any | None = None
            coverage_logical: Any | None = None
            lowest_coverage = PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX + 1
            observed_count = 0
            for physical_key, logical_key in candidates:
                observed_count += 1
                if observed_count > candidate_count:
                    raise ValueError("PACE trusted candidate count changed")
                if recency_physical is None:
                    recency_physical = physical_key
                    recency_logical = logical_key
                tier = self.chain_anchor_recency._recency_clock_at_generation(
                    logical_key, generation
                )
                if tier < lowest_coverage:
                    lowest_coverage = tier
                    coverage_physical = physical_key
                    coverage_logical = logical_key
            if (
                observed_count != candidate_count
                or recency_physical is None
                or recency_logical is None
                or coverage_physical is None
                or coverage_logical is None
            ):
                raise ValueError("PACE trusted candidate window is incomplete")

            proposals = PACEExpertProposals(
                (recency_logical,), (coverage_logical,)
            )
            compiled = self.learner.compiled_weights(observed_pressure)
            selected_expert = self.selector.choose_compiled(
                proposals,
                pressure=observed_pressure,
                compiled=compiled,
            )
            if selected_expert == "recency":
                physical_key = recency_physical
                logical_key = recency_logical
            else:
                physical_key = coverage_physical
                logical_key = coverage_logical
            responsible = (
                None
                if recency_logical == coverage_logical
                else selected_expert
            )
            self._record_proposal(
                physical_key,
                logical_key,
                pressure=observed_pressure,
                selected_expert=responsible,
                step=step,
            )
            self._pending_expert_decision = _PendingExpertDecision(
                proposals,
                selected_expert,
                (logical_key,),
                (physical_key,),
                ((logical_key, 1),),
            )
            if observed_pressure <= self.lru_bypass_pressure:
                self._lru_bypass_count += 1
            self._selection_count += 1
            return [physical_key]

    def select_victims(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        n: int,
        tier: Tier,
        finished_ids: set[Any] | None = None,
        *,
        current_step: int | None = None,
        pressure: float | None = None,
        compiled_weights: PACECompiledWeights | Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Return exactly ``n`` physical proposals from the supplied LRU window."""

        del tier, finished_ids
        step = (
            0
            if current_step is None
            else self._strict_nonnegative_int(current_step, "current_step")
        )
        observed_pressure = self._bounded_pressure(pressure)
        with self._lock:
            self._current_step = max(self._current_step, step)
            self.pressure_episodes.observe(observed_pressure)
            self._pending_evictions.clear()
            self._applied_physical_evictions.clear()
            self._committed_logical_evictions.clear()
            self._pending_expert_decision = None
            if n <= 0:
                return []
            if len(candidates) < n:
                return []
            if len(candidates) > max(64, 4 * n):
                raise ValueError("PACE candidate window exceeds max(64, 4*n)")
            if compiled_weights is None:
                compiled = self.learner.compiled_weights(observed_pressure)
            elif isinstance(compiled_weights, Mapping):
                compiled = PACECompiledWeights.from_snapshot(compiled_weights)
            else:
                compiled = compiled_weights
            expected_compiled = self.learner.compiled_weights(observed_pressure)
            if compiled is not expected_compiled:
                self.learner.validate_compiled_weights(
                    compiled, pressure=observed_pressure
                )
                if compiled != expected_compiled:
                    raise ValueError(
                        "PACE compiled weights do not close learner state"
                    )

            selected = (
                self._select_single_victim_fast(
                    candidates,
                    compiled=compiled,
                    pressure=observed_pressure,
                    step=step,
                )
                if n == 1
                and candidates[0][1].get("expected_kv_groups", 1) == 1
                else self._select_two_proposals(
                    candidates,
                    n,
                    compiled=compiled,
                    pressure=observed_pressure,
                    step=step,
                )
            )
            if len(selected) != n:
                self._pending_evictions.clear()
                self._applied_physical_evictions.clear()
                self._pending_expert_decision = None
                self._fallback_count += 1
                return []
            if observed_pressure <= self.lru_bypass_pressure:
                self._lru_bypass_count += 1
            self._selection_count += 1
            return selected

    def record_eviction(
        self,
        block_id: Any,
        metadata: dict[str, Any] | None = None,
        *,
        observation_step: int | None = None,
    ) -> bool:
        """Stage one physical application; terminal close publishes feedback."""

        del metadata
        with self._lock:
            proposal = self._pending_evictions.pop(block_id, None)
            if proposal is None:
                return False
            logical_key = proposal.logical_key
            self._committed_logical_evictions.add(logical_key)
            self.shadows.censor(logical_key, reason="actual_eviction")
            effective_step = (
                max(0, int(observation_step))
                if observation_step is not None
                else proposal.observation_step
            )
            self._applied_physical_evictions[block_id] = _PendingEviction(
                proposal.logical_key,
                proposal.pressure,
                proposal.selected_expert,
                effective_step,
                proposal.episode_generation,
            )
            return True

    def finalize_eviction_decision(
        self,
        *,
        selected: Iterable[Any],
        applied: Iterable[Any],
        fallback_reason: str | None = None,
    ) -> dict[str, int]:
        """Publish bilateral feedback only after an exact terminal close."""

        selected_keys = tuple(selected)
        applied_keys = tuple(applied)
        with self._lock:
            decision = self._pending_expert_decision
            exact = bool(
                decision is not None
                and fallback_reason is None
                and selected_keys == decision.selected_physical_keys
                and applied_keys == selected_keys
                and set(applied_keys) == set(self._applied_physical_evictions)
            )
            if exact and decision is not None:
                expected_sizes = dict(decision.logical_group_sizes)
                applied_sizes: dict[Any, int] = {}
                for proposal in self._applied_physical_evictions.values():
                    applied_sizes[proposal.logical_key] = (
                        applied_sizes.get(proposal.logical_key, 0) + 1
                    )
                exact = all(
                    applied_sizes.get(logical_key) == expected_size
                    for logical_key, expected_size in expected_sizes.items()
                )
            ghosts = 0
            shadows = 0
            if exact and decision is not None:
                selected_plan = set(
                    decision.proposals.for_expert(decision.selected_expert)
                )
                alternative_expert = next(
                    expert
                    for expert in PACE_EXPERTS
                    if expert != decision.selected_expert
                )
                alternative_plan = set(
                    decision.proposals.for_expert(alternative_expert)
                )
                by_logical: dict[Any, _PendingEviction] = {}
                for proposal in self._applied_physical_evictions.values():
                    by_logical.setdefault(proposal.logical_key, proposal)
                for logical_key in selected_plan - alternative_plan:
                    proposal = by_logical.get(logical_key)
                    if proposal is None or proposal.selected_expert is None:
                        continue
                    self.ghosts.record_eviction(
                        logical_key,
                        pressure=proposal.pressure,
                        selected_expert=proposal.selected_expert,
                        observation_step=proposal.observation_step,
                        episode_generation=proposal.episode_generation,
                    )
                    ghosts += 1
                if by_logical:
                    terminal = next(iter(by_logical.values()))
                    for logical_key in alternative_plan - selected_plan:
                        self.shadows.record(
                            logical_key,
                            expert=alternative_expert,
                            pressure=terminal.pressure,
                            observation_step=terminal.observation_step,
                            episode_generation=terminal.episode_generation,
                        )
                        shadows += 1
            self._pending_evictions.clear()
            self._applied_physical_evictions.clear()
            self._committed_logical_evictions.clear()
            self._pending_expert_decision = None
            return {"ghosts": ghosts, "shadows": shadows}

    def discard_pending_proposals(self) -> None:
        with self._lock:
            self._pending_evictions.clear()
            self._applied_physical_evictions.clear()
            self._committed_logical_evictions.clear()
            self._pending_expert_decision = None

    def stage_access_role(
        self,
        block_id: Any,
        *,
        token_start: int,
        access_role: str,
        observation_step: int,
        chain_generation: int,
    ) -> bool:
        """Stage one completed prefix/scatter result for chain commit."""

        if access_role not in PACE_ACCESS_ROLES:
            raise ValueError("PACE access role is invalid")
        step = self._strict_nonnegative_int(
            observation_step, "access_role_observation_step"
        )
        with self._lock:
            self._current_step = max(self._current_step, step)
            coverage_staged = self.chain_anchor_recency.stage(
                chain_generation,
                block_id,
                token_start=token_start,
                access_role=access_role,
            )
            shadow_staged = False
            if access_role == PACE_ACCESS_PREFIX_HIT:
                shadow = self.shadows.recall_prefix_hit(
                    block_id, current_step=step
                )
                if shadow is not None:
                    self.chain_credit.stage_loss(
                        chain_generation,
                        expert=str(shadow["expert"]),
                        feedback_scale=float(shadow["feedback_scale"]),
                        pressure=float(shadow["pressure"]),
                        eviction_episode_generation=int(
                            shadow["eviction_episode_generation"]
                        ),
                        source="resident_shadow",
                    )
                    shadow_staged = True
            elif access_role == PACE_ACCESS_SCATTER_HIT:
                self.shadows.censor(block_id, reason="scatter_hit")
            else:
                self.shadows.censor(block_id, reason="unknown")
            return coverage_staged or shadow_staged

    def chain_anchor_recency_clock(
        self,
        block_id: Any,
        *,
        current_step: int,
    ) -> int:
        step = self._strict_nonnegative_int(
            current_step, "chain_anchor_recency_current_step"
        )
        with self._lock:
            return self.chain_anchor_recency.recency_clock(
                block_id, step=step
            )

    def on_access(
        self,
        block_id: Any,
        metadata: dict[str, Any] | None = None,
        *,
        current_step: int | None = None,
    ) -> bool:
        """Stage chain credit only on a real recall of a committed Ghost."""

        feedback_class = (
            PACE_PREFIX_BREAK_UNKNOWN
            if metadata is None
            else metadata.get(
                "prefix_break_recall", PACE_PREFIX_BREAK_UNKNOWN
            )
        )
        if feedback_class not in PACE_PREFIX_BREAK_CLASSES:
            raise ValueError("PACE prefix-break recall class is invalid")
        with self._lock:
            if current_step is None:
                self._current_step += 1
                step = self._current_step
            else:
                step = max(0, int(current_step))
                self._current_step = max(self._current_step, step)
            is_ghost = block_id in self.ghosts.evicted_registry
            chain_generation = (
                None if metadata is None else metadata.get("pace_chain_generation")
            )
            missing_chain = (
                type(chain_generation) is not int or chain_generation <= 0
            )
            if (
                is_ghost
                and missing_chain
                and feedback_class != PACE_PREFIX_BREAK_UNKNOWN
            ):
                raise ValueError(
                    "PACE Ghost recall requires an opaque chain generation"
                )
            recall = self.ghosts.recall(
                block_id,
                current_step=step,
                prefix_break_recall=feedback_class,
            )
            if recall is None:
                return False
            if missing_chain:
                return True
            assert isinstance(chain_generation, int)
            self.chain_credit.stage(
                chain_generation,
                feedback_class=feedback_class,
                feedback_scale=recall["feedback_scale"],
                pressure=float(recall["pressure"]),
                expert_blame={
                    expert: float(expert == recall["selected_expert"])
                    for expert in PACE_EXPERTS
                },
                eviction_episode_generation=int(
                    recall["eviction_episode_generation"]
                ),
            )
            return True

    def observe_pressure(self, pressure: float | None) -> int:
        """Advance the constant-state online episode from observed pressure."""

        observed = self._bounded_pressure(pressure)
        with self._lock:
            return self.pressure_episodes.observe(observed)

    def finish_feedback_chain(
        self,
        chain_generation: int,
        *,
        commit_allowed: bool,
        current_pressure: float | None,
    ) -> tuple[dict[str, Any], ...]:
        """Atomically commit or abort one opaque request-chain transaction."""

        observed = self._bounded_pressure(current_pressure)
        with self._lock:
            current_episode = self.pressure_episodes.observe(observed)
            regime = self.pressure_episodes.current_regime
            if regime is None:
                raise ValueError("PACE pressure episode is uninitialized")
            commits = self.chain_credit.finish(
                chain_generation,
                commit_allowed=commit_allowed,
                current_episode_generation=current_episode,
                current_regime=regime,
            )
            reset_regime = self.pressure_episodes.commit_pending_reset(
                commit_allowed=commit_allowed
            )
            if reset_regime is not None:
                self.learner.reset_fast(reset_regime)
                self.selector.reset_credit()
            applied: list[dict[str, Any]] = []
            for commit in commits:
                losses = dict(zip(PACE_EXPERTS, commit.losses, strict=True))
                updated = self.learner.update(
                    losses,
                    pressure=commit.pressure,
                    feedback_weight=commit.feedback_weight,
                    update_fast=commit.update_fast,
                    update_slow=commit.update_slow,
                )
                if not updated:
                    continue
                self._last_applied_prefix_break_feedback = {
                    "feedback_class": commit.feedback_class,
                    "feedback_scale": commit.feedback_weight,
                }
                applied.append(
                    {
                        "feedback_class": commit.feedback_class,
                        "feedback_scale": commit.feedback_weight,
                        "update_fast": commit.update_fast,
                        "update_slow": commit.update_slow,
                        "source_count": commit.source_count,
                    }
                )
            self.chain_anchor_recency.finish(
                chain_generation,
                commit_allowed=commit_allowed,
                step=self._current_step,
            )
            return tuple(applied)

    def abort_feedback_chain(self, chain_generation: int, reason: str) -> bool:
        """Discard one incomplete chain without touching learner weights."""

        with self._lock:
            credit_aborted = self.chain_credit.abort(chain_generation, reason)
            coverage_aborted = self.chain_anchor_recency.abort(
                chain_generation
            )
            return credit_aborted or coverage_aborted

    def has_feedback_chain(self, chain_generation: int) -> bool:
        """Return whether request finish can consume staged chain state."""

        with self._lock:
            return self.chain_credit.contains(
                chain_generation
            ) or self.chain_anchor_recency.contains(chain_generation)

    def last_applied_prefix_break_feedback(self) -> dict[str, Any] | None:
        with self._lock:
            return (
                None
                if self._last_applied_prefix_break_feedback is None
                else dict(self._last_applied_prefix_break_feedback)
            )

    def diagnostic_candidate_table(
        self,
        candidates: list[tuple[Any, dict[str, Any]]],
        selected: list[Any],
        *,
        current_step: int,
        pressure: float | None,
    ) -> list[dict[str, Any]]:
        """Build the complete bounded table only for an explicit diagnostic."""

        step = self._strict_nonnegative_int(current_step, "current_step")
        self._bounded_pressure(pressure)
        with self._lock:
            decision = self._pending_expert_decision
            if decision is None:
                raise ValueError("PACE diagnostic lacks pending expert decision")
            physical_rows: list[tuple[int, Any, Any]] = []
            grouped_clocks: dict[Any, int] = {}
            logical_order: list[Any] = []
            for index, (physical_key, metadata) in enumerate(candidates):
                logical_key, _expected_groups, _group_index = (
                    self._logical_geometry(physical_key, metadata)
                )
                anchor_clock = self._candidate_anchor_recency_clock(
                    logical_key, metadata, current_step=step
                )
                prior = grouped_clocks.get(logical_key)
                if prior is None:
                    grouped_clocks[logical_key] = anchor_clock
                    logical_order.append(logical_key)
                elif prior != anchor_clock:
                    raise ValueError(
                        "PACE logical group changes chain anchor recency clock"
                    )
                physical_rows.append((index, physical_key, logical_key))
            recency_rank = {
                logical_key: rank
                for rank, logical_key in enumerate(logical_order, start=1)
            }
            coverage_order = sorted(
                logical_order,
                key=lambda logical_key: (
                    grouped_clocks[logical_key],
                    recency_rank[logical_key],
                ),
            )
            coverage_rank = {
                logical_key: rank
                for rank, logical_key in enumerate(coverage_order, start=1)
            }
            recency_plan = set(decision.proposals.recency)
            coverage_plan = set(
                decision.proposals.chain_anchor_recency
            )
            selected_set = set(selected)
            table: list[dict[str, Any]] = []
            for _index, physical_key, logical_key in physical_rows:
                anchor_clock = grouped_clocks[logical_key]
                proposal = self._pending_evictions.get(physical_key)
                table.append(
                    {
                        "key": physical_key,
                        "expert_ranks": {
                            "recency": recency_rank[logical_key],
                            "chain_anchor_recency": coverage_rank[logical_key],
                        },
                        "clocks": {
                            "chain_anchor_recency": anchor_clock,
                        },
                        "proposed_by": {
                            "recency": logical_key in recency_plan,
                            "chain_anchor_recency": (
                                logical_key in coverage_plan
                            ),
                        },
                        "selected": physical_key in selected_set,
                        "selected_expert": decision.selected_expert,
                        "responsible_expert": (
                            proposal.selected_expert
                            if proposal is not None
                            else None
                        ),
                    }
                )
            return table

    def weight_snapshot(self, pressure: float | None = None) -> dict[str, float]:
        with self._lock:
            return self.learner.weights(self._bounded_pressure(pressure))

    def snapshot(
        self,
        pressure: float | None = None,
        *,
        pressure_available: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            available = (
                pressure is not None
                if pressure_available is None
                else bool(pressure_available)
            )
            bounded_pressure = self._bounded_pressure(pressure)
            return {
                "snapshot_version": self.snapshot_version,
                "algorithm": self.algorithm,
                "selection_contract": self.selection_contract,
                "ghost_key_scope": self.ghost_key_scope,
                "scoring_contract": self.scoring_contract,
                "compiled_state_contract": self.compiled_state_contract,
                "pressure_available": available,
                "pressure": bounded_pressure,
                "weights": self.learner.weights(bounded_pressure),
                "compiled_weights": self.learner.compiled_weights(
                    bounded_pressure
                ).snapshot(),
                "learner": self.learner.snapshot(),
                "lru_bypass_pressure": self.lru_bypass_pressure,
                "ghost": {
                    "max_registry": self.ghosts.max_registry,
                    "feedback_half_life_steps": self.ghosts.feedback_half_life_steps,
                    "min_feedback_weight": self.ghosts.min_feedback_weight,
                    "registry_entry_count": len(self.ghosts.evicted_registry),
                    "total_evictions": self.ghosts.total_evictions,
                    "total_recalls": self.ghosts.total_recalls,
                    "censored_recalls": self.ghosts.censored_recalls,
                    "registry_overflow_evictions": (
                        self.ghosts.registry_overflow_evictions
                    ),
                    "overwritten_evictions": self.ghosts.overwritten_evictions,
                    "last_feedback_weight": self.ghosts.last_feedback_weight,
                    "last_feedback_class": self.ghosts.last_feedback_class,
                    "last_feedback_scale": self.ghosts.last_feedback_scale,
                    "prefix_break_recalls": self.ghosts.prefix_break_recalls,
                    "post_break_recalls": self.ghosts.post_break_recalls,
                    "unknown_recalls": self.ghosts.unknown_recalls,
                },
                "resident_shadow": self.shadows.snapshot(),
                "pressure_episode": self.pressure_episodes.snapshot(),
                "expert_selector": self.selector.snapshot(),
                "chain_credit": self.chain_credit.snapshot(),
                "chain_anchor_recency": (
                    self.chain_anchor_recency.snapshot()
                ),
                "selection_count": self._selection_count,
                "fallback_count": self._fallback_count,
                "lru_bypass_count": self._lru_bypass_count,
                "last_applied_prefix_break_feedback": (
                    self.last_applied_prefix_break_feedback()
                ),
                "pending_proposal_count": (
                    len(self._pending_evictions)
                    + len(self._applied_physical_evictions)
                ),
                "current_step": self._current_step,
            }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        selection_only: bool = False,
    ) -> "PACEEvictionEngine":
        """Restore strict pre-decision state.

        Ghost keys and pending proposals are intentionally absent from native
        decision snapshots.  A snapshot that reports either can only be used
        with explicit ``selection_only=True``; it is never silently treated as
        a complete feedback-state restore.
        """

        identities = {
            "snapshot_version": cls.snapshot_version,
            "algorithm": cls.algorithm,
            "selection_contract": cls.selection_contract,
            "ghost_key_scope": cls.ghost_key_scope,
            "scoring_contract": cls.scoring_contract,
            "compiled_state_contract": cls.compiled_state_contract,
        }
        if any(snapshot.get(name) != value for name, value in identities.items()):
            raise ValueError("PACE engine snapshot identity is invalid")
        pressure_available = snapshot.get("pressure_available")
        pressure = snapshot.get("pressure")
        if (
            not isinstance(pressure_available, bool)
            or isinstance(pressure, bool)
            or not isinstance(pressure, (int, float))
            or not math.isfinite(float(pressure))
            or not 0.0 <= float(pressure) <= 1.0
        ):
            raise ValueError("PACE engine pressure snapshot is invalid")
        learner_state = snapshot.get("learner")
        ghost = snapshot.get("ghost")
        shadow = snapshot.get("resident_shadow")
        episode_state = snapshot.get("pressure_episode")
        selector_state = snapshot.get("expert_selector")
        chain_state = snapshot.get("chain_credit")
        utility_state = snapshot.get("chain_anchor_recency")
        if not all(
            isinstance(value, Mapping)
            for value in (
                learner_state,
                ghost,
                shadow,
                episode_state,
                selector_state,
                chain_state,
                utility_state,
            )
        ):
            raise ValueError("PACE engine snapshot state is invalid")
        assert isinstance(learner_state, Mapping)
        assert isinstance(ghost, Mapping)
        assert isinstance(shadow, Mapping)
        assert isinstance(episode_state, Mapping)
        assert isinstance(selector_state, Mapping)
        assert isinstance(chain_state, Mapping)
        assert isinstance(utility_state, Mapping)
        learner = PressureAdaptiveExpertWeights.from_snapshot(learner_state)
        compiled_state = snapshot.get("compiled_weights")
        if not isinstance(compiled_state, Mapping):
            raise ValueError("PACE engine compiled weights are missing")
        compiled = PACECompiledWeights.from_snapshot(compiled_state)
        learner.validate_compiled_weights(compiled, pressure=float(pressure))
        if compiled != learner.compiled_weights(float(pressure)):
            raise ValueError("PACE engine compiled weights do not close learner")
        captured_weights = snapshot.get("weights")
        expected_weights = learner.weights(float(pressure))
        if (
            not isinstance(captured_weights, Mapping)
            or set(captured_weights) != set(expected_weights)
            or any(
                isinstance(captured_weights[name], bool)
                or not math.isclose(
                    float(captured_weights[name]),
                    expected,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for name, expected in expected_weights.items()
            )
        ):
            raise ValueError("PACE engine weights do not close learner")

        def count(name: str, source: Mapping[str, Any] = snapshot) -> int:
            value = source.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"PACE engine {name} is invalid")
            return value

        registry_count = count("registry_entry_count", ghost)
        shadow_count = count("registry_entry_count", shadow)
        pending_count = count("pending_proposal_count")
        active_chain_count = count("active_chain_count", chain_state)
        utility_entry_count = count("entry_count", utility_state)
        utility_pending_chain_count = count(
            "pending_chain_count", utility_state
        )
        utility_pending_observation_count = count(
            "pending_observation_count", utility_state
        )
        if (
            registry_count
            or shadow_count
            or pending_count
            or active_chain_count
            or utility_entry_count
            or utility_pending_chain_count
            or utility_pending_observation_count
        ) and not selection_only:
            raise ValueError("PACE snapshot omits required Ghost/proposal entries")
        lru_bypass_pressure = snapshot.get("lru_bypass_pressure")
        if (
            isinstance(lru_bypass_pressure, bool)
            or not isinstance(lru_bypass_pressure, (int, float))
            or not math.isfinite(float(lru_bypass_pressure))
            or not 0.0 <= float(lru_bypass_pressure) <= 1.0
        ):
            raise ValueError("PACE engine LRU bypass pressure is invalid")
        shadow_fingerprint = shadow.get("registry_fingerprint")
        shadow_censored = shadow.get("censored")
        if (
            shadow.get("contract") != "pace.bounded-resident-shadow.v1"
            or shadow_count > count("max_registry", shadow)
            or not isinstance(shadow_fingerprint, str)
            or len(shadow_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in shadow_fingerprint
            )
            or (
                shadow_count == 0
                and int(shadow_fingerprint, 16) != 0
            )
            or not isinstance(shadow_censored, Mapping)
            or set(shadow_censored)
            != {
                "overflow",
                "overwrite",
                "actual_eviction",
                "scatter_hit",
                "unknown",
                "expired",
            }
        ):
            raise ValueError("PACE resident shadow snapshot is invalid")
        assert isinstance(shadow_censored, Mapping)
        engine = cls(
            ghost_max_registry=count("max_registry", ghost),
            ghost_feedback_half_life_steps=float(
                ghost["feedback_half_life_steps"]
            ),
            ghost_min_feedback_weight=float(ghost["min_feedback_weight"]),
            shadow_max_registry=count("max_registry", shadow),
            shadow_feedback_half_life_steps=float(
                shadow["feedback_half_life_steps"]
            ),
            shadow_min_feedback_weight=float(
                shadow["min_feedback_weight"]
            ),
            lru_bypass_pressure=float(lru_bypass_pressure),
            chain_anchor_recency_max_entries=count(
                "max_entries", utility_state
            ),
            chain_anchor_recency_max_pending_chains=count(
                "max_pending_chains", utility_state
            ),
            chain_anchor_recency_max_pending_observations=count(
                "max_pending_observations", utility_state
            ),
        )
        engine.learner = learner
        engine.pressure_episodes = PACEPressureEpisodeTracker.from_snapshot(
            episode_state
        )
        engine.selector = PACEExpertSelector.from_snapshot(selector_state)
        engine.shadows.recorded = count("recorded", shadow)
        engine.shadows.prefix_recalls = count("prefix_recalls", shadow)
        for reason in engine.shadows.censored:
            engine.shadows.censored[reason] = count(
                reason, shadow_censored
            )
        if (
            utility_state.get("snapshot_version")
            != PACEChainAnchorRecencyTracker.snapshot_version
            or utility_state.get("contract")
            != PACEChainAnchorRecencyTracker.snapshot_contract
            or utility_state.get("clock_mode")
            != PACEChainAnchorRecencyTracker.clock_mode
            or utility_state.get("value_mode")
            != PACEChainAnchorRecencyTracker.value_mode
            or utility_state.get("anchor_horizon")
            != PACEChainAnchorRecencyTracker.anchor_horizon
            or "half_life_steps" in utility_state
            or "half_life_unit" in utility_state
            or "half_life_generations" in utility_state
            or "last_observation_step" in utility_state
            or utility_entry_count > count("max_entries", utility_state)
            or utility_pending_chain_count
            > engine.chain_anchor_recency.max_pending_chains
            or utility_pending_observation_count
            > engine.chain_anchor_recency.max_pending_observations
            or utility_pending_chain_count
            > utility_pending_observation_count
        ):
            raise ValueError(
                "PACE chain anchor recency snapshot identity is invalid"
            )
        utility_fingerprint = utility_state.get("entry_fingerprint")
        utility_pending_fingerprint = utility_state.get("pending_fingerprint")
        if (
            not isinstance(utility_fingerprint, str)
            or len(utility_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in utility_fingerprint
            )
            or (utility_entry_count == 0 and int(utility_fingerprint, 16) != 0)
            or not isinstance(utility_pending_fingerprint, str)
            or len(utility_pending_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in utility_pending_fingerprint
            )
            or (
                utility_pending_chain_count == 0
                and int(utility_pending_fingerprint, 16) != 0
            )
        ):
            raise ValueError(
                "PACE chain anchor recency fingerprint is invalid"
            )
        engine.chain_anchor_recency._generation_clock = count(
            "generation_clock", utility_state
        )
        for field in (
            "prefix_hit_observations",
            "scatter_hit_observations",
            "unknown_observations",
            "committed_anchor_links",
            "capacity_evictions",
            "staged_observations",
            "committed_observations",
            "rejected_observations",
            "committed_chains",
            "aborted_chains",
            "capacity_aborts",
            "order_aborts",
        ):
            setattr(
                engine.chain_anchor_recency,
                field,
                count(field, utility_state),
            )
        engine.chain_anchor_recency._last_scheduler_step = count(
            "last_scheduler_step", utility_state
        )
        engine.chain_anchor_recency._reject_through_generation = count(
            "reject_through_generation", utility_state
        )
        if (
            engine.chain_anchor_recency.prefix_hit_observations
            + engine.chain_anchor_recency.scatter_hit_observations
            + engine.chain_anchor_recency.unknown_observations
            != engine.chain_anchor_recency.committed_observations
            or engine.chain_anchor_recency.committed_observations
            + utility_pending_observation_count
            > engine.chain_anchor_recency.staged_observations
            or engine.chain_anchor_recency.committed_anchor_links
            > (
                engine.chain_anchor_recency.committed_observations
                * engine.chain_anchor_recency.anchor_horizon
            )
        ):
            raise ValueError(
                "PACE chain anchor recency counters are inconsistent"
            )
        if not math.isclose(
            engine.pressure_episodes.high_threshold,
            engine.lru_bypass_pressure,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ValueError("PACE pressure episode threshold is inconsistent")
        high_threshold = chain_state.get("high_threshold")
        if (
            chain_state.get("snapshot_version")
            != PACEChainCreditLedger.snapshot_version
            or chain_state.get("contract")
            != PACEChainCreditLedger.snapshot_contract
            or count("max_chains", chain_state) != engine.chain_credit.max_chains
            or isinstance(high_threshold, bool)
            or not isinstance(high_threshold, (int, float))
            or not math.isclose(
                float(high_threshold),
                engine.chain_credit.high_threshold,
                rel_tol=0.0,
                abs_tol=0.0,
            )
        ):
            raise ValueError("PACE chain credit snapshot identity is invalid")
        fingerprint = chain_state.get("active_chain_fingerprint")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in fingerprint
            )
            or (active_chain_count == 0 and int(fingerprint, 16) != 0)
        ):
            raise ValueError("PACE chain credit fingerprint is invalid")
        for field in (
            "staged_recalls",
            "committed_chains",
            "aborted_chains",
            "capacity_aborts",
            "true_updates",
            "false_updates",
            "coalesced_false_recalls",
        ):
            setattr(engine.chain_credit, field, count(field, chain_state))
        engine._selection_count = count("selection_count")
        engine._fallback_count = count("fallback_count")
        engine._lru_bypass_count = count("lru_bypass_count")
        engine._current_step = count("current_step")
        if (
            engine.chain_anchor_recency._last_scheduler_step
            > engine._current_step
        ):
            raise ValueError(
                "PACE chain anchor recency scheduler step exceeds engine state"
            )
        last_applied = snapshot.get("last_applied_prefix_break_feedback")
        if last_applied is not None:
            if (
                not isinstance(last_applied, Mapping)
                or set(last_applied) != {"feedback_class", "feedback_scale"}
                or last_applied.get("feedback_class")
                not in PACE_PREFIX_BREAK_CLASSES - {PACE_PREFIX_BREAK_UNKNOWN}
            ):
                raise ValueError("PACE last applied prefix-break feedback is invalid")
            applied_scale = last_applied.get("feedback_scale")
            if (
                isinstance(applied_scale, bool)
                or not isinstance(applied_scale, (int, float))
                or not math.isfinite(float(applied_scale))
                or not 0.0 < float(applied_scale) <= 1.0
            ):
                raise ValueError("PACE last applied prefix-break scale is invalid")
            engine._last_applied_prefix_break_feedback = {
                "feedback_class": str(last_applied["feedback_class"]),
                "feedback_scale": float(applied_scale),
            }
        engine.ghosts.total_evictions = count("total_evictions", ghost)
        engine.ghosts.total_recalls = count("total_recalls", ghost)
        engine.ghosts.censored_recalls = count("censored_recalls", ghost)
        engine.ghosts.registry_overflow_evictions = count(
            "registry_overflow_evictions", ghost
        )
        engine.ghosts.overwritten_evictions = count("overwritten_evictions", ghost)
        last_feedback_weight = ghost.get("last_feedback_weight")
        if (
            isinstance(last_feedback_weight, bool)
            or not isinstance(last_feedback_weight, (int, float))
            or not math.isfinite(float(last_feedback_weight))
            or not 0.0 <= float(last_feedback_weight) <= 1.0
        ):
            raise ValueError("PACE engine last feedback weight is invalid")
        engine.ghosts.last_feedback_weight = float(last_feedback_weight)
        last_feedback_class = ghost.get(
            "last_feedback_class",
            PACE_PREFIX_BREAK_UNKNOWN if selection_only else None,
        )
        if last_feedback_class not in PACE_PREFIX_BREAK_CLASSES:
            raise ValueError("PACE engine last feedback class is invalid")
        last_feedback_scale = ghost.get("last_feedback_scale")
        if last_feedback_scale is not None and (
            isinstance(last_feedback_scale, bool)
            or not isinstance(last_feedback_scale, (int, float))
            or not math.isfinite(float(last_feedback_scale))
            or not 0.0 <= float(last_feedback_scale) <= 1.0
        ):
            raise ValueError("PACE engine last feedback scale is invalid")
        engine.ghosts.last_feedback_class = str(last_feedback_class)
        engine.ghosts.last_feedback_scale = (
            None
            if last_feedback_scale is None
            else float(last_feedback_scale)
        )
        for field in (
            "prefix_break_recalls",
            "post_break_recalls",
            "unknown_recalls",
        ):
            if field in ghost:
                setattr(engine.ghosts, field, count(field, ghost))
            elif not selection_only:
                raise ValueError(f"PACE engine {field} is invalid")
        return engine

    def reset(self) -> None:
        with self._lock:
            self.learner = PressureAdaptiveExpertWeights()
            self.ghosts.clear()
            self.shadows.clear()
            self.pressure_episodes = PACEPressureEpisodeTracker(
                high_threshold=self.lru_bypass_pressure
            )
            self.chain_credit.clear()
            self.selector = PACEExpertSelector()
            self.chain_anchor_recency.clear()
            self._pending_evictions.clear()
            self._applied_physical_evictions.clear()
            self._committed_logical_evictions.clear()
            self._pending_expert_decision = None
            self._selection_count = 0
            self._fallback_count = 0
            self._lru_bypass_count = 0
            self._current_step = 0
            self._last_applied_prefix_break_feedback = None


__all__ = ["PACEEvictionEngine"]
