"""Analysis-only Signal runner for the independent chain-survival policy."""

from __future__ import annotations

import math
import platform
import subprocess
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from experiments.workload_generation.contracts import WORKLOAD_QUALITY_SCHEMA_VERSION
from src.saver.scoring.pace_learner import PACE_LRU_BYPASS_PRESSURE
from src.saver.engine.chain_survival import (
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)

from .contracts import ContractError, load_json, load_jsonl, write_json
from .headroom_audit import (
    LMCACHE_LOOKUP_HASH_INPUT_CONTRACT,
    adapt_lmcache_trace,
)
from .replay import (
    PRODUCTION_BOUNDED,
    AccessEvent,
    EvictionContext,
    PolicyAccessEvent,
    ReplayError,
    ReplayFeedback,
    ResidentCandidate,
    VictimDecision,
    _ResidentBlock,
    _lru_fallback,
    _validated_selection,
    reconstruct_eviction_context,
)


CHAIN_SURVIVAL_POLICY_ID = "ghost-chain-survival.v1"
EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID = (
    "ghost-chain-survival-evidence-gated-takeover.v1"
)
CHAIN_SURVIVAL_SIGNAL_SCHEMA_VERSION = (
    "saver.analysis-ghost-chain-survival-signal.v1"
)
DEFAULT_CONTENT_METADATA_CAPACITY = 4096
DEFAULT_GHOST_CAPACITY = 1024
DEFAULT_COHORT_CAPACITY = 256


@dataclass(frozen=True)
class _ContentMetadata:
    cohort_id: str
    position: int


@dataclass
class _CohortState:
    fast: float
    slow: float
    generation: int


@dataclass
class _PendingChain:
    cohort_id: str
    content_positions: OrderedDict[str, int] = field(default_factory=OrderedDict)
    completed_accesses: int = 0
    reused_accesses: int = 0
    evicted_physical_blocks: int = 0
    ghost_recalled_physical_blocks: int = 0


class GhostChainSurvivalPolicy:
    """Bounded Ghost demand learner with transactional anonymous cohorts."""

    policy_id = CHAIN_SURVIVAL_POLICY_ID
    is_oracle_policy = False
    fail_closed = False

    def __init__(
        self,
        *,
        content_metadata_capacity: int = DEFAULT_CONTENT_METADATA_CAPACITY,
        ghost_capacity: int = DEFAULT_GHOST_CAPACITY,
        cohort_capacity: int = DEFAULT_COHORT_CAPACITY,
    ) -> None:
        if min(content_metadata_capacity, ghost_capacity, cohort_capacity) <= 0:
            raise ValueError("chain-survival state capacities must be positive")
        self._content_metadata_capacity = int(content_metadata_capacity)
        self._ghost_capacity = int(ghost_capacity)
        self._cohort_capacity = int(cohort_capacity)
        self._content_metadata: OrderedDict[str, _ContentMetadata] = OrderedDict()
        self._ghost: OrderedDict[str, None] = OrderedDict()
        self._cohorts: OrderedDict[str, _CohortState] = OrderedDict()
        self._pending_chains: dict[int, _PendingChain] = {}
        self._pending_access: PolicyAccessEvent | None = None
        self._latest_generation = 0
        self._committed_chain_count = 0
        self._aborted_chain_count = 0
        self._ghost_recall_count = 0
        self._content_metadata_capacity_evictions = 0
        self._ghost_capacity_evictions = 0
        self._cohort_capacity_evictions = 0

    @property
    def policy_config(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "algorithm": "anonymous_chain_ghost_survival_ewma",
                "candidate_scope": "current_production_bounded_window_only",
                "fast_alpha": 0.5,
                "slow_alpha": 0.125,
                "heat": "fast_plus_slow_over_4",
                "lru_bypass_pressure": PACE_LRU_BYPASS_PRESSURE,
                "content_metadata_capacity": self._content_metadata_capacity,
                "ghost_capacity": self._ghost_capacity,
                "cohort_capacity": self._cohort_capacity,
            }
        )

    @staticmethod
    def _position(event: PolicyAccessEvent) -> int:
        if event.token_count <= 0:
            raise ReplayError("chain-survival token_count must be positive")
        position, remainder = divmod(event.token_start, event.token_count)
        if remainder:
            raise ReplayError(
                "chain-survival token_start must align to token_count"
            )
        return position

    @staticmethod
    def _decayed(state: _CohortState, generation: int) -> tuple[float, float]:
        elapsed = max(0, generation - state.generation)
        return (
            state.fast * (0.5 ** elapsed),
            state.slow * (0.875 ** elapsed),
        )

    def _heat(self, cohort_id: str, generation: int) -> float:
        state = self._cohorts.get(cohort_id)
        if state is None:
            return 0.0
        fast, slow = self._decayed(state, generation)
        return fast + slow / 4.0

    def _bounded_put(
        self,
        mapping: OrderedDict[str, Any],
        key: str,
        value: Any,
        capacity: int,
        counter_name: str,
    ) -> None:
        mapping[key] = value
        mapping.move_to_end(key)
        if len(mapping) > capacity:
            mapping.popitem(last=False)
            setattr(self, counter_name, getattr(self, counter_name) + 1)

    def on_access(self, event: PolicyAccessEvent) -> None:
        generation = event.chain_generation
        if generation is None:
            raise ReplayError("chain-survival requires an opaque chain generation")
        if self._pending_access is not None:
            raise ReplayError("chain-survival access feedback is not closed")
        chain = self._pending_chains.get(generation)
        if chain is None:
            chain = _PendingChain(cohort_id=event.logical_content_id)
            self._pending_chains[generation] = chain
        position = self._position(event)
        prior = chain.content_positions.get(event.logical_content_id)
        if prior is not None and prior != position:
            raise ReplayError("one chain content has conflicting observed positions")
        chain.content_positions.setdefault(event.logical_content_id, position)
        self._pending_access = event
        self._latest_generation = max(self._latest_generation, generation)

    def _record_eviction(self, content_id: str) -> None:
        self._bounded_put(
            self._ghost,
            content_id,
            None,
            self._ghost_capacity,
            "_ghost_capacity_evictions",
        )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if feedback.action == "evict":
            if feedback.success:
                pending = self._pending_access
                if pending is not None and pending.chain_generation is not None:
                    chain = self._pending_chains[pending.chain_generation]
                    chain.evicted_physical_blocks += (
                        len(feedback.logical_content_ids)
                        * len(pending.expected_group_indices)
                    )
                for content_id in feedback.logical_content_ids:
                    self._record_eviction(content_id)
            return

        pending = self._pending_access
        if pending is None:
            raise ReplayError("chain-survival access feedback has no pending access")
        if feedback.logical_content_ids != (pending.logical_content_id,):
            raise ReplayError("chain-survival access feedback content does not match")
        if feedback.success:
            generation = pending.chain_generation
            if generation is None:
                raise ReplayError("chain-survival pending generation is missing")
            chain = self._pending_chains[generation]
            chain.completed_accesses += 1
            if feedback.action == "hit":
                chain.reused_accesses += 1
                self._ghost.pop(pending.logical_content_id, None)
            elif pending.logical_content_id in self._ghost:
                self._ghost.pop(pending.logical_content_id)
                chain.reused_accesses += 1
                chain.ghost_recalled_physical_blocks += len(
                    pending.expected_group_indices
                )
                self._ghost_recall_count += 1
        self._pending_access = None

    def _commit_cohort_observation(
        self,
        cohort_id: str,
        *,
        generation: int,
        reuse_fraction: float,
    ) -> None:
        state = self._cohorts.get(cohort_id)
        if state is None:
            fast = slow = 0.0
        else:
            fast, slow = self._decayed(state, generation)
        updated = _CohortState(
            fast=fast + 0.5 * reuse_fraction,
            slow=slow + 0.125 * reuse_fraction,
            generation=generation,
        )
        self._bounded_put(
            self._cohorts,
            cohort_id,
            updated,
            self._cohort_capacity,
            "_cohort_capacity_evictions",
        )

    def _commit_takeover_evidence(self, chain: _PendingChain) -> None:
        del chain

    def _adaptive_takeover_allowed(self) -> bool:
        return True

    def _record_takeover_decision(self, *, active: bool) -> None:
        del active

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        del event_seq
        if self._pending_access is not None and (
            self._pending_access.chain_generation == generation
        ):
            raise ReplayError("chain-survival chain ended before access feedback")
        chain = self._pending_chains.pop(generation, None)
        self._latest_generation = max(self._latest_generation, generation)
        if chain is None:
            if not commit_allowed:
                self._aborted_chain_count += 1
            return
        if not commit_allowed:
            self._aborted_chain_count += 1
            return
        for content_id, position in chain.content_positions.items():
            self._bounded_put(
                self._content_metadata,
                content_id,
                _ContentMetadata(chain.cohort_id, position),
                self._content_metadata_capacity,
                "_content_metadata_capacity_evictions",
            )
        reuse_fraction = (
            chain.reused_accesses / chain.completed_accesses
            if chain.completed_accesses
            else 0.0
        )
        self._commit_cohort_observation(
            chain.cohort_id,
            generation=generation,
            reuse_fraction=reuse_fraction,
        )
        self._commit_takeover_evidence(chain)
        self._committed_chain_count += 1

    @staticmethod
    def _select_enough(
        candidates: Sequence[ResidentCandidate], required_free_bytes: int
    ) -> tuple[str, ...]:
        selected: list[str] = []
        released = 0
        for candidate in candidates:
            selected.append(candidate.logical_content_id)
            released += candidate.logical_bytes
            if released >= required_free_bytes:
                return tuple(selected)
        raise ReplayError("chain-survival candidates cannot free required bytes")

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        if context.pressure_snapshot is not None:
            pressure = context.pressure_snapshot.cpu_pressure
        else:
            pressure = (
                sum(candidate.logical_bytes for candidate in context.candidates)
                / context.capacity_bytes
            )
        if pressure <= PACE_LRU_BYPASS_PRESSURE:
            return VictimDecision(
                self._select_enough(
                    context.candidates, context.required_free_bytes
                ),
                reason="chain_survival_low_pressure_hard_lru",
            )
        if not self._adaptive_takeover_allowed():
            self._record_takeover_decision(active=False)
            return VictimDecision(
                self._select_enough(
                    context.candidates, context.required_free_bytes
                ),
                reason="chain_survival_insufficient_ghost_evidence_hard_lru",
            )
        self._record_takeover_decision(active=True)

        generation = (
            self._pending_access.chain_generation
            if self._pending_access is not None
            else self._latest_generation
        )
        if generation is None:
            generation = self._latest_generation

        pending_chain = None
        if self._pending_access is not None:
            pending_generation = self._pending_access.chain_generation
            if pending_generation is not None:
                pending_chain = self._pending_chains.get(pending_generation)

        def rank(candidate: ResidentCandidate) -> tuple[float, int]:
            content_id = candidate.logical_content_id
            if (
                pending_chain is not None
                and content_id in pending_chain.content_positions
            ):
                return (
                    self._heat(pending_chain.cohort_id, generation),
                    -pending_chain.content_positions[content_id],
                )
            metadata = self._content_metadata.get(content_id)
            if metadata is None:
                return 0.0, 1
            return self._heat(metadata.cohort_id, generation), -metadata.position

        single_victim_candidates = tuple(
            candidate
            for candidate in context.candidates
            if candidate.logical_bytes >= context.required_free_bytes
        )
        if not single_victim_candidates:
            return VictimDecision(
                self._select_enough(
                    context.candidates, context.required_free_bytes
                ),
                reason="chain_survival_multi_victim_hard_lru",
            )
        selected = min(single_victim_candidates, key=rank)
        return VictimDecision(
            (selected.logical_content_id,),
            reason="lowest_chain_heat_then_deepest_position_then_lru",
        )

    def state_summary(self) -> dict[str, Any]:
        heats = [
            self._heat(cohort_id, self._latest_generation)
            for cohort_id in self._cohorts
        ]
        return {
            "content_metadata": {
                "count": len(self._content_metadata),
                "capacity": self._content_metadata_capacity,
                "capacity_evictions": self._content_metadata_capacity_evictions,
            },
            "ghost": {
                "count": len(self._ghost),
                "capacity": self._ghost_capacity,
                "capacity_evictions": self._ghost_capacity_evictions,
                "successful_recall_count": self._ghost_recall_count,
            },
            "cohort": {
                "count": len(self._cohorts),
                "capacity": self._cohort_capacity,
                "capacity_evictions": self._cohort_capacity_evictions,
                "heat_min": min(heats) if heats else None,
                "heat_max": max(heats) if heats else None,
            },
            "pending_chain_count": len(self._pending_chains),
            "pending_access": self._pending_access is not None,
            "latest_generation": self._latest_generation,
            "committed_chain_count": self._committed_chain_count,
            "aborted_chain_count": self._aborted_chain_count,
        }


class EvidenceGatedGhostChainSurvivalPolicy(GhostChainSurvivalPolicy):
    """Replay adapter over the production evidence-gated chain core."""

    policy_id = EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID
    _FAST_ALPHA = 0.5
    _SLOW_ALPHA = 0.125
    _MIN_RECALLS_PER_WINDOW = 1.0 / 64.0

    def __init__(self, **kwargs: int) -> None:
        super().__init__(**kwargs)
        self._shared_engine = EvidenceGatedChainSurvivalEngine(**kwargs)
        self._shared_pending_access: PolicyAccessEvent | None = None
        self._shared_latest_generation = 0
        self._shared_candidates: dict[str, ResidentCandidate] = {}

    @property
    def policy_config(self) -> Mapping[str, Any]:
        return MappingProxyType(dict(self._shared_engine.policy_config))

    @staticmethod
    def _physical_keys(
        content_id: str, group_indices: Sequence[int]
    ) -> tuple[str, ...]:
        return tuple(f"{content_id}:g{index}" for index in group_indices)

    def on_access(self, event: PolicyAccessEvent) -> None:
        generation = event.chain_generation
        if generation is None:
            raise ReplayError("chain-survival requires an opaque chain generation")
        if self._shared_pending_access is not None:
            raise ReplayError("chain-survival access feedback is not closed")
        self._shared_engine.begin_chain(generation)
        self._shared_engine.stage_access(
            generation,
            event.logical_content_id,
            self._position(event),
            len(event.expected_group_indices),
        )
        self._shared_pending_access = event
        self._shared_latest_generation = max(
            self._shared_latest_generation, generation
        )

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        if feedback.action == "evict":
            if not feedback.success:
                return
            groups: list[ChainSurvivalEvictionGroup] = []
            applied: list[str] = []
            for content_id in feedback.logical_content_ids:
                candidate = self._shared_candidates.get(content_id)
                group_indices = (
                    candidate.expected_group_indices
                    if candidate is not None
                    else (
                        self._shared_pending_access.expected_group_indices
                        if self._shared_pending_access is not None
                        else (0,)
                    )
                )
                keys = self._physical_keys(content_id, group_indices)
                groups.append(
                    ChainSurvivalEvictionGroup(
                        logical_content_id=content_id,
                        physical_keys=keys,
                        release_units=(
                            candidate.logical_bytes if candidate is not None else 1
                        ),
                        expected_group_count=len(group_indices),
                        group_indices=tuple(group_indices),
                    )
                )
                applied.extend(keys)
            generation = (
                self._shared_pending_access.chain_generation
                if self._shared_pending_access is not None
                else self._shared_latest_generation or None
            )
            self._shared_engine.close_eviction_decision(
                generation,
                groups,
                tuple(applied),
            )
            return

        pending = self._shared_pending_access
        if pending is None:
            raise ReplayError("chain-survival access feedback has no pending access")
        if feedback.logical_content_ids != (pending.logical_content_id,):
            raise ReplayError("chain-survival access feedback content does not match")
        if feedback.success:
            assert pending.chain_generation is not None
            self._shared_engine.complete_access(
                pending.chain_generation,
                pending.logical_content_id,
                reused=feedback.action == "hit",
            )
        self._shared_pending_access = None

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        del event_seq
        if self._shared_pending_access is not None and (
            self._shared_pending_access.chain_generation == generation
        ):
            raise ReplayError("chain-survival chain ended before access feedback")
        self._shared_engine.finish_chain(
            generation,
            commit_allowed=commit_allowed,
        )
        self._shared_latest_generation = max(
            self._shared_latest_generation, generation
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        if context.pressure_snapshot is not None:
            pressure = context.pressure_snapshot.cpu_pressure
        else:
            pressure = (
                sum(candidate.logical_bytes for candidate in context.candidates)
                / context.capacity_bytes
            )
        self._shared_candidates = {
            candidate.logical_content_id: candidate
            for candidate in context.candidates
        }
        candidates = tuple(
            ChainSurvivalCandidate(
                logical_content_id=candidate.logical_content_id,
                physical_keys=self._physical_keys(
                    candidate.logical_content_id,
                    candidate.expected_group_indices,
                ),
                release_units=candidate.logical_bytes,
                expected_group_count=len(candidate.expected_group_indices),
                group_indices=candidate.expected_group_indices,
            )
            for candidate in context.candidates
        )
        generation = (
            self._shared_pending_access.chain_generation
            if self._shared_pending_access is not None
            else self._shared_latest_generation or None
        )
        decision = self._shared_engine.select_victims(
            candidates,
            required_free_units=context.required_free_bytes,
            pressure=pressure,
            generation=generation,
        )
        if decision.lru_fallback:
            selected = self._select_enough(
                context.candidates, context.required_free_bytes
            )
        else:
            selected = tuple(str(value) for value in decision.logical_content_ids)
        return VictimDecision(selected, reason=decision.reason)

    def state_summary(self) -> dict[str, Any]:
        return self._shared_engine.state_summary()


@dataclass
class _Segment:
    request_ids: set[str] = field(default_factory=set)
    eligible_prefix_tokens: int = 0
    ordinary_hit_tokens: int = 0
    continuous_prefix_hit_tokens: int = 0

    def add(self, event: AccessEvent, *, hit: bool, continuous_hit: bool) -> None:
        self.request_ids.add(event.request_id)
        self.eligible_prefix_tokens += event.token_count
        self.ordinary_hit_tokens += event.token_count if hit else 0
        self.continuous_prefix_hit_tokens += (
            event.token_count if continuous_hit else 0
        )

    def as_row(self) -> dict[str, int | float | None]:
        eligible = self.eligible_prefix_tokens
        return {
            "request_count": len(self.request_ids),
            "eligible_prefix_tokens": eligible,
            "ordinary_hit_tokens": self.ordinary_hit_tokens,
            "continuous_prefix_hit_tokens": self.continuous_prefix_hit_tokens,
            "ordinary_hit_rate": (
                self.ordinary_hit_tokens / eligible if eligible else None
            ),
            "continuous_prefix_hit_rate": (
                self.continuous_prefix_hit_tokens / eligible
                if eligible
                else None
            ),
        }


@dataclass
class _Metrics:
    overall: _Segment = field(default_factory=_Segment)
    by_phase: dict[str, _Segment] = field(default_factory=dict)
    by_scenario: dict[str, _Segment] = field(default_factory=dict)

    def add(self, event: AccessEvent, *, hit: bool, continuous_hit: bool) -> None:
        phase = str(event.metadata.get("phase", "unknown"))
        scenario = str(event.metadata.get("scenario", "unknown"))
        for segment in (
            self.overall,
            self.by_phase.setdefault(phase, _Segment()),
            self.by_scenario.setdefault(scenario, _Segment()),
        ):
            segment.add(event, hit=hit, continuous_hit=continuous_hit)

    def as_row(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_row(),
            "by_phase": {
                name: value.as_row()
                for name, value in sorted(self.by_phase.items())
            },
            "by_scenario": {
                name: value.as_row()
                for name, value in sorted(self.by_scenario.items())
            },
        }


def _segment_delta(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, int | float | None]:
    baseline_ordinary = baseline["ordinary_hit_rate"]
    candidate_ordinary = candidate["ordinary_hit_rate"]
    baseline_continuous = baseline["continuous_prefix_hit_rate"]
    candidate_continuous = candidate["continuous_prefix_hit_rate"]
    return {
        "ordinary_hit_tokens": int(candidate["ordinary_hit_tokens"])
        - int(baseline["ordinary_hit_tokens"]),
        "ordinary_hit_rate_pp": (
            None
            if baseline_ordinary is None or candidate_ordinary is None
            else 100.0 * (float(candidate_ordinary) - float(baseline_ordinary))
        ),
        "continuous_prefix_hit_tokens": int(
            candidate["continuous_prefix_hit_tokens"]
        )
        - int(baseline["continuous_prefix_hit_tokens"]),
        "continuous_prefix_hit_rate_pp": (
            None
            if baseline_continuous is None or candidate_continuous is None
            else 100.0
            * (float(candidate_continuous) - float(baseline_continuous))
        ),
    }


def _metric_deltas(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "overall": _segment_delta(baseline["overall"], candidate["overall"])
    }
    for dimension in ("by_phase", "by_scenario"):
        if set(baseline[dimension]) != set(candidate[dimension]):
            raise ContractError(
                f"chain-survival baseline {dimension} keys do not match trace"
            )
        result[dimension] = {
            name: _segment_delta(
                baseline[dimension][name], candidate[dimension][name]
            )
            for name in sorted(baseline[dimension])
        }
    return result


def _timing_summary(samples: Sequence[int]) -> dict[str, Any]:
    ordered = sorted(samples)

    def percentile(fraction: float) -> int | None:
        if not ordered:
            return None
        return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]

    total = sum(ordered)
    return {
        "clock": "time.perf_counter_ns",
        "measurement": "wall_elapsed_not_cpu_time",
        "sample_count": len(ordered),
        "total_ns": total,
        "mean_ns": total / len(ordered) if ordered else None,
        "p50_ns": percentile(0.50),
        "p95_ns": percentile(0.95),
        "max_ns": ordered[-1] if ordered else None,
    }


def _execution_identity() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
        dirty = True
    return {
        "repository": {"commit": commit, "dirty": dirty},
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "argv": [],
    }


def _validate_baseline_headroom(
    baseline: Mapping[str, Any],
    *,
    input_summary: Mapping[str, Any],
    capacity_blocks: int,
) -> Mapping[str, Any]:
    if baseline.get("schema_version") == WORKLOAD_QUALITY_SCHEMA_VERSION:
        wrapped = baseline.get("headroom")
        if not isinstance(wrapped, Mapping):
            raise ContractError("workload quality lacks its headroom report")
        baseline = wrapped
    if baseline.get("input_contract") != LMCACHE_LOOKUP_HASH_INPUT_CONTRACT:
        raise ContractError("baseline headroom LMCache input contract mismatch")
    baseline_input = baseline.get("input")
    if not isinstance(baseline_input, Mapping):
        raise ContractError("baseline headroom input summary is missing")
    expected_input = {**input_summary, "capacity_blocks": capacity_blocks}
    for field_name, expected in expected_input.items():
        if baseline_input.get(field_name) != expected:
            raise ContractError(
                f"baseline headroom {field_name} does not match LMCache trace"
            )
    try:
        lru = baseline["results"]["lru"]
        metrics = lru["metrics"]
    except (KeyError, TypeError) as exc:
        raise ContractError("baseline headroom LRU metrics are missing") from exc
    if lru.get("uses_future_information") is not False:
        raise ContractError("baseline headroom LRU must not use future information")
    if lru.get("replay_mode") != PRODUCTION_BOUNDED:
        raise ContractError("baseline headroom LRU is not production-bounded")
    if lru.get("access_count") != input_summary["event_count"]:
        raise ContractError("baseline headroom LRU event_count mismatch")
    return metrics


def _signal_gate(deltas: Mapping[str, Any]) -> dict[str, Any]:
    overall_gain = deltas["overall"]["continuous_prefix_hit_rate_pp"]
    phase_positive = {
        phase: (
            phase in deltas["by_phase"]
            and deltas["by_phase"][phase][
                "continuous_prefix_hit_rate_pp"
            ]
            is not None
            and deltas["by_phase"][phase][
                "continuous_prefix_hit_rate_pp"
            ]
            > 0.0
        )
        for phase in ("learn", "shift", "recall")
    }
    overall_pass = overall_gain is not None and overall_gain >= 5.0
    return {
        "overall_continuous_prefix_gain_threshold_pp": 5.0,
        "overall_continuous_prefix_gain_pp": overall_gain,
        "overall_continuous_prefix_gain_pass": overall_pass,
        "required_phase_positive": phase_positive,
        "signal_go": overall_pass and all(phase_positive.values()),
    }


def run_chain_survival_signal(
    events: Sequence[AccessEvent],
    *,
    capacity_blocks: int,
    baseline_headroom: Mapping[str, Any],
    input_summary: Mapping[str, Any],
    policy_id: str = CHAIN_SURVIVAL_POLICY_ID,
) -> dict[str, Any]:
    """Run only the formal candidate and compare to carry-forward LRU metrics."""
    if type(capacity_blocks) is not int or capacity_blocks <= 0:
        raise ContractError("chain-survival capacity_blocks must be positive")
    quality_wrapped = (
        baseline_headroom.get("schema_version")
        == WORKLOAD_QUALITY_SCHEMA_VERSION
    )
    baseline_metrics = _validate_baseline_headroom(
        baseline_headroom,
        input_summary=input_summary,
        capacity_blocks=capacity_blocks,
    )
    if policy_id == CHAIN_SURVIVAL_POLICY_ID:
        policy = GhostChainSurvivalPolicy()
    elif policy_id == EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID:
        policy = EvidenceGatedGhostChainSurvivalPolicy()
    else:
        raise ContractError(f"unsupported chain-survival policy: {policy_id}")
    resident: OrderedDict[str, _ResidentBlock] = OrderedDict()
    used_bytes = 0
    metrics = _Metrics()
    decision_count = 0
    non_lru_decision_count = 0
    fallback_count = 0
    select_samples: list[int] = []
    lru_selector_samples: list[int] = []
    decision_total_samples: list[int] = []
    lru_comparable_total_samples: list[int] = []
    current_request_id: str | None = None
    current_generation = 0
    prefix_open = True

    def finish_current_chain(event_seq: int) -> None:
        if current_request_id is not None:
            policy.finish_chain(
                current_generation,
                event_seq=event_seq,
                commit_allowed=True,
            )

    for event in events:
        if event.request_id != current_request_id:
            finish_current_chain(max(0, event.event_seq - 1))
            current_request_id = event.request_id
            current_generation += 1
            prefix_open = True

        existing = resident.get(event.logical_content_id)
        hit = existing is not None
        metrics.add(event, hit=hit, continuous_hit=hit and prefix_open)
        if not hit:
            prefix_open = False
        policy.on_access(
            event.policy_visible(chain_generation=current_generation)
        )
        if existing is not None:
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.token_count != event.token_count
                or existing.expected_group_indices != event.expected_group_indices
            ):
                raise ContractError(
                    "one LMCache content ID changes geometry during candidate replay"
                )
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            resident.move_to_end(event.logical_content_id)
            policy.on_feedback(
                ReplayFeedback(
                    event.event_seq,
                    "hit",
                    True,
                    (event.logical_content_id,),
                )
            )
            continue

        required_free_bytes = max(
            0, used_bytes + event.logical_bytes - capacity_blocks
        )
        if required_free_bytes:
            decision_started_ns = time.perf_counter_ns()
            context, _ = reconstruct_eviction_context(
                resident,
                event=event,
                required_free_bytes=required_free_bytes,
                capacity_bytes=capacity_blocks,
                replay_mode=PRODUCTION_BOUNDED,
                decision_seq=decision_count,
                allow_mixed_logical_bytes=True,
            )
            lru_started_ns = time.perf_counter_ns()
            lru_selected = _lru_fallback(
                context.candidates, required_free_bytes
            )
            lru_elapsed_ns = time.perf_counter_ns() - lru_started_ns
            lru_selector_samples.append(lru_elapsed_ns)
            started_ns = time.perf_counter_ns()
            decision = policy.select_victims(context)
            select_elapsed_ns = time.perf_counter_ns() - started_ns
            select_samples.append(select_elapsed_ns)
            if not isinstance(decision, VictimDecision):
                raise ReplayError("chain-survival policy did not return VictimDecision")
            selected, fallback_reason = _validated_selection(
                decision, context.candidates, required_free_bytes
            )
            fallback_count += int(fallback_reason is not None)
            non_lru_decision_count += int(selected != lru_selected)
            for content_id in selected:
                used_bytes -= resident.pop(content_id).logical_bytes
            policy.on_feedback(
                ReplayFeedback(
                    event.event_seq,
                    "evict",
                    True,
                    selected,
                    fallback_reason=fallback_reason,
                )
            )
            decision_total_ns = (
                time.perf_counter_ns() - decision_started_ns - lru_elapsed_ns
            )
            decision_total_samples.append(decision_total_ns)
            lru_comparable_total_samples.append(
                decision_total_ns - select_elapsed_ns + lru_elapsed_ns
            )
            decision_count += 1

        resident[event.logical_content_id] = _ResidentBlock(
            logical_content_id=event.logical_content_id,
            logical_bytes=event.logical_bytes,
            token_count=event.token_count,
            expected_group_indices=event.expected_group_indices,
            last_access_event_seq=event.event_seq,
            access_count=1,
        )
        used_bytes += event.logical_bytes
        policy.on_feedback(
            ReplayFeedback(
                event.event_seq,
                "miss_insert",
                True,
                (event.logical_content_id,),
            )
        )

    if events:
        finish_current_chain(events[-1].event_seq)
    candidate_metrics = metrics.as_row()
    deltas = _metric_deltas(baseline_metrics, candidate_metrics)
    return {
        "schema_version": CHAIN_SURVIVAL_SIGNAL_SCHEMA_VERSION,
        "analysis_only": True,
        "execution": _execution_identity(),
        "identity": {
            "policy_id": policy.policy_id,
            "replay_mode": PRODUCTION_BOUNDED,
        },
        "input": {
            **input_summary,
            "capacity_blocks": capacity_blocks,
            "input_contract": LMCACHE_LOOKUP_HASH_INPUT_CONTRACT,
        },
        "baseline": {
            "source": (
                "carry_forward_workload_quality"
                if quality_wrapped
                else "carry_forward_headroom_report"
            ),
            "lru_replay_run_count": 0,
            "workload_quality_calibration_go": (
                bool(baseline_headroom["gates"]["calibration_go"])
                if quality_wrapped
                else None
            ),
            "trace_sha256": (
                baseline_headroom["input"].get("trace_sha256")
                if quality_wrapped
                else None
            ),
            "metrics": baseline_metrics,
        },
        "candidate": {
            "policy_config": dict(policy.policy_config),
            "decision_count": decision_count,
            "non_lru_decision_count": non_lru_decision_count,
            "fallback_count": fallback_count,
            "metrics": candidate_metrics,
            "select_wall_elapsed_ns": _timing_summary(select_samples),
            "decision_total_wall_elapsed_ns": _timing_summary(
                decision_total_samples
            ),
            "state": policy.state_summary(),
        },
        "same_context_lru_control": {
            "method": "candidate_nonselector_wall_held_fixed",
            "selector_wall_elapsed_ns": _timing_summary(
                lru_selector_samples
            ),
            "comparable_decision_total_wall_elapsed_ns": _timing_summary(
                lru_comparable_total_samples
            ),
        },
        "deltas_vs_carry_forward_lru": deltas,
        "gates": _signal_gate(deltas),
        "claim_boundary": {
            "analysis_only": True,
            "summary_only": True,
            "decision_trace_emitted": False,
            "uses_synthetic_chunk_identity": True,
            "native_performance": False,
            "net_performance": False,
            "goodput": False,
            "heldout": False,
        },
    }


def build_chain_survival_signal_lmcache(
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    capacity_blocks: int,
    baseline_headroom: Mapping[str, Any],
    policy_id: str = CHAIN_SURVIVAL_POLICY_ID,
) -> dict[str, Any]:
    events, input_summary = adapt_lmcache_trace(trace_rows)
    return run_chain_survival_signal(
        events,
        capacity_blocks=capacity_blocks,
        baseline_headroom=baseline_headroom,
        input_summary=input_summary,
        policy_id=policy_id,
    )


def write_chain_survival_signal_lmcache(
    *,
    trace_path: Path,
    capacity_blocks: int,
    baseline_headroom_path: Path,
    output_path: Path,
    recorded_argv: Sequence[str] = (),
    policy_id: str = CHAIN_SURVIVAL_POLICY_ID,
) -> dict[str, Any]:
    report = build_chain_survival_signal_lmcache(
        load_jsonl(trace_path),
        capacity_blocks=capacity_blocks,
        baseline_headroom=load_json(baseline_headroom_path),
        policy_id=policy_id,
    )
    report["execution"]["argv"] = list(recorded_argv)
    write_json(output_path, report)
    return {
        "output": str(output_path),
        "policy_id": report["identity"]["policy_id"],
        "analysis_only": True,
        "decision_trace_emitted": False,
        "lru_replay_run_count": 0,
        "decision_count": report["candidate"]["decision_count"],
        "non_lru_decision_count": report["candidate"][
            "non_lru_decision_count"
        ],
        "overall_delta": report["deltas_vs_carry_forward_lru"]["overall"],
        "gates": report["gates"],
    }


__all__ = [
    "CHAIN_SURVIVAL_POLICY_ID",
    "EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID",
    "CHAIN_SURVIVAL_SIGNAL_SCHEMA_VERSION",
    "EvidenceGatedGhostChainSurvivalPolicy",
    "GhostChainSurvivalPolicy",
    "build_chain_survival_signal_lmcache",
    "run_chain_survival_signal",
    "write_chain_survival_signal_lmcache",
]
