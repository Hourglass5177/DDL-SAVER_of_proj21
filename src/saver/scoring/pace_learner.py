"""Pressure-adaptive prefix expert learning primitives.

The implementation deliberately stays independent of vLLM and the replay
runner.  Both adapters normalize their safe, currently-observed signals into
``PACECandidate`` values and share the same expert weighting, ghost feedback,
and deterministic linear-time selection code.

This is not an implementation of LeCaR, AdaHedge, or full-information regret.
Only a successfully evicted key can enter the ghost ledger, and a later recall
provides delayed partial loss for the experts that contributed to that
decision.  An entry that expires without recall is censored, not rewarded.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Sequence


PACE_EXPERTS = ("recency", "reuse_density", "prefix_frontier")
PACE_POLICY_ID = "ghost-pace.v5"
PACE_LEGACY_POLICY_ID = "ghost-pace.v4"
PACE_MISS_EWMA_ALPHA = 0.05
PACE_SCORING_CONTRACT = (
    "pace.transactional-chain-credit-compiled-prefix-frontier-tier.v6"
)
PACE_LEGACY_SCORING_CONTRACT = (
    "pace.prefix-break-feedback-compiled-prefix-frontier-tier.v5"
)
PACE_COMPILED_STATE_CONTRACT = (
    "pace.compiled-pressure-bank-candidate-tier.v2"
)
PACE_TIER_MAX = 15
PACE_PRESSURE_BINS = 16
PACE_WEIGHT_SCALE = 256
PACE_LRU_BYPASS_PRESSURE = 0.20
PACE_PREFIX_BREAK_TRUE = "true"
PACE_PREFIX_BREAK_FALSE = "false"
PACE_PREFIX_BREAK_UNKNOWN = "unknown"
PACE_PREFIX_BREAK_CLASSES = frozenset(
    {
        PACE_PREFIX_BREAK_TRUE,
        PACE_PREFIX_BREAK_FALSE,
        PACE_PREFIX_BREAK_UNKNOWN,
    }
)
PACE_PREFIX_BREAK_TRACKER_CAP = 4096


def pace_prefix_break_feedback_scale(
    prefix_break_recall: str,
) -> float | None:
    """Return the frozen v4 loss multiplier for one completed recall.

    Unknown is deliberately represented by ``None`` rather than zero so a
    caller cannot accidentally turn missing classification into ordinary
    post-break feedback.
    """

    if prefix_break_recall == PACE_PREFIX_BREAK_TRUE:
        return 1.0
    if prefix_break_recall == PACE_PREFIX_BREAK_FALSE:
        return 0.25
    if prefix_break_recall == PACE_PREFIX_BREAK_UNKNOWN:
        return None
    raise ValueError("PACE prefix-break recall class is invalid")


class _PrefixBreakDescriptor:
    __slots__ = (
        "generation",
        "next_position",
        "chain_intact",
        "invalid",
        "pending_position",
        "expected_groups",
        "seen_groups",
        "missed",
        "pending_outcomes",
        "observed_results",
        "fingerprint",
    )

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self.next_position = 0
        self.chain_intact = True
        self.invalid = False
        self.pending_position: int | None = None
        self.expected_groups = 0
        self.seen_groups = 0
        self.missed = False
        self.pending_outcomes = 0
        self.observed_results = 0
        self.fingerprint = 0


@dataclass(frozen=True)
class PrefixBreakFinishResult:
    """Strict identifier-free transaction closure returned at request finish."""

    generation: int
    commit: bool
    abort_reason: str | None
    observed_results: int


class PrefixBreakOutcomeTracker:
    """Bounded data-layer classifier for already-completed logical results.

    The tracker may use a request descriptor as its private key, but neither
    that key nor future request length is returned to the policy.  A logical
    result closes only after every expected physical group has been observed.
    Out-of-order, incomplete, evicted, or otherwise ambiguous state produces
    ``unknown`` and can never fail open to the quarter-loss class.
    """

    def __init__(
        self,
        *,
        max_descriptors: int = PACE_PREFIX_BREAK_TRACKER_CAP,
        max_outcomes: int = PACE_PREFIX_BREAK_TRACKER_CAP,
    ) -> None:
        if (
            isinstance(max_descriptors, bool)
            or isinstance(max_outcomes, bool)
            or max_descriptors <= 0
            or max_outcomes <= 0
            or max_descriptors > PACE_PREFIX_BREAK_TRACKER_CAP
            or max_outcomes > PACE_PREFIX_BREAK_TRACKER_CAP
        ):
            raise ValueError(
                "PACE prefix-break tracker caps must be in "
                f"[1, {PACE_PREFIX_BREAK_TRACKER_CAP}]"
            )
        self.max_descriptors = int(max_descriptors)
        self.max_outcomes = int(max_outcomes)
        self._descriptors: OrderedDict[Any, _PrefixBreakDescriptor] = OrderedDict()
        self._outcomes: OrderedDict[
            tuple[Any, int, Any], tuple[int, str, int]
        ] = OrderedDict()
        self._next_generation = 1
        self._next_outcome_sequence = 1
        self._descriptor_fingerprint = 0
        self._outcome_fingerprint = 0
        self._aborted_generations: OrderedDict[int, str] = OrderedDict()
        self._aborted_generation_fingerprint = 0
        self.descriptor_evictions = 0
        self.outcome_evictions = 0
        self.incomplete_finishes = 0
        self.rollback_finishes = 0
        self.invalid_finishes = 0
        self.unknown_results = 0

    @staticmethod
    def _fingerprint(value: Any) -> int:
        payload = repr(value).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def _descriptor_value(
        self,
        descriptor: _PrefixBreakDescriptor,
    ) -> tuple[Any, ...]:
        return (
            "pace-prefix-break-descriptor-v1",
            descriptor.generation,
            descriptor.next_position,
            descriptor.chain_intact,
            descriptor.invalid,
            descriptor.pending_position,
            descriptor.expected_groups,
            descriptor.seen_groups,
            descriptor.missed,
            descriptor.pending_outcomes,
            descriptor.observed_results,
        )

    def _remove_descriptor_fingerprint(
        self,
        descriptor: _PrefixBreakDescriptor,
    ) -> None:
        self._descriptor_fingerprint ^= descriptor.fingerprint

    def _add_descriptor_fingerprint(
        self,
        descriptor: _PrefixBreakDescriptor,
    ) -> None:
        descriptor.fingerprint = self._fingerprint(
            self._descriptor_value(descriptor)
        )
        self._descriptor_fingerprint ^= descriptor.fingerprint

    def start(self, descriptor_id: Any) -> int:
        """Register a request and return its opaque monotonic generation."""

        try:
            hash(descriptor_id)
        except TypeError as exc:
            raise ValueError("PACE prefix-break descriptor must be hashable") from exc
        descriptor = self._descriptors.get(descriptor_id)
        if descriptor is not None:
            self._descriptors.move_to_end(descriptor_id)
            return descriptor.generation
        descriptor = _PrefixBreakDescriptor(self._next_generation)
        self._next_generation += 1
        self._descriptors[descriptor_id] = descriptor
        self._add_descriptor_fingerprint(descriptor)
        while len(self._descriptors) > self.max_descriptors:
            _evicted_id, evicted = self._descriptors.popitem(last=False)
            self._remove_descriptor_fingerprint(evicted)
            self.descriptor_evictions += 1
            self._abort_generation(
                evicted.generation, "descriptor_capacity_eviction"
            )
        return descriptor.generation

    def _abort_generation(self, generation: int, reason: str) -> None:
        previous = self._aborted_generations.pop(generation, None)
        if previous is not None:
            self._aborted_generation_fingerprint ^= self._fingerprint(
                ("pace-prefix-break-abort-v1", generation, previous)
            )
        self._aborted_generations[generation] = reason
        self._aborted_generation_fingerprint ^= self._fingerprint(
            ("pace-prefix-break-abort-v1", generation, reason)
        )
        while len(self._aborted_generations) > self.max_descriptors:
            old_generation, old_reason = self._aborted_generations.popitem(
                last=False
            )
            self._aborted_generation_fingerprint ^= self._fingerprint(
                ("pace-prefix-break-abort-v1", old_generation, old_reason)
            )

    def drain_aborted_generations(self) -> tuple[tuple[int, str], ...]:
        """Return opaque generations invalidated by cap/order failures."""

        aborted = tuple(self._aborted_generations.items())
        self._aborted_generations.clear()
        self._aborted_generation_fingerprint = 0
        return aborted

    def _invalidate_descriptor(
        self,
        descriptor: _PrefixBreakDescriptor,
        reason: str,
    ) -> None:
        descriptor.invalid = True
        self._abort_generation(descriptor.generation, reason)

    def _record_outcome(
        self,
        descriptor_id: Any,
        outcome_key: Any,
        *,
        generation: int,
        outcome: str,
    ) -> None:
        key = (descriptor_id, generation, outcome_key)
        previous = self._outcomes.pop(key, None)
        if previous is not None:
            self._outcome_fingerprint ^= previous[2]
        else:
            descriptor = self._descriptors.get(descriptor_id)
            if descriptor is not None and descriptor.generation == generation:
                descriptor.pending_outcomes += 1
        outcome_sequence = self._next_outcome_sequence
        self._next_outcome_sequence += 1
        fingerprint = self._fingerprint(
            (
                "pace-prefix-break-outcome-v2",
                outcome_sequence,
                generation,
                outcome_key,
                outcome,
            )
        )
        self._outcomes[key] = (generation, outcome, fingerprint)
        self._outcome_fingerprint ^= fingerprint
        while len(self._outcomes) > self.max_outcomes:
            old_key, old = self._outcomes.popitem(last=False)
            self._outcome_fingerprint ^= old[2]
            self.outcome_evictions += 1
            old_descriptor = self._descriptors.get(old_key[0])
            if (
                old_descriptor is not None
                and old_descriptor.generation == old[0]
            ):
                current_descriptor = (
                    old_key[0] == descriptor_id
                    and old_descriptor.generation == generation
                )
                if not current_descriptor:
                    self._remove_descriptor_fingerprint(old_descriptor)
                old_descriptor.pending_outcomes = max(
                    0, old_descriptor.pending_outcomes - 1
                )
                self._invalidate_descriptor(
                    old_descriptor, "outcome_capacity_eviction"
                )
                if not current_descriptor:
                    self._add_descriptor_fingerprint(old_descriptor)

    def observe_group_result(
        self,
        descriptor_id: Any,
        outcome_key: Any,
        *,
        generation: int,
        logical_position: int,
        group_index: int,
        expected_groups: int,
        missed: bool,
    ) -> tuple[bool, str]:
        """Observe one physical result and return ``(closed, class)``."""

        for value, name, minimum in (
            (logical_position, "logical_position", 0),
            (group_index, "group_index", 0),
            (expected_groups, "expected_groups", 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"PACE prefix-break {name} must be an integer >= {minimum}"
                )
        if group_index >= expected_groups:
            raise ValueError("PACE prefix-break group is outside geometry")
        if not isinstance(missed, bool):
            raise ValueError("PACE prefix-break missed flag must be boolean")

        descriptor = self._descriptors.get(descriptor_id)
        if descriptor is None or descriptor.generation != generation:
            self.unknown_results += 1
            return False, PACE_PREFIX_BREAK_UNKNOWN
        self._descriptors.move_to_end(descriptor_id)
        self._remove_descriptor_fingerprint(descriptor)
        if descriptor.pending_position is None:
            descriptor.pending_position = logical_position
            descriptor.expected_groups = expected_groups
        elif (
            logical_position != descriptor.pending_position
            or expected_groups != descriptor.expected_groups
        ):
            self._invalidate_descriptor(
                descriptor, "interleaved_or_geometry_changed"
            )
            descriptor.pending_position = logical_position
            descriptor.expected_groups = expected_groups
            descriptor.seen_groups = 0
            descriptor.missed = False
        if logical_position != descriptor.next_position:
            self._invalidate_descriptor(descriptor, "out_of_order")
        group_bit = 1 << group_index
        if descriptor.seen_groups & group_bit:
            self._invalidate_descriptor(descriptor, "duplicate_group")
        descriptor.seen_groups |= group_bit
        descriptor.missed = descriptor.missed or missed

        closed = descriptor.seen_groups == (1 << expected_groups) - 1
        outcome = PACE_PREFIX_BREAK_UNKNOWN
        if closed:
            descriptor.observed_results += 1
            closed_missed = descriptor.missed
            if not descriptor.invalid and closed_missed:
                outcome = (
                    PACE_PREFIX_BREAK_TRUE
                    if descriptor.chain_intact
                    else PACE_PREFIX_BREAK_FALSE
                )
            if closed_missed:
                descriptor.chain_intact = False
            if descriptor.invalid:
                self.unknown_results += 1
            descriptor.next_position = max(
                descriptor.next_position + 1,
                logical_position + 1,
            )
            descriptor.pending_position = None
            descriptor.expected_groups = 0
            descriptor.seen_groups = 0
            descriptor.missed = False
            if closed_missed:
                self._record_outcome(
                    descriptor_id,
                    outcome_key,
                    generation=descriptor.generation,
                    outcome=outcome,
                )
        self._add_descriptor_fingerprint(descriptor)
        return closed, outcome

    def consume_outcome(
        self,
        descriptor_id: Any,
        outcome_key: Any,
        *,
        generation: int,
    ) -> str:
        record = self._outcomes.pop(
            (descriptor_id, generation, outcome_key), None
        )
        if record is None:
            self.unknown_results += 1
            descriptor = self._descriptors.get(descriptor_id)
            if descriptor is not None and descriptor.generation == generation:
                self._remove_descriptor_fingerprint(descriptor)
                self._invalidate_descriptor(
                    descriptor, "missing_or_evicted_outcome"
                )
                self._add_descriptor_fingerprint(descriptor)
            return PACE_PREFIX_BREAK_UNKNOWN
        generation, outcome, fingerprint = record
        self._outcome_fingerprint ^= fingerprint
        descriptor = self._descriptors.get(descriptor_id)
        if descriptor is None or descriptor.generation != generation:
            self.unknown_results += 1
            return PACE_PREFIX_BREAK_UNKNOWN
        self._remove_descriptor_fingerprint(descriptor)
        descriptor.pending_outcomes = max(0, descriptor.pending_outcomes - 1)
        self._add_descriptor_fingerprint(descriptor)
        if descriptor.invalid:
            self.unknown_results += 1
            return PACE_PREFIX_BREAK_UNKNOWN
        return outcome

    def finish(
        self,
        descriptor_id: Any,
        *,
        generation: int,
        rollback: bool = False,
    ) -> PrefixBreakFinishResult:
        """Close one chain and return an explicit commit/abort decision."""

        if not isinstance(rollback, bool):
            raise ValueError("PACE prefix-break rollback flag must be boolean")
        descriptor = self._descriptors.get(descriptor_id)
        if descriptor is None or descriptor.generation != generation:
            self.invalid_finishes += 1
            return PrefixBreakFinishResult(
                generation, False, "missing_or_evicted_descriptor", 0
            )
        self._descriptors.pop(descriptor_id)
        self._remove_descriptor_fingerprint(descriptor)
        incomplete = (
            descriptor.pending_position is not None
            or descriptor.pending_outcomes > 0
        )
        if incomplete:
            self.incomplete_finishes += 1
        if rollback:
            self.rollback_finishes += 1
            reason = "rollback"
        elif descriptor.invalid:
            self.invalid_finishes += 1
            reason = "tracker_invalid"
        elif incomplete:
            reason = "incomplete"
        else:
            reason = None
        if reason is not None:
            self._abort_generation(generation, reason)
        return PrefixBreakFinishResult(
            generation,
            reason is None,
            reason,
            descriptor.observed_results,
        )

    def snapshot(self) -> dict[str, Any]:
        """Return an O(1), identifier-free digest projection."""

        return {
            "contract": "pace.prefix-break-outcome-tracker.v2",
            "max_descriptors": self.max_descriptors,
            "max_outcomes": self.max_outcomes,
            "next_generation": self._next_generation,
            "next_outcome_sequence": self._next_outcome_sequence,
            "descriptor_count": len(self._descriptors),
            "outcome_count": len(self._outcomes),
            "descriptor_evictions": self.descriptor_evictions,
            "outcome_evictions": self.outcome_evictions,
            "incomplete_finishes": self.incomplete_finishes,
            "rollback_finishes": self.rollback_finishes,
            "invalid_finishes": self.invalid_finishes,
            "unknown_results": self.unknown_results,
            "pending_abort_count": len(self._aborted_generations),
            "descriptor_fingerprint": f"{self._descriptor_fingerprint:064x}",
            "outcome_fingerprint": f"{self._outcome_fingerprint:064x}",
            "aborted_generation_fingerprint": (
                f"{self._aborted_generation_fingerprint:064x}"
            ),
        }

    def clear(self) -> None:
        self._descriptors.clear()
        self._outcomes.clear()
        self._next_generation = 1
        self._next_outcome_sequence = 1
        self._descriptor_fingerprint = 0
        self._outcome_fingerprint = 0
        self._aborted_generations.clear()
        self._aborted_generation_fingerprint = 0
        self.descriptor_evictions = 0
        self.outcome_evictions = 0
        self.incomplete_finishes = 0
        self.rollback_finishes = 0
        self.invalid_finishes = 0
        self.unknown_results = 0


def _finite_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def pace_effective_pressure(
    cpu_pressure: float | None,
    recent_miss_pressure: float | None,
) -> float:
    """Blend safe capacity occupancy with recent observed replacement churn."""

    if recent_miss_pressure is None:
        return 0.5 if cpu_pressure is None else _finite_unit(cpu_pressure)
    miss_pressure = _finite_unit(recent_miss_pressure)
    if cpu_pressure is None:
        return miss_pressure
    # Occupancy is normally near one whenever replacement runs, so it is only
    # a small floor.  Recent observed misses carry the useful load/working-set
    # signal and adapt on roughly a twenty-observation horizon.
    return 0.15 * _finite_unit(cpu_pressure) + 0.85 * miss_pressure


class PACEPressureEpisodeTracker:
    """Constant-state low/high episodes derived only from observed pressure."""

    snapshot_version = 1

    def __init__(
        self,
        *,
        high_threshold: float = PACE_LRU_BYPASS_PRESSURE,
    ) -> None:
        if (
            not math.isfinite(high_threshold)
            or not 0.0 <= high_threshold <= 1.0
        ):
            raise ValueError("PACE episode threshold must be finite and in [0, 1]")
        self.high_threshold = float(high_threshold)
        self.current_generation = 0
        self.current_regime: str | None = None
        self.previous_generation: int | None = None
        self.previous_regime: str | None = None
        self.regime_switches = 0
        self.observation_count = 0

    def observe(self, pressure: float) -> int:
        bounded = _finite_unit(pressure)
        regime = "high" if bounded > self.high_threshold else "low"
        self.observation_count += 1
        if self.current_regime is None:
            self.current_generation = 1
            self.current_regime = regime
        elif regime != self.current_regime:
            self.previous_generation = self.current_generation
            self.previous_regime = self.current_regime
            self.current_generation += 1
            self.current_regime = regime
            self.regime_switches += 1
        return self.current_generation

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": "pace.observed-pressure-episode.v1",
            "high_threshold": self.high_threshold,
            "current_generation": self.current_generation,
            "current_regime": self.current_regime,
            "previous_generation": self.previous_generation,
            "previous_regime": self.previous_regime,
            "regime_switches": self.regime_switches,
            "observation_count": self.observation_count,
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
    ) -> "PACEPressureEpisodeTracker":
        expected = {
            "snapshot_version",
            "contract",
            "high_threshold",
            "current_generation",
            "current_regime",
            "previous_generation",
            "previous_regime",
            "regime_switches",
            "observation_count",
        }
        if (
            set(snapshot) != expected
            or snapshot.get("snapshot_version") != cls.snapshot_version
            or snapshot.get("contract") != "pace.observed-pressure-episode.v1"
        ):
            raise ValueError("PACE pressure episode snapshot identity is invalid")
        high_threshold = snapshot["high_threshold"]
        if (
            isinstance(high_threshold, bool)
            or not isinstance(high_threshold, (int, float))
            or not math.isfinite(float(high_threshold))
            or not 0.0 <= float(high_threshold) <= 1.0
        ):
            raise ValueError("PACE pressure episode threshold is invalid")
        tracker = cls(high_threshold=float(high_threshold))

        def count(name: str, *, optional: bool = False) -> int | None:
            value = snapshot[name]
            if optional and value is None:
                return None
            if type(value) is not int or value < 0:
                raise ValueError(f"PACE pressure episode {name} is invalid")
            return value

        current_generation = count("current_generation")
        previous_generation = count("previous_generation", optional=True)
        current_regime = snapshot["current_regime"]
        previous_regime = snapshot["previous_regime"]
        if current_regime not in {None, "low", "high"}:
            raise ValueError("PACE pressure episode current regime is invalid")
        if previous_regime not in {None, "low", "high"}:
            raise ValueError("PACE pressure episode previous regime is invalid")
        if (current_generation == 0) != (current_regime is None):
            raise ValueError("PACE pressure episode current state is inconsistent")
        if (previous_generation is None) != (previous_regime is None):
            raise ValueError("PACE pressure episode previous state is inconsistent")
        if previous_generation is not None and not (
            0 < previous_generation < current_generation
        ):
            raise ValueError("PACE pressure episode generations are inconsistent")
        tracker.current_generation = int(current_generation)
        tracker.current_regime = current_regime
        tracker.previous_generation = previous_generation
        tracker.previous_regime = previous_regime
        tracker.regime_switches = int(count("regime_switches"))
        tracker.observation_count = int(count("observation_count"))
        if (
            tracker.regime_switches > tracker.observation_count
            or tracker.current_generation != tracker.regime_switches + int(
                tracker.observation_count > 0
            )
            or tracker.current_generation > tracker.observation_count
            or (tracker.current_generation < 2)
            != (tracker.previous_generation is None)
            or (
                tracker.previous_generation is not None
                and tracker.previous_generation != tracker.current_generation - 1
            )
            or (
                tracker.previous_regime is not None
                and tracker.previous_regime == tracker.current_regime
            )
        ):
            raise ValueError("PACE pressure episode counters are inconsistent")
        return tracker


def _normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    finite = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
    low = min(finite)
    high = max(finite)
    if high <= low:
        return [0.5 for _value in finite]
    scale = high - low
    return [(value - low) / scale for value in finite]


def _normalize_weights(values: Sequence[float]) -> list[float]:
    bounded = [max(1e-12, float(value)) for value in values]
    total = sum(bounded)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / len(PACE_EXPERTS) for _expert in PACE_EXPERTS]
    return [value / total for value in bounded]


def _normalize_blame(values: Sequence[float]) -> list[float]:
    """Normalize causal contribution while preserving exact zero blame."""

    bounded = [
        float(value)
        if math.isfinite(float(value)) and float(value) > 0.0
        else 0.0
        for value in values
    ]
    total = sum(bounded)
    if total <= 0.0:
        return [1.0 / len(PACE_EXPERTS) for _expert in PACE_EXPERTS]
    return [value / total for value in bounded]


@dataclass(frozen=True)
class PACEChainCommit:
    """One bounded learner update emitted only when an opaque chain closes."""

    feedback_class: str
    pressure: float
    feedback_weight: float
    losses: tuple[float, float, float]
    update_fast: bool
    update_slow: bool
    source_count: int
    eviction_episode_generation: int | None


class _PACEChainCredit:
    __slots__ = (
        "invalid",
        "invalid_reason",
        "true_count",
        "true_mass",
        "true_pressure_mass",
        "true_blame_mass",
        "true_episode_generation",
        "false_count",
        "false_mass",
        "false_pressure_mass",
        "false_blame_mass",
    )

    def __init__(self) -> None:
        self.invalid = False
        self.invalid_reason: str | None = None
        self.true_count = 0
        self.true_mass = 0.0
        self.true_pressure_mass = 0.0
        self.true_blame_mass = [0.0, 0.0, 0.0]
        self.true_episode_generation: int | None = None
        self.false_count = 0
        self.false_mass = 0.0
        self.false_pressure_mass = 0.0
        self.false_blame_mass = [0.0, 0.0, 0.0]


class PACEChainCreditLedger:
    """Bounded request-chain credit transactions with identifier-free digest.

    A generation is an opaque monotonic integer allocated by the prefix-break
    tracker.  Recalled Ghosts stage constant-size sufficient statistics here;
    no learner state changes until ``finish`` commits the generation.
    """

    snapshot_version = 1

    def __init__(
        self,
        *,
        max_chains: int = PACE_PREFIX_BREAK_TRACKER_CAP,
        high_threshold: float = PACE_LRU_BYPASS_PRESSURE,
    ) -> None:
        if (
            type(max_chains) is not int
            or not 0 < max_chains <= PACE_PREFIX_BREAK_TRACKER_CAP
        ):
            raise ValueError("PACE chain credit cap is invalid")
        if (
            not math.isfinite(high_threshold)
            or not 0.0 <= high_threshold <= 1.0
        ):
            raise ValueError("PACE chain credit threshold is invalid")
        self.max_chains = max_chains
        self.high_threshold = float(high_threshold)
        self._chains: OrderedDict[int, _PACEChainCredit] = OrderedDict()
        self._fingerprint = 0
        self.staged_recalls = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0
        self.true_updates = 0
        self.false_updates = 0
        self.coalesced_false_recalls = 0

    @staticmethod
    def _strict_generation(value: Any, label: str) -> int:
        if type(value) is not int or value <= 0:
            raise ValueError(f"PACE {label} generation must be positive")
        return value

    @staticmethod
    def _entry_fingerprint(generation: int, entry: _PACEChainCredit) -> int:
        payload = (
            "pace-chain-credit-v1",
            generation,
            entry.invalid,
            entry.invalid_reason,
            entry.true_count,
            entry.true_mass,
            entry.true_pressure_mass,
            tuple(entry.true_blame_mass),
            entry.true_episode_generation,
            entry.false_count,
            entry.false_mass,
            entry.false_pressure_mass,
            tuple(entry.false_blame_mass),
        )
        return int.from_bytes(
            hashlib.sha256(repr(payload).encode("utf-8")).digest(), "big"
        )

    def _remove_fingerprint(
        self, generation: int, entry: _PACEChainCredit
    ) -> None:
        self._fingerprint ^= self._entry_fingerprint(generation, entry)

    def _add_fingerprint(
        self, generation: int, entry: _PACEChainCredit
    ) -> None:
        self._fingerprint ^= self._entry_fingerprint(generation, entry)

    def _entry(self, generation: int) -> _PACEChainCredit:
        entry = self._chains.get(generation)
        if entry is not None:
            self._chains.move_to_end(generation)
            return entry
        while len(self._chains) >= self.max_chains:
            old_generation, old_entry = self._chains.popitem(last=False)
            self._remove_fingerprint(old_generation, old_entry)
            self.capacity_aborts += 1
            self.aborted_chains += 1
        entry = _PACEChainCredit()
        self._chains[generation] = entry
        self._add_fingerprint(generation, entry)
        return entry

    def stage(
        self,
        generation: int,
        *,
        feedback_class: str,
        feedback_scale: float | None,
        pressure: float,
        expert_blame: Mapping[str, float],
        eviction_episode_generation: int,
    ) -> None:
        generation = self._strict_generation(generation, "chain")
        eviction_episode_generation = self._strict_generation(
            eviction_episode_generation, "eviction episode"
        )
        if feedback_class not in PACE_PREFIX_BREAK_CLASSES:
            raise ValueError("PACE chain feedback class is invalid")
        bounded_pressure = _finite_unit(pressure)
        blame = _normalize_blame(
            [float(expert_blame.get(expert, 0.0)) for expert in PACE_EXPERTS]
        )
        if feedback_class == PACE_PREFIX_BREAK_UNKNOWN:
            if feedback_scale is not None:
                raise ValueError("PACE unknown chain feedback must have null scale")
            scale = 0.0
        else:
            if (
                isinstance(feedback_scale, bool)
                or not isinstance(feedback_scale, (int, float))
                or not math.isfinite(float(feedback_scale))
                or not 0.0 <= float(feedback_scale) <= 1.0
            ):
                raise ValueError("PACE chain feedback scale is invalid")
            scale = float(feedback_scale)
            if feedback_class == PACE_PREFIX_BREAK_FALSE and scale > 0.25:
                raise ValueError("PACE false chain feedback exceeds quarter scale")

        entry = self._entry(generation)
        self._remove_fingerprint(generation, entry)
        self.staged_recalls += 1
        if feedback_class == PACE_PREFIX_BREAK_UNKNOWN:
            entry.invalid = True
            entry.invalid_reason = "unknown_feedback"
        elif feedback_class == PACE_PREFIX_BREAK_TRUE:
            entry.true_count += 1
            if entry.true_count > 1:
                entry.invalid = True
                entry.invalid_reason = "duplicate_true_feedback"
            if scale > 0.0:
                entry.true_mass += scale
                entry.true_pressure_mass += scale * bounded_pressure
                for index, value in enumerate(blame):
                    entry.true_blame_mass[index] += scale * value
                if entry.true_episode_generation is None:
                    entry.true_episode_generation = eviction_episode_generation
                elif entry.true_episode_generation != eviction_episode_generation:
                    entry.invalid = True
                    entry.invalid_reason = "mixed_true_eviction_episodes"
        else:
            entry.false_count += 1
            if scale > 0.0:
                entry.false_mass += scale
                entry.false_pressure_mass += scale * bounded_pressure
                for index, value in enumerate(blame):
                    entry.false_blame_mass[index] += scale * value
        self._add_fingerprint(generation, entry)

    def abort(self, generation: int, reason: str) -> bool:
        generation = self._strict_generation(generation, "chain")
        if not isinstance(reason, str) or not reason:
            raise ValueError("PACE chain abort reason is invalid")
        entry = self._chains.pop(generation, None)
        if entry is None:
            return False
        self._remove_fingerprint(generation, entry)
        self.aborted_chains += 1
        return True

    def contains(self, generation: int) -> bool:
        """Return whether an opaque generation currently owns staged credit."""

        generation = self._strict_generation(generation, "chain")
        return generation in self._chains

    @staticmethod
    def _weighted_blame(
        blame_mass: Sequence[float], total_mass: float
    ) -> tuple[float, float, float]:
        normalized = _normalize_blame(
            [value / total_mass for value in blame_mass]
        )
        return tuple(normalized)  # type: ignore[return-value]

    def finish(
        self,
        generation: int,
        *,
        commit_allowed: bool,
        current_episode_generation: int,
        current_regime: str,
    ) -> tuple[PACEChainCommit, ...]:
        generation = self._strict_generation(generation, "chain")
        current_episode_generation = self._strict_generation(
            current_episode_generation, "current episode"
        )
        if not isinstance(commit_allowed, bool):
            raise ValueError("PACE chain commit flag must be boolean")
        if current_regime not in {"low", "high"}:
            raise ValueError("PACE chain current regime is invalid")
        entry = self._chains.pop(generation, None)
        if entry is None:
            return ()
        self._remove_fingerprint(generation, entry)
        if not commit_allowed or entry.invalid:
            self.aborted_chains += 1
            return ()

        commits: list[PACEChainCommit] = []
        if entry.true_mass > 0.0:
            pressure = entry.true_pressure_mass / entry.true_mass
            episode = entry.true_episode_generation
            commits.append(
                PACEChainCommit(
                    PACE_PREFIX_BREAK_TRUE,
                    pressure,
                    min(1.0, entry.true_mass),
                    self._weighted_blame(
                        entry.true_blame_mass, entry.true_mass
                    ),
                    bool(
                        current_regime == "high"
                        and pressure > self.high_threshold
                        and episode == current_episode_generation
                    ),
                    True,
                    entry.true_count,
                    episode,
                )
            )
        if entry.false_mass > 0.0:
            false_blame = self._weighted_blame(
                entry.false_blame_mass, entry.false_mass
            )
            recency_reuse_total = false_blame[0] + false_blame[1]
            if recency_reuse_total > 0.0:
                commits.append(
                    PACEChainCommit(
                        PACE_PREFIX_BREAK_FALSE,
                        entry.false_pressure_mass / entry.false_mass,
                        min(0.25, entry.false_mass),
                        (
                            false_blame[0] / recency_reuse_total,
                            false_blame[1] / recency_reuse_total,
                            0.0,
                        ),
                        False,
                        True,
                        entry.false_count,
                        None,
                    )
                )
            self.coalesced_false_recalls += max(0, entry.false_count - 1)
        self.committed_chains += 1
        self.true_updates += int(any(
            commit.feedback_class == PACE_PREFIX_BREAK_TRUE
            for commit in commits
        ))
        self.false_updates += int(
            any(
                commit.feedback_class == PACE_PREFIX_BREAK_FALSE
                for commit in commits
            )
        )
        return tuple(commits)

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": "pace.transactional-chain-credit.v1",
            "max_chains": self.max_chains,
            "high_threshold": self.high_threshold,
            "active_chain_count": len(self._chains),
            "active_chain_fingerprint": f"{self._fingerprint:064x}",
            "staged_recalls": self.staged_recalls,
            "committed_chains": self.committed_chains,
            "aborted_chains": self.aborted_chains,
            "capacity_aborts": self.capacity_aborts,
            "true_updates": self.true_updates,
            "false_updates": self.false_updates,
            "coalesced_false_recalls": self.coalesced_false_recalls,
        }

    def clear(self) -> None:
        self._chains.clear()
        self._fingerprint = 0
        self.staged_recalls = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0
        self.true_updates = 0
        self.false_updates = 0
        self.coalesced_false_recalls = 0


def _strict_tier(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not 0 <= value <= PACE_TIER_MAX:
        raise ValueError(f"{name} must be in [0, {PACE_TIER_MAX}]")
    return value


def compile_recency_tier(*, current_step: int, last_access_step: int) -> int:
    """Compile observed recency without logarithms or window normalization."""

    if type(current_step) is not int or current_step < 0:
        raise ValueError("current_step must be a non-negative integer")
    if type(last_access_step) is not int or last_access_step < 0:
        raise ValueError("last_access_step must be a non-negative integer")
    age_steps = max(0, current_step - last_access_step)
    return min(PACE_TIER_MAX, age_steps.bit_length())


class PACEProtection(NamedTuple):
    """Compact protection computed only from already-observed candidate state."""

    reuse_tier: int
    frontier_tier: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": PACE_COMPILED_STATE_CONTRACT,
            "reuse_tier": self.reuse_tier,
            "frontier_tier": self.frontier_tier,
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACEProtection":
        if set(snapshot) != {"contract", "reuse_tier", "frontier_tier"}:
            raise ValueError("PACE compiled protection fields are invalid")
        if snapshot.get("contract") != PACE_COMPILED_STATE_CONTRACT:
            raise ValueError("PACE compiled protection identity is invalid")
        return cls(
            _strict_tier(snapshot["reuse_tier"], "reuse_tier"),
            _strict_tier(snapshot["frontier_tier"], "frontier_tier"),
        )


def compile_candidate_protection(
    *,
    access_count: int,
    reuse_count: int,
    token_start: int,
    token_count: int,
    shared_prefix_degree: int | None = None,
    dependent_count: int | None = None,
    is_complete: bool | None = None,
    position_known: bool = True,
) -> PACEProtection:
    """Compile reuse and observed prefix-frontier evidence into bounded tiers.

    ``token_start`` is the first observed position, not a future request length.
    Unknown production-only signals contribute no evidence.  Callers may run
    this at successful-ready/feedback time and pass the result back verbatim;
    the raw fallback in the eviction engine calls this same function.
    """

    def observed_count(value: Any, name: str, *, positive: bool = False) -> int:
        if type(value) is not int or value < int(positive):
            qualifier = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be a {qualifier} integer")
        return value

    accesses = observed_count(access_count, "access_count")
    reuses = observed_count(reuse_count, "reuse_count")
    shared = (
        0
        if shared_prefix_degree is None
        else observed_count(shared_prefix_degree, "shared_prefix_degree")
    )
    dependents = (
        0
        if dependent_count is None
        else observed_count(dependent_count, "dependent_count")
    )
    if not isinstance(position_known, bool):
        raise ValueError("position_known must be boolean")
    tokens = observed_count(token_count, "token_count", positive=True)
    position_blocks = observed_count(token_start, "token_start") // tokens

    reuse_tier = min(
        PACE_TIER_MAX,
        2 * reuses.bit_length()
        + max(0, accesses - 1).bit_length()
        + shared.bit_length(),
    )
    # Earlier observed blocks guard more of a continuous prefix.  Dependents,
    # active sharing, and a completed owner strengthen only observed evidence.
    position_protection = (
        max(0, 10 - position_blocks.bit_length())
        if position_known
        else 0
    )
    frontier_tier = min(
        PACE_TIER_MAX,
        position_protection
        + min(4, dependents.bit_length())
        + min(3, shared.bit_length())
        + int(is_complete is True),
    )
    return PACEProtection(reuse_tier, frontier_tier)


class PACECompiledWeights(NamedTuple):
    """Quantized expert weights compiled once per learner update/pressure bin."""

    learner_update_count: int
    pressure_bin: int
    recency: int
    reuse_density: int
    prefix_frontier: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": PACE_COMPILED_STATE_CONTRACT,
            "learner_update_count": self.learner_update_count,
            "pressure_bin": self.pressure_bin,
            "recency": self.recency,
            "reuse_density": self.reuse_density,
            "prefix_frontier": self.prefix_frontier,
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACECompiledWeights":
        expected = {
            "contract",
            "learner_update_count",
            "pressure_bin",
            *PACE_EXPERTS,
        }
        if set(snapshot) != expected:
            raise ValueError("PACE compiled weight fields are invalid")
        if snapshot.get("contract") != PACE_COMPILED_STATE_CONTRACT:
            raise ValueError("PACE compiled weight identity is invalid")
        update_count = snapshot["learner_update_count"]
        pressure_bin = snapshot["pressure_bin"]
        coefficients = [snapshot[expert] for expert in PACE_EXPERTS]
        if (
            isinstance(update_count, bool)
            or not isinstance(update_count, int)
            or update_count < 0
            or isinstance(pressure_bin, bool)
            or not isinstance(pressure_bin, int)
            or not 0 <= pressure_bin <= PACE_PRESSURE_BINS
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for value in coefficients
            )
            or sum(coefficients) != PACE_WEIGHT_SCALE
        ):
            raise ValueError("PACE compiled weights are invalid")
        return cls(update_count, pressure_bin, *coefficients)


def pace_evictability_tier(
    recency_tier: int,
    reuse_tier: int,
    frontier_tier: int,
    compiled: PACECompiledWeights,
) -> int:
    """Combine three validated integer tiers with compiled expert weights."""

    # Validated coefficients sum to 256 and tiers are in [0, 15], so the
    # rounded result is already bounded.  The shift is exact and keeps this
    # shared production/replay primitive cheap enough for one call/candidate.
    return (
        compiled[2] * recency_tier
        + compiled[3] * (15 - reuse_tier)
        + compiled[4] * (15 - frontier_tier)
        + 128
    ) >> 8


def pace_expert_blame(
    recency_tier: int,
    reuse_tier: int,
    frontier_tier: int,
    compiled: PACECompiledWeights,
) -> tuple[float, float, float]:
    """Return selected-victim expert contribution shares without mappings."""

    contributions = (
        compiled.recency * recency_tier,
        compiled.reuse_density * (PACE_TIER_MAX - reuse_tier),
        compiled.prefix_frontier * (PACE_TIER_MAX - frontier_tier),
    )
    total = sum(contributions)
    if total <= 0:
        return (
            compiled.recency / PACE_WEIGHT_SCALE,
            compiled.reuse_density / PACE_WEIGHT_SCALE,
            compiled.prefix_frontier / PACE_WEIGHT_SCALE,
        )
    return tuple(value / total for value in contributions)  # type: ignore[return-value]


@dataclass(frozen=True)
class PACECandidate:
    """Safe normalized state for one complete eviction unit."""

    key: Any
    logical_bytes: int
    token_start: int
    token_count: int
    age_steps: int
    access_count: int
    reuse_count: int = 0
    # Logical replay cannot observe production active-request sharing.  Keep
    # that absence explicit until scoring instead of claiming an observed zero.
    shared_prefix_degree: int | None = None
    dependent_count: int | None = None
    is_complete: bool | None = None
    position_known: bool = True


@dataclass(frozen=True)
class PACERanking:
    """One immutable scoring result used by selection and feedback commit."""

    pressure: float
    weights: Mapping[str, float]
    expert_evictability: Mapping[Any, Mapping[str, float]]
    combined_evictability: Mapping[Any, float]
    expert_blame: Mapping[Any, Mapping[str, float]]
    evictability_tier: Mapping[Any, int]


class PressureAdaptiveExpertWeights:
    """Two pressure banks with fast and slow multiplicative-weight memory."""

    def __init__(
        self,
        *,
        low_prior: Sequence[float] = (0.72, 0.16, 0.12),
        high_prior: Sequence[float] = (0.12, 0.24, 0.64),
        fast_eta: float = 0.45,
        slow_eta: float = 0.08,
        fast_share: float = 0.04,
        slow_share: float = 0.005,
        slow_mix: float = 0.35,
    ) -> None:
        for label, values in (("low_prior", low_prior), ("high_prior", high_prior)):
            if len(values) != len(PACE_EXPERTS):
                raise ValueError(f"{label} must match the PACE expert count")
            if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in values):
                raise ValueError(f"{label} values must be finite and positive")
        for label, value in (("fast_eta", fast_eta), ("slow_eta", slow_eta)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be finite and non-negative")
        for label, value in (
            ("fast_share", fast_share),
            ("slow_share", slow_share),
            ("slow_mix", slow_mix),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be finite and in [0, 1]")

        self.fast_eta = float(fast_eta)
        self.slow_eta = float(slow_eta)
        self.fast_share = float(fast_share)
        self.slow_share = float(slow_share)
        self.slow_mix = float(slow_mix)
        self._priors = {
            "low": _normalize_weights(low_prior),
            "high": _normalize_weights(high_prior),
        }
        self._fast = {bank: list(prior) for bank, prior in self._priors.items()}
        self._slow = {bank: list(prior) for bank, prior in self._priors.items()}
        self.update_count = 0
        self.fast_update_count = 0
        self.slow_update_count = 0
        self._compiled_weights: tuple[PACECompiledWeights, ...] = ()
        self._rebuild_compiled_weights()

    @staticmethod
    def _mixed_memory(fast: Sequence[float], slow: Sequence[float], slow_mix: float) -> list[float]:
        return _normalize_weights(
            [
                (1.0 - slow_mix) * fast_value + slow_mix * slow_value
                for fast_value, slow_value in zip(fast, slow, strict=True)
            ]
        )

    def weights(self, pressure: float) -> dict[str, float]:
        pressure = _finite_unit(pressure)
        low = self._mixed_memory(self._fast["low"], self._slow["low"], self.slow_mix)
        high = self._mixed_memory(self._fast["high"], self._slow["high"], self.slow_mix)
        interpolated = _normalize_weights(
            [
                (1.0 - pressure) * low_value + pressure * high_value
                for low_value, high_value in zip(low, high, strict=True)
            ]
        )
        return dict(zip(PACE_EXPERTS, interpolated, strict=True))

    def _rebuild_compiled_weights(self) -> None:
        compiled: list[PACECompiledWeights] = []
        for pressure_bin in range(PACE_PRESSURE_BINS + 1):
            values = self.weights(pressure_bin / PACE_PRESSURE_BINS)
            raw = [values[expert] * PACE_WEIGHT_SCALE for expert in PACE_EXPERTS]
            coefficients = [int(value) for value in raw]
            remainder = PACE_WEIGHT_SCALE - sum(coefficients)
            # Largest-remainder apportionment keeps the integer bank exactly
            # normalized and deterministic; this runs only after feedback.
            order = sorted(
                range(len(PACE_EXPERTS)),
                key=lambda index: (-(raw[index] - coefficients[index]), index),
            )
            for index in order[:remainder]:
                coefficients[index] += 1
            compiled.append(
                PACECompiledWeights(
                    self.update_count,
                    pressure_bin,
                    *coefficients,
                )
            )
        self._compiled_weights = tuple(compiled)

    @staticmethod
    def pressure_bin(pressure: float) -> int:
        return min(
            PACE_PRESSURE_BINS,
            max(0, int(_finite_unit(pressure) * PACE_PRESSURE_BINS + 0.5)),
        )

    def compiled_weights(self, pressure: float) -> PACECompiledWeights:
        """Return an allocation-free pressure-bin view of learned weights."""

        return self._compiled_weights[self.pressure_bin(pressure)]

    def validate_compiled_weights(
        self,
        compiled: PACECompiledWeights,
        *,
        pressure: float,
    ) -> None:
        if not isinstance(compiled, PACECompiledWeights):
            raise ValueError("PACE compiled weights have the wrong type")
        if (
            type(compiled.learner_update_count) is not int
            or compiled.learner_update_count < 0
            or type(compiled.pressure_bin) is not int
            or not 0 <= compiled.pressure_bin <= PACE_PRESSURE_BINS
            or any(type(value) is not int or value < 0 for value in compiled[2:])
            or sum(compiled[2:]) != PACE_WEIGHT_SCALE
        ):
            raise ValueError("PACE compiled weight coefficients are invalid")
        if compiled.learner_update_count != self.update_count:
            raise ValueError("PACE compiled weights are stale")
        if compiled.pressure_bin != self.pressure_bin(pressure):
            raise ValueError("PACE compiled weights do not match pressure")

    @staticmethod
    def _update_memory(
        values: list[float],
        prior: Sequence[float],
        losses: Sequence[float],
        *,
        eta: float,
        share: float,
        bank_strength: float,
    ) -> list[float]:
        updated = [
            max(
                1e-12,
                value * math.exp(max(-50.0, -eta * bank_strength * loss)),
            )
            for value, loss in zip(values, losses, strict=True)
        ]
        updated = _normalize_weights(updated)
        if share > 0.0:
            updated = _normalize_weights(
                [
                    (1.0 - share) * value + share * prior_value
                    for value, prior_value in zip(updated, prior, strict=True)
                ]
            )
        return updated

    def update(
        self,
        losses: Mapping[str, float],
        *,
        pressure: float,
        feedback_weight: float = 1.0,
        update_fast: bool = True,
        update_slow: bool = True,
    ) -> bool:
        if not isinstance(update_fast, bool) or not isinstance(update_slow, bool):
            raise ValueError("PACE learner routes must be boolean")
        if not update_fast and not update_slow:
            return False
        pressure = _finite_unit(pressure)
        feedback_weight = _finite_unit(feedback_weight)
        normalized_losses = [
            feedback_weight * _finite_unit(float(losses.get(expert, 0.0)))
            for expert in PACE_EXPERTS
        ]
        if not any(normalized_losses):
            return False
        for bank, strength in (("low", 1.0 - pressure), ("high", pressure)):
            if strength <= 0.0:
                continue
            prior = self._priors[bank]
            if update_fast:
                self._fast[bank] = self._update_memory(
                    self._fast[bank],
                    prior,
                    normalized_losses,
                    eta=self.fast_eta,
                    share=self.fast_share,
                    bank_strength=strength,
                )
            if update_slow:
                self._slow[bank] = self._update_memory(
                    self._slow[bank],
                    prior,
                    normalized_losses,
                    eta=self.slow_eta,
                    share=self.slow_share,
                    bank_strength=strength,
                )
        self.update_count += 1
        self.fast_update_count += int(update_fast)
        self.slow_update_count += int(update_slow)
        self._rebuild_compiled_weights()
        return True

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": 3,
            "algorithm": "pressure_conditioned_negative_entropy_multiplicative_weights",
            "scoring_contract": PACE_SCORING_CONTRACT,
            "compiled_state_contract": PACE_COMPILED_STATE_CONTRACT,
            "compiled_pressure_bins": PACE_PRESSURE_BINS,
            "compiled_tier_max": PACE_TIER_MAX,
            "compiled_weight_scale": PACE_WEIGHT_SCALE,
            "expert_order": list(PACE_EXPERTS),
            "fast_eta": self.fast_eta,
            "slow_eta": self.slow_eta,
            "fast_share": self.fast_share,
            "slow_share": self.slow_share,
            "slow_mix": self.slow_mix,
            "priors": {bank: list(values) for bank, values in self._priors.items()},
            "fast": {bank: list(values) for bank, values in self._fast.items()},
            "slow": {bank: list(values) for bank, values in self._slow.items()},
            "update_count": self.update_count,
            "fast_update_count": self.fast_update_count,
            "slow_update_count": self.slow_update_count,
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
    ) -> "PressureAdaptiveExpertWeights":
        """Restore an independently captured pre-decision learner state."""

        if (
            snapshot.get("snapshot_version") != 3
            or snapshot.get("algorithm")
            != "pressure_conditioned_negative_entropy_multiplicative_weights"
            or snapshot.get("scoring_contract") != PACE_SCORING_CONTRACT
            or snapshot.get("compiled_state_contract")
            != PACE_COMPILED_STATE_CONTRACT
            or snapshot.get("compiled_pressure_bins") != PACE_PRESSURE_BINS
            or snapshot.get("compiled_tier_max") != PACE_TIER_MAX
            or snapshot.get("compiled_weight_scale") != PACE_WEIGHT_SCALE
            or snapshot.get("expert_order") != list(PACE_EXPERTS)
        ):
            raise ValueError("PACE learner snapshot identity is invalid")
        priors = snapshot.get("priors")
        fast = snapshot.get("fast")
        slow = snapshot.get("slow")
        if not all(isinstance(value, Mapping) for value in (priors, fast, slow)):
            raise ValueError("PACE learner snapshot banks are invalid")

        def vector(bank: Mapping[str, Any], name: str) -> list[float]:
            raw = bank.get(name)
            if not isinstance(raw, list) or len(raw) != len(PACE_EXPERTS):
                raise ValueError("PACE learner snapshot vector is invalid")
            values = [float(value) for value in raw]
            if (
                any(not math.isfinite(value) or value <= 0.0 for value in values)
                or not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-12)
            ):
                raise ValueError("PACE learner snapshot weights are invalid")
            return values

        learner = cls(
            low_prior=vector(priors, "low"),
            high_prior=vector(priors, "high"),
            fast_eta=float(snapshot["fast_eta"]),
            slow_eta=float(snapshot["slow_eta"]),
            fast_share=float(snapshot["fast_share"]),
            slow_share=float(snapshot["slow_share"]),
            slow_mix=float(snapshot["slow_mix"]),
        )
        learner._fast = {
            "low": vector(fast, "low"),
            "high": vector(fast, "high"),
        }
        learner._slow = {
            "low": vector(slow, "low"),
            "high": vector(slow, "high"),
        }
        update_count = snapshot.get("update_count")
        if isinstance(update_count, bool) or not isinstance(update_count, int):
            raise ValueError("PACE learner snapshot update count is invalid")
        if update_count < 0:
            raise ValueError("PACE learner snapshot update count is negative")
        fast_update_count = snapshot.get("fast_update_count")
        slow_update_count = snapshot.get("slow_update_count")
        if (
            type(fast_update_count) is not int
            or type(slow_update_count) is not int
            or fast_update_count < 0
            or slow_update_count < 0
            or fast_update_count > update_count
            or slow_update_count > update_count
        ):
            raise ValueError("PACE learner route counters are invalid")
        learner.update_count = update_count
        learner.fast_update_count = fast_update_count
        learner.slow_update_count = slow_update_count
        learner._rebuild_compiled_weights()
        return learner


class PACEGhostTracker:
    """Bounded delayed partial-feedback ledger with censored expiry."""

    def __init__(
        self,
        *,
        max_registry: int = 512,
        feedback_half_life_steps: float = 64.0,
        min_feedback_weight: float = 0.01,
    ) -> None:
        if max_registry <= 0:
            raise ValueError("max_registry must be positive")
        if not math.isfinite(feedback_half_life_steps) or feedback_half_life_steps <= 0.0:
            raise ValueError("feedback_half_life_steps must be finite and positive")
        if not math.isfinite(min_feedback_weight) or not 0.0 <= min_feedback_weight <= 1.0:
            raise ValueError("min_feedback_weight must be finite and in [0, 1]")
        self.max_registry = int(max_registry)
        self.feedback_half_life_steps = float(feedback_half_life_steps)
        self.min_feedback_weight = float(min_feedback_weight)
        self.evicted_registry: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self.total_evictions = 0
        self.total_recalls = 0
        self.censored_recalls = 0
        self.registry_overflow_evictions = 0
        self.overwritten_evictions = 0
        self.last_feedback_weight = 0.0
        self.last_feedback_class = PACE_PREFIX_BREAK_UNKNOWN
        self.last_feedback_scale: float | None = None
        self.prefix_break_recalls = 0
        self.post_break_recalls = 0
        self.unknown_recalls = 0

    def record_eviction(
        self,
        key: Any,
        *,
        pressure: float,
        expert_blame: Mapping[str, float],
        observation_step: int,
        episode_generation: int = 1,
    ) -> None:
        if type(episode_generation) is not int or episode_generation <= 0:
            raise ValueError("PACE Ghost episode generation must be positive")
        blame = _normalize_blame(
            [max(0.0, float(expert_blame.get(expert, 0.0))) for expert in PACE_EXPERTS]
        )
        if self.evicted_registry.pop(key, None) is not None:
            self.overwritten_evictions += 1
        self.evicted_registry[key] = {
            "step": max(0, int(observation_step)),
            "pressure": _finite_unit(pressure),
            "expert_blame": dict(zip(PACE_EXPERTS, blame, strict=True)),
            "episode_generation": episode_generation,
        }
        while len(self.evicted_registry) > self.max_registry:
            self.evicted_registry.popitem(last=False)
            self.registry_overflow_evictions += 1
        self.total_evictions += 1

    def recall(
        self,
        key: Any,
        *,
        current_step: int,
        prefix_break_recall: str = PACE_PREFIX_BREAK_UNKNOWN,
    ) -> dict[str, Any] | None:
        class_scale = pace_prefix_break_feedback_scale(prefix_break_recall)
        record = self.evicted_registry.pop(key, None)
        if record is None:
            self.last_feedback_weight = 0.0
            self.last_feedback_class = PACE_PREFIX_BREAK_UNKNOWN
            self.last_feedback_scale = None
            return None
        event_step = max(0, int(record["step"]))
        age_steps = max(0, int(current_step) - event_step)
        feedback_weight = math.exp2(-age_steps / self.feedback_half_life_steps)
        if feedback_weight < self.min_feedback_weight:
            feedback_weight = 0.0
            self.censored_recalls += 1
        self.last_feedback_weight = feedback_weight
        self.last_feedback_class = prefix_break_recall
        self.last_feedback_scale = (
            None if class_scale is None else class_scale * feedback_weight
        )
        if prefix_break_recall == PACE_PREFIX_BREAK_TRUE:
            self.prefix_break_recalls += 1
        elif prefix_break_recall == PACE_PREFIX_BREAK_FALSE:
            self.post_break_recalls += 1
        else:
            self.unknown_recalls += 1
        self.total_recalls += 1
        return {
            "pressure": float(record["pressure"]),
            "expert_blame": dict(record["expert_blame"]),
            "feedback_weight": feedback_weight,
            "prefix_break_recall": prefix_break_recall,
            "feedback_class_scale": class_scale,
            "feedback_scale": self.last_feedback_scale,
            "age_steps": age_steps,
            "censored": feedback_weight == 0.0,
            "eviction_episode_generation": int(
                record["episode_generation"]
            ),
        }

    def clear(self) -> None:
        self.evicted_registry.clear()
        self.total_evictions = 0
        self.total_recalls = 0
        self.censored_recalls = 0
        self.registry_overflow_evictions = 0
        self.overwritten_evictions = 0
        self.last_feedback_weight = 0.0
        self.last_feedback_class = PACE_PREFIX_BREAK_UNKNOWN
        self.last_feedback_scale = None
        self.prefix_break_recalls = 0
        self.post_break_recalls = 0
        self.unknown_recalls = 0


def rank_candidates(
    candidates: Sequence[PACECandidate],
    *,
    pressure: float,
    learner: PressureAdaptiveExpertWeights,
) -> PACERanking:
    """Diagnostic compatibility wrapper over the compiled tier scorer."""

    if not candidates:
        return PACERanking(
            _finite_unit(pressure), learner.weights(pressure), {}, {}, {}, {}
        )

    compiled = learner.compiled_weights(pressure)
    weights = learner.weights(pressure)
    expert_rows: dict[Any, dict[str, float]] = {}
    combined: dict[Any, float] = {}
    blame: dict[Any, dict[str, float]] = {}
    tiers: dict[Any, int] = {}
    for candidate in candidates:
        protection = compile_candidate_protection(
            access_count=candidate.access_count,
            reuse_count=candidate.reuse_count,
            token_start=candidate.token_start,
            token_count=candidate.token_count,
            shared_prefix_degree=candidate.shared_prefix_degree,
            dependent_count=candidate.dependent_count,
            is_complete=candidate.is_complete,
            position_known=candidate.position_known,
        )
        expert_tiers = (
            min(PACE_TIER_MAX, max(0, candidate.age_steps).bit_length()),
            PACE_TIER_MAX - protection.reuse_tier,
            PACE_TIER_MAX - protection.frontier_tier,
        )
        scores = {
            expert: expert_tiers[index] / PACE_TIER_MAX
            for index, expert in enumerate(PACE_EXPERTS)
        }
        expert_rows[candidate.key] = scores
        tier = pace_evictability_tier(
            expert_tiers[0],
            protection.reuse_tier,
            protection.frontier_tier,
            compiled,
        )
        tiers[candidate.key] = tier
        combined[candidate.key] = tier / PACE_TIER_MAX
        blame_values = pace_expert_blame(
            expert_tiers[0],
            protection.reuse_tier,
            protection.frontier_tier,
            compiled,
        )
        blame[candidate.key] = dict(zip(PACE_EXPERTS, blame_values, strict=True))
    return PACERanking(
        _finite_unit(pressure),
        weights,
        expert_rows,
        combined,
        blame,
        tiers,
    )


def select_required(
    candidates: Sequence[PACECandidate],
    ranking: PACERanking,
    *,
    required_free_bytes: int,
) -> list[Any]:
    """Diagnostic exact-byte wrapper using constant-count integer buckets."""

    if required_free_bytes <= 0:
        return []
    buckets: list[list[PACECandidate]] = [
        [] for _tier in range(PACE_TIER_MAX + 1)
    ]
    available = 0
    for candidate in candidates:
        if candidate.logical_bytes <= 0:
            raise ValueError("PACE candidate bytes must be positive")
        try:
            tier = ranking.evictability_tier[candidate.key]
        except KeyError as exc:
            raise ValueError("PACE ranking is incomplete") from exc
        buckets[_strict_tier(tier, "evictability_tier")].append(candidate)
        available += candidate.logical_bytes
    if available < required_free_bytes:
        raise ValueError("PACE candidates cannot free the required bytes")
    selected: list[Any] = []
    released = 0
    for tier in range(PACE_TIER_MAX, -1, -1):
        for candidate in buckets[tier]:
            selected.append(candidate.key)
            released += candidate.logical_bytes
            if released >= required_free_bytes:
                return selected
    return selected


__all__ = [
    "PACE_EXPERTS",
    "PACE_LEGACY_POLICY_ID",
    "PACE_LEGACY_SCORING_CONTRACT",
    "PACE_POLICY_ID",
    "PACE_COMPILED_STATE_CONTRACT",
    "PACE_PRESSURE_BINS",
    "PACE_LRU_BYPASS_PRESSURE",
    "PACE_TIER_MAX",
    "PACE_WEIGHT_SCALE",
    "PACECandidate",
    "PACEChainCommit",
    "PACEChainCreditLedger",
    "PACECompiledWeights",
    "PACEGhostTracker",
    "PACEProtection",
    "PACEPressureEpisodeTracker",
    "PACERanking",
    "PressureAdaptiveExpertWeights",
    "PACE_MISS_EWMA_ALPHA",
    "PACE_SCORING_CONTRACT",
    "PACE_PREFIX_BREAK_CLASSES",
    "PACE_PREFIX_BREAK_FALSE",
    "PACE_PREFIX_BREAK_TRUE",
    "PACE_PREFIX_BREAK_UNKNOWN",
    "PACE_PREFIX_BREAK_TRACKER_CAP",
    "PrefixBreakOutcomeTracker",
    "PrefixBreakFinishResult",
    "compile_candidate_protection",
    "compile_recency_tier",
    "pace_effective_pressure",
    "pace_evictability_tier",
    "pace_expert_blame",
    "pace_prefix_break_feedback_scale",
    "rank_candidates",
    "select_required",
]
