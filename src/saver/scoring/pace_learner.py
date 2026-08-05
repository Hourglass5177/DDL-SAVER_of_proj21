"""Pressure-adaptive prefix expert learning primitives.

The implementation deliberately stays independent of vLLM and the replay
runner.  Both adapters share the same bounded chain-anchor-recency clocks, expert
weighting, Ghost feedback, and deterministic linear-time selection code.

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
from typing import Any, Iterable, Mapping, NamedTuple, Sequence


PACE_EXPERTS = ("recency", "chain_anchor_recency")
PACE_POLICY_ID = "ghost-pace.v12"
PACE_LEGACY_POLICY_ID = "ghost-pace.v11"
PACE_MISS_EWMA_ALPHA = 0.05
PACE_SCORING_CONTRACT = (
    "pace.causal-chain-anchor-recency-bilateral-loss-two-proposal.v12"
)
PACE_LEGACY_SCORING_CONTRACT = (
    "pace.causal-marginal-prefix-coverage-bilateral-loss-two-proposal.v11"
)
PACE_COMPILED_STATE_CONTRACT = (
    "pace.compiled-chain-anchor-recency-clock.v8"
)
PACE_LEGACY_COMPILED_STATE_CONTRACT = (
    "pace.compiled-marginal-prefix-coverage-chain-clock-tier.v7"
)
_PACE_HISTORICAL_PROTECTION_CONTRACT = (
    "pace.compiled-two-expert-pressure-bank-candidate-tier.v3"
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
PACE_ACCESS_PREFIX_HIT = "prefix_hit"
PACE_ACCESS_SCATTER_HIT = "scatter_hit"
PACE_ACCESS_UNKNOWN = "unknown"
PACE_ACCESS_ROLES = frozenset(
    {PACE_ACCESS_PREFIX_HIT, PACE_ACCESS_SCATTER_HIT, PACE_ACCESS_UNKNOWN}
)
PACE_CHAIN_ANCHOR_RECENCY_CAP = 65_536
PACE_CHAIN_ANCHOR_RECENCY_HORIZON = 4
PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX = (1 << 63) - 1
PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MODE = (
    "finish_observed_request_chain_generation"
)
PACE_CHAIN_ANCHOR_RECENCY_VALUE_MODE = (
    "max_completed_self_or_upstream_finish_generation"
)

# Frozen v10 tracker constants remain importable for historical artifact
# validation.  The current v12 engine does not construct either legacy tracker.
PACE_PREFIX_FREQUENCY_CAP = 65_536
PACE_PREFIX_FREQUENCY_CLOCK_MODE = "finish_observed_request_chain_generation"
PACE_PREFIX_FREQUENCY_HALF_LIFE_GENERATIONS = 64
PACE_PREFIX_FREQUENCY_HALF_LIFE_UNIT = "request_chain_generations"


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


class PrefixBreakCompletedResult(NamedTuple):
    """Identifier-free role and Ghost class consumed at the ready boundary."""

    prefix_break_recall: str
    access_role: str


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
            tuple[Any, int, Any], tuple[int, str, str, int]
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
        access_role: str,
    ) -> None:
        key = (descriptor_id, generation, outcome_key)
        previous = self._outcomes.pop(key, None)
        if previous is not None:
            self._outcome_fingerprint ^= previous[3]
        else:
            descriptor = self._descriptors.get(descriptor_id)
            if descriptor is not None and descriptor.generation == generation:
                descriptor.pending_outcomes += 1
        outcome_sequence = self._next_outcome_sequence
        self._next_outcome_sequence += 1
        fingerprint = self._fingerprint(
            (
                "pace-prefix-break-outcome-v3",
                outcome_sequence,
                generation,
                outcome_key,
                outcome,
                access_role,
            )
        )
        self._outcomes[key] = (
            generation,
            outcome,
            access_role,
            fingerprint,
        )
        self._outcome_fingerprint ^= fingerprint
        while len(self._outcomes) > self.max_outcomes:
            old_key, old = self._outcomes.popitem(last=False)
            self._outcome_fingerprint ^= old[3]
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
            access_role = PACE_ACCESS_UNKNOWN
            if not descriptor.invalid and closed_missed:
                outcome = (
                    PACE_PREFIX_BREAK_TRUE
                    if descriptor.chain_intact
                    else PACE_PREFIX_BREAK_FALSE
                )
            elif not descriptor.invalid:
                access_role = (
                    PACE_ACCESS_PREFIX_HIT
                    if descriptor.chain_intact
                    else PACE_ACCESS_SCATTER_HIT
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
            self._record_outcome(
                descriptor_id,
                outcome_key,
                generation=descriptor.generation,
                outcome=outcome,
                access_role=access_role,
            )
        self._add_descriptor_fingerprint(descriptor)
        return closed, outcome

    def consume_result(
        self,
        descriptor_id: Any,
        outcome_key: Any,
        *,
        generation: int,
    ) -> PrefixBreakCompletedResult:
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
            return PrefixBreakCompletedResult(
                PACE_PREFIX_BREAK_UNKNOWN, PACE_ACCESS_UNKNOWN
            )
        generation, outcome, access_role, fingerprint = record
        self._outcome_fingerprint ^= fingerprint
        descriptor = self._descriptors.get(descriptor_id)
        if descriptor is None or descriptor.generation != generation:
            self.unknown_results += 1
            return PrefixBreakCompletedResult(
                PACE_PREFIX_BREAK_UNKNOWN, PACE_ACCESS_UNKNOWN
            )
        self._remove_descriptor_fingerprint(descriptor)
        descriptor.pending_outcomes = max(0, descriptor.pending_outcomes - 1)
        self._add_descriptor_fingerprint(descriptor)
        if descriptor.invalid:
            self.unknown_results += 1
            return PrefixBreakCompletedResult(
                PACE_PREFIX_BREAK_UNKNOWN, PACE_ACCESS_UNKNOWN
            )
        return PrefixBreakCompletedResult(outcome, access_role)

    def consume_outcome(
        self,
        descriptor_id: Any,
        outcome_key: Any,
        *,
        generation: int,
    ) -> str:
        """Compatibility projection for callers that need only Ghost class."""

        return self.consume_result(
            descriptor_id,
            outcome_key,
            generation=generation,
        ).prefix_break_recall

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
            "contract": "pace.prefix-break-outcome-tracker.v3",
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


class _PACEPrefixFrequencyEntry(NamedTuple):
    prefix_hits: int
    scatter_hits: int
    epoch: int
    fingerprint: int


class _PACEPrefixFrequencyTransaction:
    __slots__ = ("observations", "fingerprint")

    def __init__(self) -> None:
        self.observations: list[tuple[Any, str]] = []
        self.fingerprint = 0


class PACEPrefixFrequencyTracker:
    """Bounded decayed prefix-hit frequency with transactional observations."""

    snapshot_version = 4
    snapshot_contract = "pace.transactional-prefix-frequency.v4"
    clock_mode = PACE_PREFIX_FREQUENCY_CLOCK_MODE
    half_life_unit = PACE_PREFIX_FREQUENCY_HALF_LIFE_UNIT

    def __init__(
        self,
        *,
        max_entries: int = PACE_PREFIX_FREQUENCY_CAP,
        half_life_generations: int = (
            PACE_PREFIX_FREQUENCY_HALF_LIFE_GENERATIONS
        ),
        max_pending_chains: int = PACE_PREFIX_BREAK_TRACKER_CAP,
        max_pending_observations: int = PACE_PREFIX_BREAK_TRACKER_CAP,
    ) -> None:
        if (
            type(max_entries) is not int
            or not 1 <= max_entries <= PACE_PREFIX_FREQUENCY_CAP
            or type(half_life_generations) is not int
            or half_life_generations <= 0
            or type(max_pending_chains) is not int
            or not 0 < max_pending_chains <= PACE_PREFIX_BREAK_TRACKER_CAP
            or type(max_pending_observations) is not int
            or not 0 < max_pending_observations <= PACE_PREFIX_BREAK_TRACKER_CAP
        ):
            raise ValueError("PACE prefix frequency bounds are invalid")
        self.max_entries = max_entries
        self.half_life_generations = half_life_generations
        self.max_pending_chains = max_pending_chains
        self.max_pending_observations = max_pending_observations
        self._entries: OrderedDict[Any, _PACEPrefixFrequencyEntry] = OrderedDict()
        self._fingerprint = 0
        self._transactions: OrderedDict[
            int, _PACEPrefixFrequencyTransaction
        ] = OrderedDict()
        self._transaction_fingerprint = 0
        self._pending_observation_count = 0
        self._reject_through_generation = 0
        self._generation_clock = 0
        self._last_scheduler_step = 0
        self.prefix_hit_observations = 0
        self.scatter_hit_observations = 0
        self.unknown_observations = 0
        self.capacity_evictions = 0
        self.staged_observations = 0
        self.committed_observations = 0
        self.rejected_observations = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0

    @staticmethod
    def _entry_fingerprint(
        key: Any,
        prefix_hits: int,
        scatter_hits: int,
        epoch: int,
    ) -> int:
        payload = repr(
            (
                "pace-prefix-frequency-entry-v1",
                key,
                prefix_hits,
                scatter_hits,
                epoch,
            )
        ).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def _epoch(self, step: int) -> int:
        if type(step) is not int or step < 0:
            raise ValueError("PACE prefix frequency step must be non-negative")
        if step < self._last_scheduler_step:
            raise ValueError("PACE prefix frequency scheduler step moved backwards")
        return self._generation_clock // self.half_life_generations

    @staticmethod
    def _decayed_counts(
        entry: _PACEPrefixFrequencyEntry,
        epoch: int,
    ) -> tuple[int, int]:
        if epoch < entry.epoch:
            raise ValueError("PACE prefix frequency generation clock moved backwards")
        shift = min(4, epoch - entry.epoch)
        return entry.prefix_hits >> shift, entry.scatter_hits >> shift

    @staticmethod
    def _strict_generation(value: Any) -> int:
        if type(value) is not int or value <= 0:
            raise ValueError(
                "PACE prefix frequency chain generation must be positive"
            )
        return value

    @staticmethod
    def _transaction_entry_fingerprint(
        generation: int,
        transaction: _PACEPrefixFrequencyTransaction,
    ) -> int:
        payload = repr(
            (
                "pace-prefix-frequency-transaction-v1",
                generation,
                len(transaction.observations),
                transaction.fingerprint,
            )
        ).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def _remove_transaction_fingerprint(
        self,
        generation: int,
        transaction: _PACEPrefixFrequencyTransaction,
    ) -> None:
        self._transaction_fingerprint ^= self._transaction_entry_fingerprint(
            generation, transaction
        )

    def _add_transaction_fingerprint(
        self,
        generation: int,
        transaction: _PACEPrefixFrequencyTransaction,
    ) -> None:
        self._transaction_fingerprint ^= self._transaction_entry_fingerprint(
            generation, transaction
        )

    def stage(
        self,
        generation: int,
        key: Any,
        *,
        access_role: str,
    ) -> bool:
        """Stage one completed logical result without changing learned state."""

        generation = self._strict_generation(generation)
        if access_role not in PACE_ACCESS_ROLES:
            raise ValueError("PACE access role is invalid")
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("PACE prefix frequency key must be hashable") from exc

        transaction = self._transactions.get(generation)
        if transaction is None:
            if generation <= self._reject_through_generation:
                self.rejected_observations += 1
                return False
            if len(self._transactions) >= self.max_pending_chains:
                self._reject_through_generation = max(
                    self._reject_through_generation, generation
                )
                self.rejected_observations += 1
                self.aborted_chains += 1
                self.capacity_aborts += 1
                return False
            transaction = _PACEPrefixFrequencyTransaction()
            self._transactions[generation] = transaction
            self._add_transaction_fingerprint(generation, transaction)
        else:
            self._transactions.move_to_end(generation)

        if self._pending_observation_count >= self.max_pending_observations:
            self._remove_transaction_fingerprint(generation, transaction)
            self._transactions.pop(generation)
            self._pending_observation_count -= len(transaction.observations)
            self._reject_through_generation = max(
                self._reject_through_generation, generation
            )
            self.rejected_observations += 1
            self.aborted_chains += 1
            self.capacity_aborts += 1
            return False

        self._remove_transaction_fingerprint(generation, transaction)
        payload = repr(
            (
                "pace-prefix-frequency-observation-v1",
                transaction.fingerprint,
                key,
                access_role,
            )
        ).encode("utf-8", "backslashreplace")
        transaction.fingerprint = int.from_bytes(
            hashlib.sha256(payload).digest(), "big"
        )
        transaction.observations.append((key, access_role))
        self._pending_observation_count += 1
        self.staged_observations += 1
        self._add_transaction_fingerprint(generation, transaction)
        return True

    def finish(
        self,
        generation: int,
        *,
        commit_allowed: bool,
        step: int,
    ) -> int:
        """Observe a finished generation, then commit or discard its roles."""

        generation = self._strict_generation(generation)
        if not isinstance(commit_allowed, bool):
            raise ValueError("PACE prefix frequency commit flag must be boolean")
        if type(step) is not int or step < 0:
            raise ValueError("PACE prefix frequency step must be non-negative")
        if step < self._last_scheduler_step:
            raise ValueError("PACE prefix frequency scheduler step moved backwards")
        self._generation_clock = max(self._generation_clock, generation)
        self._last_scheduler_step = step
        transaction = self._transactions.pop(generation, None)
        if transaction is None:
            return 0
        self._remove_transaction_fingerprint(generation, transaction)
        self._pending_observation_count -= len(transaction.observations)
        if not commit_allowed:
            self.aborted_chains += 1
            return 0
        committed = 0
        for key, access_role in transaction.observations:
            committed += int(
                self.record(key, access_role=access_role, step=step)
            )
        self.committed_chains += 1
        self.committed_observations += len(transaction.observations)
        return committed

    def abort(self, generation: int) -> bool:
        """Discard an early descriptor abort without advancing the clock."""

        generation = self._strict_generation(generation)
        transaction = self._transactions.pop(generation, None)
        if transaction is None:
            return False
        self._remove_transaction_fingerprint(generation, transaction)
        self._pending_observation_count -= len(transaction.observations)
        self.aborted_chains += 1
        return True

    def contains(self, generation: int) -> bool:
        generation = self._strict_generation(generation)
        return generation in self._transactions

    def record(self, key: Any, *, access_role: str, step: int) -> bool:
        if access_role not in PACE_ACCESS_ROLES:
            raise ValueError("PACE access role is invalid")
        epoch = self._epoch(step)
        self._last_scheduler_step = step
        if access_role == PACE_ACCESS_UNKNOWN:
            self.unknown_observations += 1
            return False
        if access_role == PACE_ACCESS_SCATTER_HIT:
            # Scatter reuse is intentionally censored: it must not make an
            # object look likely to extend a future contiguous prefix.
            self.scatter_hit_observations += 1
            return False
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("PACE prefix frequency key must be hashable") from exc
        prior = self._entries.pop(key, None)
        if prior is None:
            prefix_hits = 0
            scatter_hits = 0
        else:
            self._fingerprint ^= prior.fingerprint
            prefix_hits, scatter_hits = self._decayed_counts(prior, epoch)
        prefix_hits = min(PACE_TIER_MAX, prefix_hits + 1)
        self.prefix_hit_observations += 1
        fingerprint = self._entry_fingerprint(
            key, prefix_hits, scatter_hits, epoch
        )
        self._entries[key] = _PACEPrefixFrequencyEntry(
            prefix_hits, scatter_hits, epoch, fingerprint
        )
        self._fingerprint ^= fingerprint
        while len(self._entries) > self.max_entries:
            _old_key, old = self._entries.popitem(last=False)
            self._fingerprint ^= old.fingerprint
            self.capacity_evictions += 1
        return True

    def frequency_tier(self, key: Any, *, step: int) -> int:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("PACE prefix frequency key must be hashable") from exc
        epoch = self._epoch(step)
        return self._frequency_tier_at_epoch(key, epoch)

    def _frequency_tier_at_epoch(self, key: Any, epoch: int) -> int:
        """Trusted allocation-light lookup after adapter boundary checks."""

        entry = self._entries.get(key)
        if entry is None:
            return 0
        prefix_hits, _scatter_hits = self._decayed_counts(entry, epoch)
        return prefix_hits

    def compact_digest(self) -> tuple[Any, ...]:
        """Return identifier-free state without allocating a snapshot mapping."""

        return (
            self.snapshot_version,
            self.snapshot_contract,
            self.clock_mode,
            self._generation_clock,
            self.half_life_unit,
            self.max_entries,
            self.half_life_generations,
            self.max_pending_chains,
            self.max_pending_observations,
            len(self._entries),
            len(self._transactions),
            self._pending_observation_count,
            self.prefix_hit_observations,
            self.scatter_hit_observations,
            self.unknown_observations,
            self.capacity_evictions,
            self.staged_observations,
            self.committed_observations,
            self.rejected_observations,
            self.committed_chains,
            self.aborted_chains,
            self.capacity_aborts,
            self._reject_through_generation,
            self._last_scheduler_step,
            self._fingerprint,
            self._transaction_fingerprint,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": self.snapshot_contract,
            "clock_mode": self.clock_mode,
            "generation_clock": self._generation_clock,
            "half_life_unit": self.half_life_unit,
            "max_entries": self.max_entries,
            "half_life_generations": self.half_life_generations,
            "max_pending_chains": self.max_pending_chains,
            "max_pending_observations": self.max_pending_observations,
            "entry_count": len(self._entries),
            "pending_chain_count": len(self._transactions),
            "pending_observation_count": self._pending_observation_count,
            "prefix_hit_observations": self.prefix_hit_observations,
            "scatter_hit_observations": self.scatter_hit_observations,
            "unknown_observations": self.unknown_observations,
            "capacity_evictions": self.capacity_evictions,
            "staged_observations": self.staged_observations,
            "committed_observations": self.committed_observations,
            "rejected_observations": self.rejected_observations,
            "committed_chains": self.committed_chains,
            "aborted_chains": self.aborted_chains,
            "capacity_aborts": self.capacity_aborts,
            "reject_through_generation": self._reject_through_generation,
            "last_scheduler_step": self._last_scheduler_step,
            "entry_fingerprint": f"{self._fingerprint:064x}",
            "pending_fingerprint": (
                f"{self._transaction_fingerprint:064x}"
            ),
        }

    def clear(self) -> None:
        self._entries.clear()
        self._fingerprint = 0
        self._transactions.clear()
        self._transaction_fingerprint = 0
        self._pending_observation_count = 0
        self._reject_through_generation = 0
        self._generation_clock = 0
        self._last_scheduler_step = 0
        self.prefix_hit_observations = 0
        self.scatter_hit_observations = 0
        self.unknown_observations = 0
        self.capacity_evictions = 0
        self.staged_observations = 0
        self.committed_observations = 0
        self.rejected_observations = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0


class _PACEChainAnchorRecencyEntry(NamedTuple):
    finish_generation: int
    anchors: tuple[Any, ...]
    fingerprint: int


class _PACEChainAnchorRecencyTransaction:
    __slots__ = ("observations", "fingerprint", "last_token_start")

    def __init__(self) -> None:
        self.observations: list[tuple[Any, int, str]] = []
        self.fingerprint = 0
        self.last_token_start = -1


class PACEChainAnchorRecencyTracker:
    """Bounded causal recency over previously completed request chains.

    A clean finish records each content's own finish generation and at most
    four immediately upstream content anchors.  A later lookup protects a
    content when either it or one of those already-observed anchors finished
    recently.  Pending chains, static positions, and future outcomes are never
    visible to selection.
    """

    snapshot_version = 6
    snapshot_contract = "pace.transactional-chain-anchor-recency.v6"
    clock_mode = PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MODE
    value_mode = PACE_CHAIN_ANCHOR_RECENCY_VALUE_MODE
    anchor_horizon = PACE_CHAIN_ANCHOR_RECENCY_HORIZON

    def __init__(
        self,
        *,
        max_entries: int = PACE_CHAIN_ANCHOR_RECENCY_CAP,
        max_pending_chains: int = PACE_PREFIX_BREAK_TRACKER_CAP,
        max_pending_observations: int = PACE_PREFIX_BREAK_TRACKER_CAP,
    ) -> None:
        if (
            type(max_entries) is not int
            or not 1 <= max_entries <= PACE_CHAIN_ANCHOR_RECENCY_CAP
            or type(max_pending_chains) is not int
            or not 0 < max_pending_chains <= PACE_PREFIX_BREAK_TRACKER_CAP
            or type(max_pending_observations) is not int
            or not 0 < max_pending_observations <= PACE_PREFIX_BREAK_TRACKER_CAP
        ):
            raise ValueError("PACE chain anchor recency bounds are invalid")
        self.max_entries = max_entries
        self.max_pending_chains = max_pending_chains
        self.max_pending_observations = max_pending_observations
        self._entries: OrderedDict[
            Any, _PACEChainAnchorRecencyEntry
        ] = OrderedDict()
        self._fingerprint = 0
        self._transactions: OrderedDict[
            int, _PACEChainAnchorRecencyTransaction
        ] = OrderedDict()
        self._transaction_fingerprint = 0
        self._pending_observation_count = 0
        self._reject_through_generation = 0
        self._generation_clock = 0
        self._last_scheduler_step = 0
        self.prefix_hit_observations = 0
        self.scatter_hit_observations = 0
        self.unknown_observations = 0
        self.committed_anchor_links = 0
        self.capacity_evictions = 0
        self.staged_observations = 0
        self.committed_observations = 0
        self.rejected_observations = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0
        self.order_aborts = 0

    @staticmethod
    def _strict_generation(value: Any) -> int:
        if (
            type(value) is not int
            or not 0 < value <= PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX
        ):
            raise ValueError(
                "PACE chain anchor recency chain generation must be positive"
            )
        return value

    @staticmethod
    def _strict_token_start(value: Any) -> int:
        if type(value) is not int or value < 0:
            raise ValueError(
                "PACE chain anchor recency token_start must be non-negative"
            )
        return value

    @staticmethod
    def _entry_fingerprint(
        key: Any,
        finish_generation: int,
        anchors: tuple[Any, ...],
    ) -> int:
        payload = repr(
            (
                "pace-chain-anchor-recency-entry-v1",
                key,
                finish_generation,
                anchors,
            )
        ).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    @staticmethod
    def _transaction_entry_fingerprint(
        generation: int,
        transaction: _PACEChainAnchorRecencyTransaction,
    ) -> int:
        payload = repr(
            (
                "pace-chain-anchor-recency-transaction-v1",
                generation,
                len(transaction.observations),
                transaction.fingerprint,
                transaction.last_token_start,
            )
        ).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def _remove_transaction_fingerprint(
        self,
        generation: int,
        transaction: _PACEChainAnchorRecencyTransaction,
    ) -> None:
        self._transaction_fingerprint ^= self._transaction_entry_fingerprint(
            generation, transaction
        )

    def _add_transaction_fingerprint(
        self,
        generation: int,
        transaction: _PACEChainAnchorRecencyTransaction,
    ) -> None:
        self._transaction_fingerprint ^= self._transaction_entry_fingerprint(
            generation, transaction
        )

    def _current_generation(self, step: int) -> int:
        if type(step) is not int or step < 0:
            raise ValueError(
                "PACE chain anchor recency step must be non-negative"
            )
        if step < self._last_scheduler_step:
            raise ValueError(
                "PACE chain anchor recency scheduler step moved backwards"
            )
        return self._generation_clock

    def stage(
        self,
        generation: int,
        key: Any,
        *,
        token_start: int,
        access_role: str,
    ) -> bool:
        """Stage one complete logical result without exposing current-chain value."""

        generation = self._strict_generation(generation)
        token_start = self._strict_token_start(token_start)
        if access_role not in PACE_ACCESS_ROLES:
            raise ValueError("PACE access role is invalid")
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(
                "PACE chain anchor recency key must be hashable"
            ) from exc

        transaction = self._transactions.get(generation)
        if transaction is None:
            if generation <= self._reject_through_generation:
                self.rejected_observations += 1
                return False
            if len(self._transactions) >= self.max_pending_chains:
                self._reject_through_generation = max(
                    self._reject_through_generation, generation
                )
                self.rejected_observations += 1
                self.aborted_chains += 1
                self.capacity_aborts += 1
                return False
            transaction = _PACEChainAnchorRecencyTransaction()
            self._transactions[generation] = transaction
            self._add_transaction_fingerprint(generation, transaction)
        else:
            self._transactions.move_to_end(generation)

        if token_start <= transaction.last_token_start:
            self._remove_transaction_fingerprint(generation, transaction)
            self._transactions.pop(generation)
            self._pending_observation_count -= len(transaction.observations)
            self._reject_through_generation = max(
                self._reject_through_generation, generation
            )
            self.rejected_observations += 1
            self.aborted_chains += 1
            self.order_aborts += 1
            return False
        if self._pending_observation_count >= self.max_pending_observations:
            self._remove_transaction_fingerprint(generation, transaction)
            self._transactions.pop(generation)
            self._pending_observation_count -= len(transaction.observations)
            self._reject_through_generation = max(
                self._reject_through_generation, generation
            )
            self.rejected_observations += 1
            self.aborted_chains += 1
            self.capacity_aborts += 1
            return False

        self._remove_transaction_fingerprint(generation, transaction)
        payload = repr(
            (
                "pace-chain-anchor-recency-observation-v1",
                transaction.fingerprint,
                key,
                token_start,
                access_role,
            )
        ).encode("utf-8", "backslashreplace")
        transaction.fingerprint = int.from_bytes(
            hashlib.sha256(payload).digest(), "big"
        )
        transaction.observations.append((key, token_start, access_role))
        transaction.last_token_start = token_start
        self._pending_observation_count += 1
        self.staged_observations += 1
        self._add_transaction_fingerprint(generation, transaction)
        return True

    def _record_finish(
        self,
        key: Any,
        *,
        finish_generation: int,
        anchors: tuple[Any, ...],
    ) -> bool:
        if (
            type(finish_generation) is not int
            or finish_generation <= 0
            or len(anchors) > self.anchor_horizon
            or key in anchors
            or len(set(anchors)) != len(anchors)
        ):
            raise ValueError("PACE chain anchor recency entry is invalid")
        prior = self._entries.pop(key, None)
        if prior is not None:
            self._fingerprint ^= prior.fingerprint
        fingerprint = self._entry_fingerprint(
            key, finish_generation, anchors
        )
        self._entries[key] = _PACEChainAnchorRecencyEntry(
            finish_generation, anchors, fingerprint
        )
        self._fingerprint ^= fingerprint
        while len(self._entries) > self.max_entries:
            _old_key, old = self._entries.popitem(last=False)
            self._fingerprint ^= old.fingerprint
            self.capacity_evictions += 1
        self.committed_anchor_links += len(anchors)
        return True

    def finish(
        self,
        generation: int,
        *,
        commit_allowed: bool,
        step: int,
    ) -> int:
        """Commit observed adjacency and finish clocks at a clean boundary."""

        generation = self._strict_generation(generation)
        if not isinstance(commit_allowed, bool):
            raise ValueError(
                "PACE chain anchor recency commit flag must be boolean"
            )
        if type(step) is not int or step < 0:
            raise ValueError(
                "PACE chain anchor recency step must be non-negative"
            )
        if step < self._last_scheduler_step:
            raise ValueError(
                "PACE chain anchor recency scheduler step moved backwards"
            )
        self._generation_clock = max(self._generation_clock, generation)
        self._last_scheduler_step = step
        transaction = self._transactions.pop(generation, None)
        if transaction is None:
            return 0
        self._remove_transaction_fingerprint(generation, transaction)
        self._pending_observation_count -= len(transaction.observations)
        if not commit_allowed:
            self.aborted_chains += 1
            return 0

        committed = 0
        for index, (key, _token_start, access_role) in enumerate(
            transaction.observations
        ):
            if access_role == PACE_ACCESS_PREFIX_HIT:
                self.prefix_hit_observations += 1
            elif access_role == PACE_ACCESS_SCATTER_HIT:
                self.scatter_hit_observations += 1
            else:
                self.unknown_observations += 1
            upstream: list[Any] = []
            start = max(0, index - self.anchor_horizon)
            for anchor_index in range(index - 1, start - 1, -1):
                anchor = transaction.observations[anchor_index][0]
                if anchor != key and anchor not in upstream:
                    upstream.append(anchor)
            committed += int(
                self._record_finish(
                    key,
                    finish_generation=self._generation_clock,
                    anchors=tuple(upstream),
                )
            )
        self.committed_chains += 1
        self.committed_observations += len(transaction.observations)
        return committed

    def abort(self, generation: int) -> bool:
        generation = self._strict_generation(generation)
        transaction = self._transactions.pop(generation, None)
        if transaction is None:
            return False
        self._remove_transaction_fingerprint(generation, transaction)
        self._pending_observation_count -= len(transaction.observations)
        self.aborted_chains += 1
        return True

    def contains(self, generation: int) -> bool:
        return self._strict_generation(generation) in self._transactions

    def recency_clock(self, key: Any, *, step: int) -> int:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(
                "PACE chain anchor recency key must be hashable"
            ) from exc
        return self._recency_clock_at_generation(
            key, self._current_generation(step)
        )

    def _recency_clock_at_generation(self, key: Any, generation: int) -> int:
        entry = self._entries.get(key)
        if entry is None:
            return 0
        freshest = entry.finish_generation
        for anchor in entry.anchors:
            anchor_entry = self._entries.get(anchor)
            if (
                anchor_entry is not None
                and anchor_entry.finish_generation > freshest
            ):
                freshest = anchor_entry.finish_generation
        if generation < freshest:
            raise ValueError(
                "PACE chain anchor recency generation clock moved backwards"
            )
        return freshest

    def compact_digest(self) -> tuple[Any, ...]:
        return (
            self.snapshot_version,
            self.snapshot_contract,
            self.clock_mode,
            self._generation_clock,
            self.value_mode,
            self.anchor_horizon,
            self.max_entries,
            self.max_pending_chains,
            self.max_pending_observations,
            len(self._entries),
            len(self._transactions),
            self._pending_observation_count,
            self.prefix_hit_observations,
            self.scatter_hit_observations,
            self.unknown_observations,
            self.committed_anchor_links,
            self.capacity_evictions,
            self.staged_observations,
            self.committed_observations,
            self.rejected_observations,
            self.committed_chains,
            self.aborted_chains,
            self.capacity_aborts,
            self.order_aborts,
            self._reject_through_generation,
            self._last_scheduler_step,
            self._fingerprint,
            self._transaction_fingerprint,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": self.snapshot_contract,
            "clock_mode": self.clock_mode,
            "generation_clock": self._generation_clock,
            "value_mode": self.value_mode,
            "anchor_horizon": self.anchor_horizon,
            "max_entries": self.max_entries,
            "max_pending_chains": self.max_pending_chains,
            "max_pending_observations": self.max_pending_observations,
            "entry_count": len(self._entries),
            "pending_chain_count": len(self._transactions),
            "pending_observation_count": self._pending_observation_count,
            "prefix_hit_observations": self.prefix_hit_observations,
            "scatter_hit_observations": self.scatter_hit_observations,
            "unknown_observations": self.unknown_observations,
            "committed_anchor_links": self.committed_anchor_links,
            "capacity_evictions": self.capacity_evictions,
            "staged_observations": self.staged_observations,
            "committed_observations": self.committed_observations,
            "rejected_observations": self.rejected_observations,
            "committed_chains": self.committed_chains,
            "aborted_chains": self.aborted_chains,
            "capacity_aborts": self.capacity_aborts,
            "order_aborts": self.order_aborts,
            "reject_through_generation": self._reject_through_generation,
            "last_scheduler_step": self._last_scheduler_step,
            "entry_fingerprint": f"{self._fingerprint:064x}",
            "pending_fingerprint": f"{self._transaction_fingerprint:064x}",
        }

    def clear(self) -> None:
        self._entries.clear()
        self._fingerprint = 0
        self._transactions.clear()
        self._transaction_fingerprint = 0
        self._pending_observation_count = 0
        self._reject_through_generation = 0
        self._generation_clock = 0
        self._last_scheduler_step = 0
        self.prefix_hit_observations = 0
        self.scatter_hit_observations = 0
        self.unknown_observations = 0
        self.committed_anchor_links = 0
        self.capacity_evictions = 0
        self.staged_observations = 0
        self.committed_observations = 0
        self.rejected_observations = 0
        self.committed_chains = 0
        self.aborted_chains = 0
        self.capacity_aborts = 0
        self.order_aborts = 0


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

    snapshot_version = 2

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
        self.pending_reset_generation: int | None = None
        self.pending_reset_regime: str | None = None
        self.last_committed_reset_generation = 0
        self.committed_resets = 0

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
            self.pending_reset_generation = self.current_generation
            self.pending_reset_regime = regime
        return self.current_generation

    def commit_pending_reset(self, *, commit_allowed: bool) -> str | None:
        """Commit one stable destination-regime reset at a clean chain finish."""

        if not isinstance(commit_allowed, bool):
            raise ValueError("PACE pressure reset commit flag must be boolean")
        generation = self.pending_reset_generation
        regime = self.pending_reset_regime
        if (
            not commit_allowed
            or generation is None
            or regime is None
            or generation != self.current_generation
            or regime != self.current_regime
            or generation <= self.last_committed_reset_generation
        ):
            return None
        self.last_committed_reset_generation = generation
        self.committed_resets += 1
        self.pending_reset_generation = None
        self.pending_reset_regime = None
        return regime

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": "pace.observed-pressure-episode.v2",
            "high_threshold": self.high_threshold,
            "current_generation": self.current_generation,
            "current_regime": self.current_regime,
            "previous_generation": self.previous_generation,
            "previous_regime": self.previous_regime,
            "regime_switches": self.regime_switches,
            "observation_count": self.observation_count,
            "pending_reset_generation": self.pending_reset_generation,
            "pending_reset_regime": self.pending_reset_regime,
            "last_committed_reset_generation": (
                self.last_committed_reset_generation
            ),
            "committed_resets": self.committed_resets,
        }

    def compact_digest(self) -> tuple[Any, ...]:
        """Return the exact constant-state episode projection without a dict."""

        return (
            self.snapshot_version,
            self.high_threshold,
            self.current_generation,
            self.current_regime,
            self.previous_generation,
            self.previous_regime,
            self.regime_switches,
            self.observation_count,
            self.pending_reset_generation,
            self.pending_reset_regime,
            self.last_committed_reset_generation,
            self.committed_resets,
        )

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
            "pending_reset_generation",
            "pending_reset_regime",
            "last_committed_reset_generation",
            "committed_resets",
        }
        if (
            set(snapshot) != expected
            or snapshot.get("snapshot_version") != cls.snapshot_version
            or snapshot.get("contract") != "pace.observed-pressure-episode.v2"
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
        pending_reset_generation = count(
            "pending_reset_generation", optional=True
        )
        current_regime = snapshot["current_regime"]
        previous_regime = snapshot["previous_regime"]
        pending_reset_regime = snapshot["pending_reset_regime"]
        if current_regime not in {None, "low", "high"}:
            raise ValueError("PACE pressure episode current regime is invalid")
        if previous_regime not in {None, "low", "high"}:
            raise ValueError("PACE pressure episode previous regime is invalid")
        if pending_reset_regime not in {None, "low", "high"}:
            raise ValueError("PACE pressure episode pending reset regime is invalid")
        if (current_generation == 0) != (current_regime is None):
            raise ValueError("PACE pressure episode current state is inconsistent")
        if (previous_generation is None) != (previous_regime is None):
            raise ValueError("PACE pressure episode previous state is inconsistent")
        if (pending_reset_generation is None) != (pending_reset_regime is None):
            raise ValueError("PACE pressure episode pending reset is inconsistent")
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
        tracker.pending_reset_generation = pending_reset_generation
        tracker.pending_reset_regime = pending_reset_regime
        tracker.last_committed_reset_generation = int(
            count("last_committed_reset_generation")
        )
        tracker.committed_resets = int(count("committed_resets"))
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
            or (
                tracker.pending_reset_generation is not None
                and (
                    tracker.pending_reset_generation < 2
                    or tracker.pending_reset_generation
                    != tracker.current_generation
                    or tracker.pending_reset_regime != tracker.current_regime
                    or tracker.pending_reset_generation
                    <= tracker.last_committed_reset_generation
                )
            )
            or tracker.last_committed_reset_generation
            > tracker.current_generation
            or (
                tracker.last_committed_reset_generation > 0
                and tracker.last_committed_reset_generation < 2
            )
            or (
                tracker.committed_resets == 0
            )
            != (tracker.last_committed_reset_generation == 0)
            or tracker.committed_resets > tracker.regime_switches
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
    losses: tuple[float, float]
    update_fast: bool
    update_slow: bool
    source_count: int
    eviction_episode_generation: int | None


class _PACEChainCredit:
    __slots__ = (
        "invalid",
        "invalid_reason",
        "loss_count",
        "loss_scale",
        "loss_pressure_sum",
        "loss_episode_generation",
        "false_count",
    )

    def __init__(self) -> None:
        self.invalid = False
        self.invalid_reason: str | None = None
        self.loss_count = [0, 0]
        self.loss_scale = [0.0, 0.0]
        self.loss_pressure_sum = [0.0, 0.0]
        self.loss_episode_generation: list[int | None] = [None, None]
        self.false_count = 0


class PACEChainCreditLedger:
    """Bounded request-chain credit transactions with identifier-free digest.

    A generation is an opaque monotonic integer allocated by the prefix-break
    tracker.  Recalled Ghosts stage constant-size sufficient statistics here;
    no learner state changes until ``finish`` commits the generation.
    """

    snapshot_version = 3
    snapshot_contract = "pace.transactional-relative-chain-loss.v3"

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
            "pace-chain-credit-v3",
            generation,
            entry.invalid,
            entry.invalid_reason,
            tuple(entry.loss_count),
            tuple(entry.loss_scale),
            tuple(entry.loss_pressure_sum),
            tuple(entry.loss_episode_generation),
            entry.false_count,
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
        if set(expert_blame) != set(PACE_EXPERTS):
            raise ValueError("PACE chain responsibility fields are invalid")
        blame = [expert_blame[expert] for expert in PACE_EXPERTS]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
            for value in blame
        ) or sorted(float(value) for value in blame) != [0.0, 1.0]:
            raise ValueError("PACE chain responsibility must be one-hot")
        blame = [float(value) for value in blame]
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

        if feedback_class == PACE_PREFIX_BREAK_UNKNOWN:
            entry = self._entry(generation)
            self._remove_fingerprint(generation, entry)
            self.staged_recalls += 1
            entry.invalid = True
            entry.invalid_reason = "unknown_feedback"
            self._add_fingerprint(generation, entry)
        elif feedback_class == PACE_PREFIX_BREAK_TRUE:
            expert = PACE_EXPERTS[blame.index(1.0)]
            self.stage_loss(
                generation,
                expert=expert,
                feedback_scale=scale,
                pressure=bounded_pressure,
                eviction_episode_generation=eviction_episode_generation,
                source="actual_ghost",
            )
        else:
            entry = self._entry(generation)
            self._remove_fingerprint(generation, entry)
            self.staged_recalls += 1
            entry.false_count += 1
            self._add_fingerprint(generation, entry)

    def stage_loss(
        self,
        generation: int,
        *,
        expert: str,
        feedback_scale: float,
        pressure: float,
        eviction_episode_generation: int,
        source: str,
    ) -> None:
        """Stage one bounded expert loss from Ghost or resident shadow."""

        generation = self._strict_generation(generation, "chain")
        eviction_episode_generation = self._strict_generation(
            eviction_episode_generation, "eviction episode"
        )
        if expert not in PACE_EXPERTS:
            raise ValueError("PACE chain loss expert is invalid")
        if source not in {"actual_ghost", "resident_shadow"}:
            raise ValueError("PACE chain loss source is invalid")
        if (
            isinstance(feedback_scale, bool)
            or not isinstance(feedback_scale, (int, float))
            or not math.isfinite(float(feedback_scale))
            or not 0.0 <= float(feedback_scale) <= 1.0
        ):
            raise ValueError("PACE chain loss scale is invalid")
        bounded_pressure = _finite_unit(pressure)
        if float(feedback_scale) == 0.0:
            return
        index = PACE_EXPERTS.index(expert)
        entry = self._entry(generation)
        self._remove_fingerprint(generation, entry)
        self.staged_recalls += 1
        entry.loss_count[index] += 1
        entry.loss_scale[index] = max(
            entry.loss_scale[index], float(feedback_scale)
        )
        entry.loss_pressure_sum[index] += bounded_pressure
        episode = entry.loss_episode_generation[index]
        if episode is None:
            entry.loss_episode_generation[index] = eviction_episode_generation
        elif episode != eviction_episode_generation:
            # Zero denotes mixed historical episodes.  Slow memory can still
            # learn, but the phase-local fast bank must not consume it.
            entry.loss_episode_generation[index] = 0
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

        baseline = min(entry.loss_scale)
        relative = [value - baseline for value in entry.loss_scale]
        feedback_weight = max(relative)
        commits: list[PACEChainCommit] = []
        if feedback_weight > 0.0:
            normalized = tuple(
                value / feedback_weight for value in relative
            )
            weighted_pressure = 0.0
            pressure_mass = 0.0
            losing_episodes: set[int | None] = set()
            source_count = 0
            for index, relative_loss in enumerate(relative):
                if relative_loss <= 0.0:
                    continue
                count = entry.loss_count[index]
                source_count += count
                weighted_pressure += relative_loss * (
                    entry.loss_pressure_sum[index] / max(1, count)
                )
                pressure_mass += relative_loss
                losing_episodes.add(entry.loss_episode_generation[index])
            pressure = weighted_pressure / pressure_mass
            episode = (
                next(iter(losing_episodes))
                if len(losing_episodes) == 1
                else None
            )
            commits.append(
                PACEChainCommit(
                    PACE_PREFIX_BREAK_TRUE,
                    pressure,
                    feedback_weight,
                    normalized,  # type: ignore[arg-type]
                    bool(
                        current_regime == "high"
                        and pressure > self.high_threshold
                        and episode == current_episode_generation
                    ),
                    True,
                    source_count,
                    episode,
                )
            )
        if entry.false_count:
            # Post-break reuse is auditable but cannot identify the eviction
            # that caused the first lost contiguous prefix.
            self.coalesced_false_recalls += max(0, entry.false_count - 1)
        self.committed_chains += 1
        self.true_updates += int(any(
            commit.feedback_class == PACE_PREFIX_BREAK_TRUE
            for commit in commits
        ))
        return tuple(commits)

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": self.snapshot_contract,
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

    def compact_digest(self) -> tuple[Any, ...]:
        """Return bounded chain-credit state without snapshot serialization."""

        return (
            self.snapshot_version,
            self.max_chains,
            self.high_threshold,
            len(self._chains),
            self._fingerprint,
            self.staged_recalls,
            self.committed_chains,
            self.aborted_chains,
            self.capacity_aborts,
            self.true_updates,
            self.false_updates,
            self.coalesced_false_recalls,
        )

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


def compile_recency_clock(*, current_step: int, last_access_step: int) -> int:
    """Compile observed recency without logarithms or window normalization."""

    if type(current_step) is not int or current_step < 0:
        raise ValueError("current_step must be a non-negative integer")
    if type(last_access_step) is not int or last_access_step < 0:
        raise ValueError("last_access_step must be a non-negative integer")
    age_steps = max(0, current_step - last_access_step)
    return min(PACE_TIER_MAX, age_steps.bit_length())


class PACEProtection(NamedTuple):
    """Frozen v6 protection compiled from already-observed candidate state."""

    reuse_tier: int
    frontier_tier: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": _PACE_HISTORICAL_PROTECTION_CONTRACT,
            "reuse_tier": self.reuse_tier,
            "frontier_tier": self.frontier_tier,
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACEProtection":
        if set(snapshot) != {"contract", "reuse_tier", "frontier_tier"}:
            raise ValueError("PACE compiled protection fields are invalid")
        if snapshot.get("contract") != _PACE_HISTORICAL_PROTECTION_CONTRACT:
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
    chain_anchor_recency: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": PACE_COMPILED_STATE_CONTRACT,
            "learner_update_count": self.learner_update_count,
            "pressure_bin": self.pressure_bin,
            "recency": self.recency,
            "chain_anchor_recency": self.chain_anchor_recency,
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


@dataclass(frozen=True)
class PACEProposalCandidate:
    """One complete logical eviction unit visible to both experts."""

    key: Any
    eviction_size: int
    chain_anchor_recency_clock: int


@dataclass(frozen=True)
class PACEExpertProposals:
    """Two independently reviewable victim plans over one safe window."""

    recency: tuple[Any, ...]
    chain_anchor_recency: tuple[Any, ...]

    def for_expert(self, expert: str) -> tuple[Any, ...]:
        if expert == "recency":
            return self.recency
        if expert == "chain_anchor_recency":
            return self.chain_anchor_recency
        raise ValueError("PACE selected expert is invalid")

    def responsible_expert(
        self,
        key: Any,
        *,
        selected_expert: str,
    ) -> str | None:
        return self.responsibility(selected_expert=selected_expert).get(key)

    def responsibility(self, *, selected_expert: str) -> dict[Any, str]:
        """Return exact disagreement responsibility in O(window)."""

        selected_plan = self.for_expert(selected_expert)
        alternative_plan = self.for_expert(
            "chain_anchor_recency"
            if selected_expert == "recency"
            else "recency"
        )
        if len(selected_plan) == len(alternative_plan) == 1:
            key = selected_plan[0]
            return {} if key == alternative_plan[0] else {key: selected_expert}
        selected = set(selected_plan)
        alternative = set(alternative_plan)
        return {
            key: selected_expert for key in selected if key not in alternative
        }

    @property
    def consensus(self) -> bool:
        if len(self.recency) == len(self.chain_anchor_recency) == 1:
            return self.recency[0] == self.chain_anchor_recency[0]
        return set(self.recency) == set(self.chain_anchor_recency)


def _strict_chain_anchor_clock(value: Any) -> int:
    if (
        type(value) is not int
        or not 0 <= value <= PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX
    ):
        raise ValueError("PACE chain_anchor_recency_clock is invalid")
    return value


def _stable_chain_clock_order(
    candidates: Sequence[PACEProposalCandidate],
) -> list[PACEProposalCandidate]:
    """Stable fixed-width radix order; equal clocks retain LRU order."""

    ordered = list(candidates)
    for shift in range(0, 64, 8):
        buckets: list[list[PACEProposalCandidate]] = [
            [] for _bucket in range(256)
        ]
        for candidate in ordered:
            buckets[(candidate.chain_anchor_recency_clock >> shift) & 0xFF].append(
                candidate
            )
        ordered = [candidate for bucket in buckets for candidate in bucket]
    return ordered


def build_expert_proposals(
    candidates: Sequence[PACEProposalCandidate],
    *,
    required_size: int,
) -> PACEExpertProposals:
    """Build LRU and chain-anchor-recency plans in O(window)."""

    if type(required_size) is not int or required_size <= 0:
        raise ValueError("PACE required proposal size must be positive")
    seen: set[Any] = set()
    available = 0
    recency: list[Any] = []
    recency_size = 0
    validated: list[PACEProposalCandidate] = []
    for candidate in candidates:
        try:
            hash(candidate.key)
        except TypeError as exc:
            raise ValueError("PACE proposal key must be hashable") from exc
        if candidate.key in seen:
            raise ValueError("PACE proposal window repeats a logical key")
        seen.add(candidate.key)
        if type(candidate.eviction_size) is not int or candidate.eviction_size <= 0:
            raise ValueError("PACE proposal eviction size must be positive")
        _strict_chain_anchor_clock(candidate.chain_anchor_recency_clock)
        if recency_size < required_size:
            recency.append(candidate.key)
            recency_size += candidate.eviction_size
        validated.append(candidate)
        available += candidate.eviction_size
    if available < required_size:
        raise ValueError("PACE proposal window cannot release required size")

    chain_anchor_recency: list[Any] = []
    utility_size = 0
    for candidate in _stable_chain_clock_order(validated):
        chain_anchor_recency.append(candidate.key)
        utility_size += candidate.eviction_size
        if utility_size >= required_size:
            break
    if recency_size < required_size or utility_size < required_size:
        raise ValueError("PACE expert proposal is incomplete")
    return PACEExpertProposals(
        tuple(recency), tuple(chain_anchor_recency)
    )


def build_single_victim_expert_proposals(
    candidates: Iterable[tuple[Any, int, int]],
    *,
    required_size: int,
) -> PACEExpertProposals:
    """One-pass common path without candidate wrappers, buckets, or sets."""

    if type(required_size) is not int or required_size <= 0:
        raise ValueError("PACE required proposal size must be positive")
    recency_key: Any | None = None
    coverage_key: Any | None = None
    oldest_clock = PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX + 1
    for key, raw_clock, eviction_size in candidates:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("PACE proposal key must be hashable") from exc
        clock = _strict_chain_anchor_clock(raw_clock)
        if type(eviction_size) is not int or eviction_size < required_size:
            raise ValueError("PACE single-victim fast path is unavailable")
        if recency_key is None:
            recency_key = key
        if clock < oldest_clock:
            coverage_key = key
            oldest_clock = clock
    if recency_key is None or coverage_key is None:
        raise ValueError("PACE proposal window is empty")
    return PACEExpertProposals((recency_key,), (coverage_key,))


class PACEExpertSelector:
    """Constant-state deterministic weighted-fair choice between two plans."""

    snapshot_version = 3

    def __init__(self, *, initial_credit: float = 0.5) -> None:
        if (
            isinstance(initial_credit, bool)
            or not isinstance(initial_credit, (int, float))
            or not math.isfinite(float(initial_credit))
            or not 0.0 <= float(initial_credit) < 1.0
        ):
            raise ValueError("PACE selector credit must be finite and in [0, 1)")
        self.initial_credit = float(initial_credit)
        self.chain_anchor_recency_credit = float(initial_credit)
        self.disagreement_count = 0
        self.consensus_count = 0
        self.recency_selection_count = 0
        self.chain_anchor_recency_selection_count = 0
        self.credit_reset_count = 0

    def choose(
        self,
        proposals: PACEExpertProposals,
        *,
        pressure: float,
        compiled: PACECompiledWeights,
    ) -> str:
        if not isinstance(proposals, PACEExpertProposals):
            raise ValueError("PACE expert proposals are invalid")
        PACECompiledWeights.from_snapshot(compiled.snapshot())
        return self.choose_compiled(
            proposals,
            pressure=_finite_unit(pressure),
            compiled=compiled,
        )

    def choose_compiled(
        self,
        proposals: PACEExpertProposals,
        *,
        pressure: float,
        compiled: PACECompiledWeights,
    ) -> str:
        """Choose from policy-owned proposals and already validated weights."""

        if proposals.consensus:
            self.consensus_count += 1
            return "recency"
        self.disagreement_count += 1
        if pressure <= PACE_LRU_BYPASS_PRESSURE:
            self.recency_selection_count += 1
            return "recency"
        self.chain_anchor_recency_credit += (
            compiled.chain_anchor_recency / PACE_WEIGHT_SCALE
        )
        if self.chain_anchor_recency_credit >= 1.0:
            self.chain_anchor_recency_credit -= 1.0
            self.chain_anchor_recency_selection_count += 1
            return "chain_anchor_recency"
        self.recency_selection_count += 1
        return "recency"

    def reset_credit(self) -> None:
        self.chain_anchor_recency_credit = self.initial_credit
        self.credit_reset_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": self.snapshot_version,
            "contract": "pace.deterministic-weighted-fair-selector.v3",
            "initial_credit": self.initial_credit,
            "chain_anchor_recency_credit": (
                self.chain_anchor_recency_credit
            ),
            "disagreement_count": self.disagreement_count,
            "consensus_count": self.consensus_count,
            "recency_selection_count": self.recency_selection_count,
            "chain_anchor_recency_selection_count": (
                self.chain_anchor_recency_selection_count
            ),
            "credit_reset_count": self.credit_reset_count,
        }

    def compact_digest(self) -> tuple[Any, ...]:
        """Return selector state without allocating its snapshot mapping."""

        return (
            self.snapshot_version,
            self.initial_credit,
            self.chain_anchor_recency_credit,
            self.disagreement_count,
            self.consensus_count,
            self.recency_selection_count,
            self.chain_anchor_recency_selection_count,
            self.credit_reset_count,
        )

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACEExpertSelector":
        expected = {
            "snapshot_version",
            "contract",
            "initial_credit",
            "chain_anchor_recency_credit",
            "disagreement_count",
            "consensus_count",
            "recency_selection_count",
            "chain_anchor_recency_selection_count",
            "credit_reset_count",
        }
        if (
            set(snapshot) != expected
            or snapshot.get("snapshot_version") != cls.snapshot_version
            or snapshot.get("contract")
            != "pace.deterministic-weighted-fair-selector.v3"
        ):
            raise ValueError("PACE selector snapshot identity is invalid")
        initial_credit = snapshot["initial_credit"]
        if isinstance(initial_credit, bool) or not isinstance(
            initial_credit, (int, float)
        ):
            raise ValueError("PACE selector snapshot initial credit is invalid")
        selector = cls(initial_credit=float(initial_credit))
        credit = snapshot["chain_anchor_recency_credit"]
        if (
            isinstance(credit, bool)
            or not isinstance(credit, (int, float))
            or not math.isfinite(float(credit))
            or not 0.0 <= float(credit) < 1.0
        ):
            raise ValueError("PACE selector snapshot credit is invalid")
        selector.chain_anchor_recency_credit = float(credit)
        for field in (
            "disagreement_count",
            "consensus_count",
            "recency_selection_count",
            "chain_anchor_recency_selection_count",
            "credit_reset_count",
        ):
            value = snapshot[field]
            if type(value) is not int or value < 0:
                raise ValueError("PACE selector snapshot counter is invalid")
            setattr(selector, field, value)
        if (
            selector.recency_selection_count
            + selector.chain_anchor_recency_selection_count
            != selector.disagreement_count
        ):
            raise ValueError("PACE selector snapshot counters are inconsistent")
        return selector


class PressureAdaptiveExpertWeights:
    """Two pressure banks with fast and slow multiplicative-weight memory."""

    def __init__(
        self,
        *,
        low_prior: Sequence[float] = (0.50, 0.50),
        high_prior: Sequence[float] = (0.50, 0.50),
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
        self.fast_reset_count = 0
        self.low_fast_reset_count = 0
        self.high_fast_reset_count = 0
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

    def reset_fast(self, regime: str) -> None:
        """Reset only one destination fast bank after a confirmed drift."""

        if regime not in {"low", "high"}:
            raise ValueError("PACE fast reset regime is invalid")
        self._fast[regime] = list(self._priors[regime])
        self.update_count += 1
        self.fast_reset_count += 1
        if regime == "low":
            self.low_fast_reset_count += 1
        else:
            self.high_fast_reset_count += 1
        self._rebuild_compiled_weights()

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": 4,
            "algorithm": "pressure_conditioned_negative_entropy_multiplicative_weights",
            "scoring_contract": PACE_SCORING_CONTRACT,
            "compiled_state_contract": PACE_COMPILED_STATE_CONTRACT,
            "compiled_pressure_bins": PACE_PRESSURE_BINS,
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
            "fast_reset_count": self.fast_reset_count,
            "low_fast_reset_count": self.low_fast_reset_count,
            "high_fast_reset_count": self.high_fast_reset_count,
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
    ) -> "PressureAdaptiveExpertWeights":
        """Restore an independently captured pre-decision learner state."""

        if (
            snapshot.get("snapshot_version") != 4
            or snapshot.get("algorithm")
            != "pressure_conditioned_negative_entropy_multiplicative_weights"
            or snapshot.get("scoring_contract") != PACE_SCORING_CONTRACT
            or snapshot.get("compiled_state_contract")
            != PACE_COMPILED_STATE_CONTRACT
            or snapshot.get("compiled_pressure_bins") != PACE_PRESSURE_BINS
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
        fast_reset_count = snapshot.get("fast_reset_count")
        low_fast_reset_count = snapshot.get("low_fast_reset_count")
        high_fast_reset_count = snapshot.get("high_fast_reset_count")
        if (
            type(fast_update_count) is not int
            or type(slow_update_count) is not int
            or type(fast_reset_count) is not int
            or type(low_fast_reset_count) is not int
            or type(high_fast_reset_count) is not int
            or fast_update_count < 0
            or slow_update_count < 0
            or fast_reset_count < 0
            or low_fast_reset_count < 0
            or high_fast_reset_count < 0
            or fast_update_count > update_count
            or slow_update_count > update_count
            or fast_reset_count > update_count
            or low_fast_reset_count + high_fast_reset_count
            != fast_reset_count
            or fast_update_count + fast_reset_count > update_count
        ):
            raise ValueError("PACE learner route counters are invalid")
        learner.update_count = update_count
        learner.fast_update_count = fast_update_count
        learner.slow_update_count = slow_update_count
        learner.fast_reset_count = fast_reset_count
        learner.low_fast_reset_count = low_fast_reset_count
        learner.high_fast_reset_count = high_fast_reset_count
        learner._rebuild_compiled_weights()
        return learner


class PACEResidentShadowTracker:
    """Bounded counterfactual ledger for alternative-exclusive residents.

    Shadow state is feedback-only: selectors never consult it.  A later true
    contiguous-prefix hit charges the expert that proposed evicting the key;
    all other outcomes are censored.
    """

    def __init__(
        self,
        *,
        max_registry: int = 512,
        feedback_half_life_steps: float = 64.0,
        min_feedback_weight: float = 0.01,
    ) -> None:
        if type(max_registry) is not int or max_registry <= 0:
            raise ValueError("PACE resident shadow cap must be positive")
        if (
            not math.isfinite(feedback_half_life_steps)
            or feedback_half_life_steps <= 0.0
        ):
            raise ValueError("PACE resident shadow half-life is invalid")
        if (
            not math.isfinite(min_feedback_weight)
            or not 0.0 <= min_feedback_weight <= 1.0
        ):
            raise ValueError("PACE resident shadow minimum weight is invalid")
        self.max_registry = max_registry
        self.feedback_half_life_steps = float(feedback_half_life_steps)
        self.min_feedback_weight = float(min_feedback_weight)
        self.resident_registry: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self._fingerprint = 0
        self.recorded = 0
        self.prefix_recalls = 0
        self.censored = {
            "overflow": 0,
            "overwrite": 0,
            "actual_eviction": 0,
            "scatter_hit": 0,
            "unknown": 0,
            "expired": 0,
        }

    @staticmethod
    def _entry_fingerprint(key: Any, record: Mapping[str, Any]) -> int:
        payload = repr(
            (
                "pace-resident-shadow-v1",
                key,
                record["expert"],
                record["pressure"],
                record["step"],
                record["episode_generation"],
            )
        ).encode("utf-8", "backslashreplace")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    def _pop(self, key: Any) -> dict[str, Any] | None:
        record = self.resident_registry.pop(key, None)
        if record is not None:
            self._fingerprint ^= self._entry_fingerprint(key, record)
        return record

    def record(
        self,
        key: Any,
        *,
        expert: str,
        pressure: float,
        observation_step: int,
        episode_generation: int,
    ) -> None:
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError("PACE resident shadow key must be hashable") from exc
        if expert not in PACE_EXPERTS:
            raise ValueError("PACE resident shadow expert is invalid")
        if type(episode_generation) is not int or episode_generation <= 0:
            raise ValueError("PACE resident shadow episode is invalid")
        if self._pop(key) is not None:
            self.censored["overwrite"] += 1
        record = {
            "expert": expert,
            "pressure": _finite_unit(pressure),
            "step": max(0, int(observation_step)),
            "episode_generation": episode_generation,
        }
        self.resident_registry[key] = record
        self._fingerprint ^= self._entry_fingerprint(key, record)
        while len(self.resident_registry) > self.max_registry:
            old_key, old_record = self.resident_registry.popitem(last=False)
            self._fingerprint ^= self._entry_fingerprint(old_key, old_record)
            self.censored["overflow"] += 1
        self.recorded += 1

    def censor(self, key: Any, *, reason: str) -> bool:
        if reason not in self.censored:
            raise ValueError("PACE resident shadow censor reason is invalid")
        if self._pop(key) is None:
            return False
        self.censored[reason] += 1
        return True

    def recall_prefix_hit(
        self,
        key: Any,
        *,
        current_step: int,
    ) -> dict[str, Any] | None:
        record = self._pop(key)
        if record is None:
            return None
        age_steps = max(0, int(current_step) - int(record["step"]))
        feedback_weight = math.exp2(
            -age_steps / self.feedback_half_life_steps
        )
        if feedback_weight < self.min_feedback_weight:
            self.censored["expired"] += 1
            return None
        self.prefix_recalls += 1
        return {
            "expert": str(record["expert"]),
            "pressure": float(record["pressure"]),
            "feedback_scale": feedback_weight,
            "age_steps": age_steps,
            "eviction_episode_generation": int(
                record["episode_generation"]
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": "pace.bounded-resident-shadow.v1",
            "max_registry": self.max_registry,
            "feedback_half_life_steps": self.feedback_half_life_steps,
            "min_feedback_weight": self.min_feedback_weight,
            "registry_entry_count": len(self.resident_registry),
            "registry_fingerprint": f"{self._fingerprint:064x}",
            "recorded": self.recorded,
            "prefix_recalls": self.prefix_recalls,
            "censored": dict(self.censored),
        }

    def compact_digest(self) -> tuple[Any, ...]:
        return (
            "pace.bounded-resident-shadow.v1",
            self.max_registry,
            self.feedback_half_life_steps,
            self.min_feedback_weight,
            len(self.resident_registry),
            self._fingerprint,
            self.recorded,
            self.prefix_recalls,
            tuple(sorted(self.censored.items())),
        )

    def clear(self) -> None:
        self.resident_registry.clear()
        self._fingerprint = 0
        self.recorded = 0
        self.prefix_recalls = 0
        for reason in self.censored:
            self.censored[reason] = 0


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
        selected_expert: str,
        observation_step: int,
        episode_generation: int = 1,
    ) -> None:
        if type(episode_generation) is not int or episode_generation <= 0:
            raise ValueError("PACE Ghost episode generation must be positive")
        if selected_expert not in PACE_EXPERTS:
            raise ValueError("PACE Ghost selected expert is invalid")
        if self.evicted_registry.pop(key, None) is not None:
            self.overwritten_evictions += 1
        self.evicted_registry[key] = {
            "step": max(0, int(observation_step)),
            "pressure": _finite_unit(pressure),
            "selected_expert": selected_expert,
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
            "selected_expert": str(record["selected_expert"]),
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


__all__ = [
    "PACE_EXPERTS",
    "PACE_LEGACY_POLICY_ID",
    "PACE_LEGACY_SCORING_CONTRACT",
    "PACE_LEGACY_COMPILED_STATE_CONTRACT",
    "PACE_POLICY_ID",
    "PACE_COMPILED_STATE_CONTRACT",
    "PACE_PRESSURE_BINS",
    "PACE_LRU_BYPASS_PRESSURE",
    "PACE_TIER_MAX",
    "PACE_WEIGHT_SCALE",
    "PACEChainCommit",
    "PACEChainCreditLedger",
    "PACECompiledWeights",
    "PACEExpertProposals",
    "PACEExpertSelector",
    "PACEGhostTracker",
    "PACEResidentShadowTracker",
    "PACEProposalCandidate",
    "PACEProtection",
    "PACEPressureEpisodeTracker",
    "PressureAdaptiveExpertWeights",
    "PACE_MISS_EWMA_ALPHA",
    "PACE_SCORING_CONTRACT",
    "PACE_PREFIX_BREAK_CLASSES",
    "PACE_PREFIX_BREAK_FALSE",
    "PACE_PREFIX_BREAK_TRUE",
    "PACE_PREFIX_BREAK_UNKNOWN",
    "PACE_PREFIX_BREAK_TRACKER_CAP",
    "PACE_ACCESS_PREFIX_HIT",
    "PACE_ACCESS_ROLES",
    "PACE_ACCESS_SCATTER_HIT",
    "PACE_ACCESS_UNKNOWN",
    "PACE_CHAIN_ANCHOR_RECENCY_CAP",
    "PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MAX",
    "PACE_CHAIN_ANCHOR_RECENCY_CLOCK_MODE",
    "PACE_CHAIN_ANCHOR_RECENCY_HORIZON",
    "PACE_CHAIN_ANCHOR_RECENCY_VALUE_MODE",
    "PACEChainAnchorRecencyTracker",
    "PACE_PREFIX_FREQUENCY_CAP",
    "PACE_PREFIX_FREQUENCY_CLOCK_MODE",
    "PACE_PREFIX_FREQUENCY_HALF_LIFE_GENERATIONS",
    "PACE_PREFIX_FREQUENCY_HALF_LIFE_UNIT",
    "PACEPrefixFrequencyTracker",
    "PrefixBreakOutcomeTracker",
    "PrefixBreakCompletedResult",
    "PrefixBreakFinishResult",
    "compile_candidate_protection",
    "compile_recency_tier",
    "build_expert_proposals",
    "build_single_victim_expert_proposals",
    "pace_effective_pressure",
    "pace_prefix_break_feedback_scale",
]
