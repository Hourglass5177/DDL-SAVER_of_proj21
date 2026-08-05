"""CPU replacement replay over policy-independent logical access events."""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from src.saver.scoring.pace_learner import (
    PACE_ACCESS_ROLES,
    PACE_POLICY_ID,
    PACE_PREFIX_BREAK_CLASSES,
    PACE_PREFIX_BREAK_UNKNOWN,
    PrefixBreakOutcomeTracker,
)

from .contracts import (
    DECISION_TRACE_SCHEMA_VERSION,
    ContractError,
    sha256_json,
    validate_access_event,
    validate_decision_trace,
    validate_oracle_label,
    validate_pace_feedback_ledger,
)


FULL_RESIDENT = "logical_full_resident"
PRODUCTION_BOUNDED = "logical_production_bounded"
REFERENCE_SNAPSHOT = "reference_snapshot"
_LOGICAL_REPLAY_MODES = frozenset({FULL_RESIDENT, PRODUCTION_BOUNDED})


class ReplayError(ContractError):
    """Raised for a replay result that cannot be made faithful and safe."""


@dataclass(frozen=True)
class AccessEvent:
    event_seq: int
    request_id: str
    arrival_offset_us: int
    logical_content_id: str
    token_start: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    logical_bytes: int
    metadata: Mapping[str, Any]

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "AccessEvent":
        validate_access_event(row)
        return cls(
            event_seq=int(row["event_seq"]),
            request_id=str(row["request_id"]),
            arrival_offset_us=int(row["arrival_offset_us"]),
            logical_content_id=str(row["logical_content_id"]),
            token_start=int(row["token_start"]),
            token_count=int(row["token_count"]),
            expected_group_indices=tuple(int(value) for value in row["expected_group_indices"]),
            logical_bytes=int(row["logical_bytes"]),
            metadata=dict(row["metadata"]),
        )

    def policy_visible(
        self, *, chain_generation: int | None = None
    ) -> "PolicyAccessEvent":
        """Return the deliberately smaller online-policy input surface.

        Scenario, state, session, tenant and prefix-lineage labels remain in
        the artifact for analysis only; a policy cannot discover them through
        this object.
        """
        return PolicyAccessEvent(
            event_seq=self.event_seq,
            arrival_offset_us=self.arrival_offset_us,
            logical_content_id=self.logical_content_id,
            token_start=self.token_start,
            token_count=self.token_count,
            expected_group_indices=self.expected_group_indices,
            logical_bytes=self.logical_bytes,
            chain_generation=chain_generation,
        )


@dataclass(frozen=True)
class PolicyAccessEvent:
    """Safe event with no labels and only an opaque chain generation."""

    event_seq: int
    arrival_offset_us: int
    logical_content_id: str
    token_start: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    logical_bytes: int
    chain_generation: int | None = None

    def __post_init__(self) -> None:
        if self.chain_generation is not None and (
            type(self.chain_generation) is not int
            or self.chain_generation <= 0
        ):
            raise ReplayError("policy chain generation must be positive")


@dataclass(frozen=True)
class ResidentCandidate:
    """A safe, complete logical cache unit visible to an eviction policy."""

    logical_content_id: str
    logical_bytes: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    last_access_event_seq: int
    access_count: int


@dataclass(frozen=True)
class PressureSnapshot:
    """Safe pressure observed at the logical decision boundary."""

    cpu_pressure: float
    ssd_pressure: float | None
    pending_ssd_jobs: int | None
    pending_ssd_read_jobs: int | None
    pending_ssd_write_jobs: int | None
    pending_ssd_write_bytes: int | None
    max_pending_ssd_write_jobs: int | None
    max_pending_ssd_write_bytes: int | None
    resident_bytes: int
    capacity_bytes: int
    source: str
    scope: str

    def as_row(self) -> dict[str, Any]:
        return {
            "cpu_pressure": self.cpu_pressure,
            "ssd_pressure": self.ssd_pressure,
            "pending_ssd_jobs": self.pending_ssd_jobs,
            "pending_ssd_read_jobs": self.pending_ssd_read_jobs,
            "pending_ssd_write_jobs": self.pending_ssd_write_jobs,
            "pending_ssd_write_bytes": self.pending_ssd_write_bytes,
            "max_pending_ssd_write_jobs": self.max_pending_ssd_write_jobs,
            "max_pending_ssd_write_bytes": self.max_pending_ssd_write_bytes,
            "resident_bytes": self.resident_bytes,
            "capacity_bytes": self.capacity_bytes,
            "source": self.source,
            "scope": self.scope,
        }


@dataclass(frozen=True)
class CandidateWindowContract:
    """Explicit physical-to-logical candidate-window unit conversion."""

    candidate_window_unit: str
    physical_candidate_limit: int
    logical_candidate_limit: int
    kv_group_count: int
    requested_physical_victims: int
    selection_rule: str
    scope: str = "logical_replay_complete_kv_groups"

    def as_row(self) -> dict[str, Any]:
        return {
            "candidate_window_unit": self.candidate_window_unit,
            "physical_candidate_limit": self.physical_candidate_limit,
            "logical_candidate_limit": self.logical_candidate_limit,
            "kv_group_count": self.kv_group_count,
            "requested_physical_victims": self.requested_physical_victims,
            "selection_rule": self.selection_rule,
            "scope": self.scope,
        }


@dataclass(frozen=True)
class EvictionContext:
    """Policy input.  It contains no physical source, refcount, or future data."""

    decision_seq: int
    event_seq: int
    required_free_bytes: int
    capacity_bytes: int
    replay_mode: str
    resident_set_hash: str
    candidates: tuple[ResidentCandidate, ...]
    candidate_window_truncated: bool
    pressure_snapshot: PressureSnapshot | None = None
    candidate_window_contract: CandidateWindowContract | None = None


@dataclass(frozen=True)
class VictimDecision:
    logical_content_ids: tuple[str, ...]
    candidate_scores: Mapping[str, float | int | None] = field(default_factory=dict)
    reason: str = ""
    policy_state_digest: str | None = None
    candidate_table: tuple[Mapping[str, Any], ...] | None = None
    last_applied_prefix_break_feedback: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ReplayFeedback:
    event_seq: int
    action: str
    success: bool
    logical_content_ids: tuple[str, ...]
    fallback_reason: str | None = None
    outcome: str | None = None
    scope: str = "logical_replay"
    prefix_break_recall: str | None = None
    access_role: str | None = None

    def __post_init__(self) -> None:
        outcomes = {
            ("hit", True): "logical_hit",
            ("hit", False): "logical_hit_failed",
            ("miss_insert", True): "logical_inserted",
            ("miss_insert", False): "logical_insert_failed",
            ("evict", True): "logical_applied",
            ("evict", False): "logical_apply_failed",
        }
        expected = outcomes.get((self.action, self.success))
        if expected is None:
            raise ReplayError(f"unsupported replay feedback action: {self.action}")
        if self.outcome is None:
            object.__setattr__(self, "outcome", expected)
        elif self.outcome != expected:
            raise ReplayError(
                "replay feedback outcome is inconsistent with action/success"
            )
        if self.scope != "logical_replay":
            raise ReplayError("replay feedback scope must be logical_replay")
        if self.prefix_break_recall is not None:
            if not self.success or self.action not in {"hit", "miss_insert"}:
                raise ReplayError(
                    "prefix-break feedback is valid only for successful completed access"
                )
            if self.prefix_break_recall not in PACE_PREFIX_BREAK_CLASSES:
                raise ReplayError("prefix-break feedback class is invalid")
        if self.access_role is not None:
            if not self.success or self.action not in {"hit", "miss_insert"}:
                raise ReplayError(
                    "access-role feedback is valid only for successful completed access"
                )
            if self.access_role not in PACE_ACCESS_ROLES:
                raise ReplayError("access-role feedback class is invalid")


class EvictionPolicy(Protocol):
    """The only normal policy surface supplied by the offline replay engine."""

    policy_id: str
    is_oracle_policy: bool

    def on_access(self, event: PolicyAccessEvent) -> None: ...

    def select_victims(self, context: EvictionContext) -> VictimDecision: ...

    def on_feedback(self, feedback: ReplayFeedback) -> None: ...

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None: ...


class _BasePolicy:
    is_oracle_policy = False
    fail_closed = False

    def on_access(self, event: PolicyAccessEvent) -> None:
        del event

    def on_feedback(self, feedback: ReplayFeedback) -> None:
        del feedback

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        del generation, event_seq, commit_allowed


class LRUPolicy(_BasePolicy):
    """Deterministic reference policy: candidate order is oldest to newest."""

    policy_id = "lru-reference.v1"

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        selected: list[str] = []
        released = 0
        for candidate in context.candidates:
            selected.append(candidate.logical_content_id)
            released += candidate.logical_bytes
            if released >= context.required_free_bytes:
                break
        return VictimDecision(tuple(selected), reason="lru_oldest_first")


class BeladyPolicy(_BasePolicy):
    """Explicit oracle-only upper-bound policy.

    It is never constructed by a normal policy adapter.  The caller must pass
    validated sidecar rows and opt into ``allow_oracle_policy`` in replay.
    """

    policy_id = "belady-oracle.v1"
    is_oracle_policy = True

    def __init__(self, future_positions: Mapping[str, Sequence[int]]) -> None:
        normalized: dict[str, tuple[int, ...]] = {}
        for content_id, positions in future_positions.items():
            values = tuple(int(position) for position in positions)
            if values != tuple(sorted(set(values))):
                raise ReplayError("Belady future positions must be sorted and unique")
            normalized[str(content_id)] = values
        self._future_positions = normalized

    @classmethod
    def from_oracle_rows(cls, rows: Sequence[Mapping[str, Any]]) -> "BeladyPolicy":
        positions: dict[str, list[int]] = defaultdict(list)
        for row in rows:
            validate_oracle_label(row)
            positions[str(row["logical_content_id"])].append(int(row["event_seq"]))
        return cls(positions)

    def _next_use_after(self, content_id: str, event_seq: int) -> int | None:
        positions = self._future_positions.get(content_id, ())
        index = bisect_right(positions, event_seq)
        return positions[index] if index < len(positions) else None

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        next_uses = {
            candidate.logical_content_id: self._next_use_after(
                candidate.logical_content_id,
                context.event_seq,
            )
            for candidate in context.candidates
        }
        ranked = sorted(
            context.candidates,
            key=lambda candidate: (
                -(
                    next_uses[candidate.logical_content_id]
                    if next_uses[candidate.logical_content_id] is not None
                    else math.inf
                ),
                candidate.logical_content_id,
            ),
        )
        selected: list[str] = []
        scores: dict[str, float | int | None] = {}
        released = 0
        for candidate in ranked:
            next_use = next_uses[candidate.logical_content_id]
            scores[candidate.logical_content_id] = next_use
            selected.append(candidate.logical_content_id)
            released += candidate.logical_bytes
            if released >= context.required_free_bytes:
                break
        return VictimDecision(
            tuple(selected),
            candidate_scores=scores,
            reason="belady_farthest_next_use",
        )


class CurrentSAVERSnapshotPolicy(_BasePolicy):
    """Fail-closed adapter for a recorded native diagnostic decision trace.

    Production SAVER cannot be replayed from logical demand alone: its resident
    safety, backing state, protected/ref counts and scheduler clock are runtime
    state.  This adapter therefore accepts only an exact snapshot contract and
    rejects any mismatch instead of attempting to reconstruct that state.
    """

    policy_id = "current-saver-snapshot.v1"
    fail_closed = True

    def __init__(self, decisions: Sequence[Mapping[str, Any]]) -> None:
        del decisions
        raise ReplayError(
            "current SAVER adapter is intentionally unavailable until a normalized native "
            "reference snapshot includes resident/candidate, protected/ref, backing and "
            "GPU-completion state; decision rows alone are insufficient"
        )

    def select_victims(self, context: EvictionContext) -> VictimDecision:
        del context
        raise ReplayError(
            "current SAVER snapshot adapter requires a not-yet-frozen complete native snapshot"
        )


@dataclass(frozen=True)
class ReplayConfig:
    capacity_bytes: int
    mode: str = FULL_RESIDENT
    allow_oracle_policy: bool = False
    diagnostic: bool = False
    diagnostic_event_seq: int | None = None
    feedback_ledger: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.capacity_bytes, bool) or int(self.capacity_bytes) <= 0:
            raise ReplayError("capacity_bytes must be positive")
        if self.mode not in _LOGICAL_REPLAY_MODES:
            raise ReplayError(
                "rolling logical replay supports logical_full_resident or "
                "logical_production_bounded only"
            )
        if not isinstance(self.diagnostic, bool):
            raise ReplayError("diagnostic must be boolean")
        if not isinstance(self.feedback_ledger, bool):
            raise ReplayError("feedback_ledger must be boolean")
        if self.diagnostic_event_seq is not None and (
            isinstance(self.diagnostic_event_seq, bool)
            or not isinstance(self.diagnostic_event_seq, int)
            or self.diagnostic_event_seq < 0
            or not self.diagnostic
        ):
            raise ReplayError(
                "diagnostic_event_seq requires diagnostic mode and a "
                "nonnegative integer"
            )


@dataclass
class _ResidentBlock:
    logical_content_id: str
    logical_bytes: int
    token_count: int
    expected_group_indices: tuple[int, ...]
    last_access_event_seq: int
    access_count: int

    def as_candidate(self) -> ResidentCandidate:
        return ResidentCandidate(
            logical_content_id=self.logical_content_id,
            logical_bytes=self.logical_bytes,
            token_count=self.token_count,
            expected_group_indices=self.expected_group_indices,
            last_access_event_seq=self.last_access_event_seq,
            access_count=self.access_count,
        )


@dataclass(frozen=True)
class ReplayResult:
    decision_rows: tuple[dict[str, Any], ...]
    summary: Mapping[str, int | str]
    feedback_rows: tuple[dict[str, Any], ...] = ()
    feedback_summary: Mapping[str, int] | None = None


def decision_semantic_sha256(
    decision_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Hash deterministic decision semantics while excluding wall-clock cost."""
    validate_decision_trace(decision_rows)
    return sha256_json(
        [
            {
                key: value
                for key, value in row.items()
                if key not in {"decision_cpu_ns", "timing_ns"}
            }
            for row in decision_rows
        ]
    )


def _resident_hash(resident: "OrderedDict[str, _ResidentBlock]") -> str:
    return sha256_json(
        [
            {
                "logical_content_id": block.logical_content_id,
                "logical_bytes": block.logical_bytes,
                "last_access_event_seq": block.last_access_event_seq,
                "access_count": block.access_count,
            }
            for block in resident.values()
        ]
    )


def _minimum_victim_count(candidates: Sequence[_ResidentBlock], required_free_bytes: int) -> int:
    released = 0
    for index, candidate in enumerate(candidates, start=1):
        released += candidate.logical_bytes
        if released >= required_free_bytes:
            return index
    raise ReplayError("safe logical resident set cannot satisfy required capacity")


def _lru_fallback(candidates: Sequence[ResidentCandidate], required_free_bytes: int) -> tuple[str, ...]:
    selected: list[str] = []
    released = 0
    for candidate in candidates:
        selected.append(candidate.logical_content_id)
        released += candidate.logical_bytes
        if released >= required_free_bytes:
            return tuple(selected)
    raise ReplayError("LRU fallback cannot free required bytes")


def _validated_selection(
    decision: VictimDecision,
    candidates: Sequence[ResidentCandidate],
    required_free_bytes: int,
) -> tuple[tuple[str, ...], str | None]:
    candidate_by_id = {candidate.logical_content_id: candidate for candidate in candidates}
    selected = tuple(decision.logical_content_ids)
    valid = (
        bool(selected)
        and len(selected) == len(set(selected))
        and all(content_id in candidate_by_id for content_id in selected)
        and sum(candidate_by_id[content_id].logical_bytes for content_id in selected)
        >= required_free_bytes
    )
    if valid:
        return selected, None
    return _lru_fallback(candidates, required_free_bytes), "invalid_or_insufficient_policy_selection"


def reconstruct_eviction_context(
    resident: "OrderedDict[str, _ResidentBlock]",
    *,
    event: AccessEvent,
    required_free_bytes: int,
    capacity_bytes: int,
    replay_mode: str,
    decision_seq: int,
    allow_mixed_logical_bytes: bool = False,
) -> tuple[EvictionContext, list[_ResidentBlock]]:
    """Build the one canonical access-derived eviction context."""
    all_residents = list(resident.values())
    minimum_logical_victims = _minimum_victim_count(
        all_residents, required_free_bytes
    )
    group_count = len(event.expected_group_indices)
    row_bytes = event.logical_bytes // group_count
    if row_bytes * group_count != event.logical_bytes:
        raise ReplayError(
            "logical block bytes are not divisible by frozen KV-group count"
        )
    geometry_mismatch = any(
        len(block.expected_group_indices) != group_count
        or block.logical_bytes % group_count != 0
        or (
            not allow_mixed_logical_bytes
            and block.logical_bytes != row_bytes * group_count
        )
        for block in all_residents
    )
    if geometry_mismatch:
        raise ReplayError(
            "candidate-window replay requires one frozen complete KV-group geometry"
        )
    requested_physical_victims = (
        minimum_logical_victims * group_count
        if allow_mixed_logical_bytes
        else math.ceil(required_free_bytes / row_bytes)
    )
    if replay_mode == FULL_RESIDENT:
        window = all_residents
        truncated = False
        physical_candidate_limit = len(window) * group_count
        logical_candidate_limit = len(window)
        selection_rule = "all_safe_logical_residents"
    else:
        physical_candidate_limit = max(64, 4 * requested_physical_victims)
        logical_candidate_limit = physical_candidate_limit // group_count
        selection_rule = "max(64,4*n)_physical_then_complete_logical_groups"
        if logical_candidate_limit <= 0:
            raise ReplayError(
                "physical candidate window cannot contain one complete logical KV group"
            )
        window = all_residents[:logical_candidate_limit]
        truncated = len(all_residents) > len(window)
        if sum(block.logical_bytes for block in window) < required_free_bytes:
            raise ReplayError(
                "production physical-key candidate window cannot free required bytes; "
                "do not silently widen it in a fidelity replay"
            )
    candidates = tuple(block.as_candidate() for block in window)
    resident_bytes = sum(block.logical_bytes for block in all_residents)
    return (
        EvictionContext(
            decision_seq=decision_seq,
            event_seq=event.event_seq,
            required_free_bytes=required_free_bytes,
            capacity_bytes=capacity_bytes,
            replay_mode=replay_mode,
            resident_set_hash=_resident_hash(resident),
            candidates=candidates,
            candidate_window_truncated=truncated,
            pressure_snapshot=PressureSnapshot(
                cpu_pressure=resident_bytes / capacity_bytes,
                ssd_pressure=None,
                pending_ssd_jobs=None,
                pending_ssd_read_jobs=None,
                pending_ssd_write_jobs=None,
                pending_ssd_write_bytes=None,
                max_pending_ssd_write_jobs=None,
                max_pending_ssd_write_bytes=None,
                resident_bytes=resident_bytes,
                capacity_bytes=capacity_bytes,
                source="logical_resident_bytes_over_capacity_bytes",
                scope="decision_pre_insert_logical_resident",
            ),
            candidate_window_contract=CandidateWindowContract(
                candidate_window_unit="physical_key",
                physical_candidate_limit=physical_candidate_limit,
                logical_candidate_limit=logical_candidate_limit,
                kv_group_count=group_count,
                requested_physical_victims=requested_physical_victims,
                selection_rule=selection_rule,
            ),
        ),
        all_residents,
    )


def replay_access_stream(
    access_rows: Sequence[Mapping[str, Any]],
    *,
    policy: EvictionPolicy,
    config: ReplayConfig,
) -> ReplayResult:
    """Run one logical CPU replacement counterfactual.

    The replay intentionally has no concept of SSD, promotion source, payload,
    active refs, physical slots, request finish timing or asynchronous state.
    Runtime-fidelity validation belongs to ``CurrentSAVERSnapshotPolicy`` and
    physical reconciliation, not to this counterfactual.
    """
    if policy.is_oracle_policy and not config.allow_oracle_policy:
        raise ReplayError("oracle policies require allow_oracle_policy=True")
    if policy.policy_id == PACE_POLICY_ID:
        policy_config = getattr(policy, "policy_config", {})
        if (
            bool(policy_config.get("diagnostic_candidate_table", False))
            is not config.diagnostic
        ):
            raise ReplayError(
                "Ghost-PACE diagnostic policy/config wiring is inconsistent"
            )
        if policy_config.get("diagnostic_event_seq") != (
            config.diagnostic_event_seq
        ):
            raise ReplayError(
                "Ghost-PACE diagnostic event policy/config wiring is inconsistent"
            )
        if policy_config.get("feedback_ledger") is not config.feedback_ledger:
            raise ReplayError(
                "Ghost-PACE feedback ledger policy/config wiring is inconsistent"
            )
    elif config.feedback_ledger:
        raise ReplayError("feedback_ledger is supported only by Ghost-PACE")
    events = [AccessEvent.from_row(row) for row in access_rows]
    for expected, event in enumerate(events):
        if event.event_seq != expected:
            raise ReplayError("access event_seq must be contiguous from zero")
        if event.logical_bytes > config.capacity_bytes:
            raise ReplayError(
                f"event {event.event_seq} logical block exceeds CPU replay capacity"
            )
    resident: OrderedDict[str, _ResidentBlock] = OrderedDict()
    used_bytes = 0
    decision_rows: list[dict[str, Any]] = []
    feedback_rows: list[dict[str, Any]] = []
    hits = 0
    misses = 0
    hit_tokens = 0
    miss_tokens = 0
    evicted_bytes = 0
    decision_seq = 0
    diagnostic_target_seen = False
    prefix_break_tracker = PrefixBreakOutcomeTracker()
    current_prefix_request_id: str | None = None
    current_prefix_generation = -1
    retired_prefix_request_ids: set[str] = set()

    def drain_feedback_row() -> None:
        if not config.feedback_ledger:
            return
        drain = getattr(policy, "drain_feedback_row", None)
        if not callable(drain):
            raise ReplayError(
                "feedback ledger policy does not provide a drain method"
            )
        row = drain()
        if row is not None:
            feedback_rows.append(dict(row))

    def completed_prefix_break_class(event: AccessEvent, *, missed: bool) -> str:
        if event.token_start % event.token_count:
            return PACE_PREFIX_BREAK_UNKNOWN
        outcome = PACE_PREFIX_BREAK_UNKNOWN
        closed = False
        for group_index, _physical_group in enumerate(
            event.expected_group_indices
        ):
            closed, outcome = prefix_break_tracker.observe_group_result(
                event.request_id,
                event.logical_content_id,
                generation=current_prefix_generation,
                logical_position=event.token_start // event.token_count,
                group_index=group_index,
                expected_groups=len(event.expected_group_indices),
                missed=missed,
            )
        if not closed:
            return PACE_PREFIX_BREAK_UNKNOWN
        return outcome

    def finish_policy_chain(
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        hook = getattr(policy, "finish_chain", None)
        if hook is None:
            return
        if not callable(hook):
            raise ReplayError("policy finish_chain hook is not callable")
        hook(
            generation,
            event_seq=event_seq,
            commit_allowed=commit_allowed,
        )

    for event in events:
        if event.request_id != current_prefix_request_id:
            if event.request_id in retired_prefix_request_ids:
                raise ReplayError(
                    "prefix-break request rows must remain contiguous"
                )
            if current_prefix_request_id is not None:
                finish_result = prefix_break_tracker.finish(
                    current_prefix_request_id,
                    generation=current_prefix_generation,
                )
                finish_policy_chain(
                    current_prefix_generation,
                    event_seq=max(0, event.event_seq - 1),
                    commit_allowed=finish_result.commit,
                )
                for aborted_generation, _reason in (
                    prefix_break_tracker.drain_aborted_generations()
                ):
                    if aborted_generation != current_prefix_generation:
                        finish_policy_chain(
                            aborted_generation,
                            event_seq=max(0, event.event_seq - 1),
                            commit_allowed=False,
                        )
                retired_prefix_request_ids.add(current_prefix_request_id)
            current_prefix_request_id = event.request_id
            current_prefix_generation = prefix_break_tracker.start(
                event.request_id
            )
        existing = resident.get(event.logical_content_id)
        if existing is not None:
            if (
                existing.logical_bytes != event.logical_bytes
                or existing.expected_group_indices != event.expected_group_indices
                or existing.token_count != event.token_count
            ):
                raise ReplayError("one logical_content_id changes complete-group geometry")
            existing.last_access_event_seq = event.event_seq
            existing.access_count += 1
            resident.move_to_end(event.logical_content_id)
            hits += 1
            hit_tokens += event.token_count
            policy.on_access(
                event.policy_visible(
                    chain_generation=current_prefix_generation
                )
            )
            completed_prefix_break_class(
                event,
                missed=False,
            )
            completed_result = prefix_break_tracker.consume_result(
                event.request_id,
                event.logical_content_id,
                generation=current_prefix_generation,
            )
            policy.on_feedback(
                ReplayFeedback(
                    event.event_seq,
                    "hit",
                    True,
                    (event.logical_content_id,),
                    outcome="logical_hit",
                    scope="logical_replay",
                    prefix_break_recall=(
                        completed_result.prefix_break_recall
                    ),
                    access_role=completed_result.access_role,
                )
            )
            drain_feedback_row()
            continue

        misses += 1
        miss_tokens += event.token_count
        policy.on_access(
            event.policy_visible(chain_generation=current_prefix_generation)
        )
        completed_prefix_break_class(event, missed=True)
        required_free_bytes = max(0, used_bytes + event.logical_bytes - config.capacity_bytes)
        if required_free_bytes:
            decision_total_started_ns = time.perf_counter_ns()
            context_started_ns = time.perf_counter_ns()
            context, all_residents = reconstruct_eviction_context(
                resident,
                event=event,
                required_free_bytes=required_free_bytes,
                capacity_bytes=config.capacity_bytes,
                replay_mode=config.mode,
                decision_seq=decision_seq,
            )
            context_build_wall_ns = time.perf_counter_ns() - context_started_ns
            candidates = context.candidates
            truncated = context.candidate_window_truncated
            select_started_ns = time.perf_counter_ns()
            try:
                policy_decision = policy.select_victims(context)
                if not isinstance(policy_decision, VictimDecision):
                    raise ReplayError("policy did not return VictimDecision")
                selected, fallback_reason = _validated_selection(
                    policy_decision, candidates, required_free_bytes
                )
            except Exception as exc:
                if bool(getattr(policy, "fail_closed", False)):
                    raise ReplayError(
                        f"fail-closed policy adapter cannot reproduce decision {decision_seq}: "
                        f"{type(exc).__name__}"
                    ) from exc
                selected = _lru_fallback(candidates, required_free_bytes)
                fallback_reason = f"policy_error:{type(exc).__name__}"
                policy_decision = VictimDecision((), reason="")
            decision_cpu_ns = time.perf_counter_ns() - select_started_ns
            apply_started_ns = time.perf_counter_ns()
            for content_id in selected:
                block = resident.pop(content_id)
                used_bytes -= block.logical_bytes
                evicted_bytes += block.logical_bytes
            apply_wall_ns = time.perf_counter_ns() - apply_started_ns
            eviction_feedback_started_ns = time.perf_counter_ns()
            policy.on_feedback(
                ReplayFeedback(
                    event.event_seq,
                    "evict",
                    True,
                    selected,
                    fallback_reason=fallback_reason,
                    outcome="logical_applied",
                    scope="logical_replay",
                )
            )
            drain_feedback_row()
            eviction_feedback_wall_ns = (
                time.perf_counter_ns() - eviction_feedback_started_ns
            )
            decision_total_wall_ns = (
                time.perf_counter_ns() - decision_total_started_ns
            )
            row = {
                "schema_version": DECISION_TRACE_SCHEMA_VERSION,
                "decision_seq": decision_seq,
                "event_seq": event.event_seq,
                "policy_id": str(policy.policy_id),
                "replay_mode": config.mode,
                "required_free_bytes": required_free_bytes,
                "resident_set_hash": context.resident_set_hash,
                "eligible_candidate_count": len(all_residents),
                "candidate_window_ids": [candidate.logical_content_id for candidate in candidates],
                "candidate_rows": [
                    {
                        "logical_content_id": candidate.logical_content_id,
                        "logical_bytes": candidate.logical_bytes,
                        "token_count": candidate.token_count,
                        "expected_group_indices": list(
                            candidate.expected_group_indices
                        ),
                        "last_access_event_seq": candidate.last_access_event_seq,
                        "access_count": candidate.access_count,
                    }
                    for candidate in candidates
                ],
                "candidate_window_hash": sha256_json(
                    [candidate.logical_content_id for candidate in candidates]
                ),
                "candidate_window_truncated": truncated,
                "pressure_snapshot": context.pressure_snapshot.as_row(),
                "candidate_window_contract": (
                    context.candidate_window_contract.as_row()
                ),
                "selected_logical_ids": list(selected),
                "candidate_scores": {
                    str(key): value
                    for key, value in dict(policy_decision.candidate_scores).items()
                    if key in {candidate.logical_content_id for candidate in candidates}
                },
                "reason": str(policy_decision.reason),
                "fallback_reason": fallback_reason,
                "policy_state_digest": (
                    sha256_json(
                        {
                            "policy_state_digest": (
                                policy_decision.policy_state_digest
                            ),
                            "prefix_break_tracker": (
                                prefix_break_tracker.snapshot()
                            ),
                        }
                    )
                    if policy.policy_id == PACE_POLICY_ID
                    else policy_decision.policy_state_digest
                ),
                "decision_cpu_ns": decision_cpu_ns,
                "timing_ns": {
                    "context_build_wall_ns": context_build_wall_ns,
                    "select_wall_ns": decision_cpu_ns,
                    "apply_wall_ns": apply_wall_ns,
                    "eviction_feedback_wall_ns": eviction_feedback_wall_ns,
                    "decision_total_wall_ns": decision_total_wall_ns,
                },
            }
            if config.diagnostic:
                candidate_table = policy_decision.candidate_table
                target_decision = (
                    config.diagnostic_event_seq is None
                    or event.event_seq == config.diagnostic_event_seq
                )
                if policy.policy_id == PACE_POLICY_ID:
                    if target_decision and (
                        candidate_table is None
                        or len(candidate_table) != len(candidates)
                    ):
                        raise ReplayError(
                            "Ghost-PACE diagnostic candidate table is incomplete"
                        )
                    if not target_decision and candidate_table is not None:
                        raise ReplayError(
                            "Ghost-PACE emitted an untargeted candidate table"
                        )
                if candidate_table is not None:
                    diagnostic_target_seen = True
                    row["candidate_table"] = [
                        dict(table_row) for table_row in candidate_table
                    ]
                    row["last_applied_prefix_break_feedback"] = (
                        None
                        if policy_decision.last_applied_prefix_break_feedback
                        is None
                        else dict(
                            policy_decision.last_applied_prefix_break_feedback
                        )
                    )
            decision_rows.append(row)
            decision_seq += 1
        resident[event.logical_content_id] = _ResidentBlock(
            logical_content_id=event.logical_content_id,
            logical_bytes=event.logical_bytes,
            token_count=event.token_count,
            expected_group_indices=event.expected_group_indices,
            last_access_event_seq=event.event_seq,
            access_count=1,
        )
        used_bytes += event.logical_bytes
        completed_result = prefix_break_tracker.consume_result(
            event.request_id,
            event.logical_content_id,
            generation=current_prefix_generation,
        )
        policy.on_feedback(
            ReplayFeedback(
                event.event_seq,
                "miss_insert",
                True,
                (event.logical_content_id,),
                outcome="logical_inserted",
                scope="logical_replay",
                prefix_break_recall=completed_result.prefix_break_recall,
                access_role=completed_result.access_role,
            )
        )
        drain_feedback_row()
    if current_prefix_request_id is not None:
        finish_result = prefix_break_tracker.finish(
            current_prefix_request_id,
            generation=current_prefix_generation,
        )
        finish_policy_chain(
            current_prefix_generation,
            event_seq=events[-1].event_seq,
            commit_allowed=finish_result.commit,
        )
        for aborted_generation, _reason in (
            prefix_break_tracker.drain_aborted_generations()
        ):
            if aborted_generation != current_prefix_generation:
                finish_policy_chain(
                    aborted_generation,
                    event_seq=events[-1].event_seq,
                    commit_allowed=False,
                )
    if (
        policy.policy_id == PACE_POLICY_ID
        and config.diagnostic
        and config.diagnostic_event_seq is not None
        and not diagnostic_target_seen
    ):
        raise ReplayError(
            "Ghost-PACE diagnostic target did not produce an eviction decision"
        )
    validate_decision_trace(decision_rows)
    semantic_sha256 = decision_semantic_sha256(decision_rows)
    feedback_summary: Mapping[str, int] | None = None
    if config.feedback_ledger:
        build_feedback_summary = getattr(policy, "feedback_summary", None)
        if not callable(build_feedback_summary):
            raise ReplayError(
                "feedback ledger policy does not provide summary closure"
            )
        feedback_summary = dict(build_feedback_summary())
        validate_pace_feedback_ledger(feedback_rows, feedback_summary)
    return ReplayResult(
        decision_rows=tuple(decision_rows),
        summary={
            "policy_id": str(policy.policy_id),
            "replay_mode": config.mode,
            "event_count": len(events),
            "logical_hits": hits,
            "logical_misses": misses,
            "hit_tokens": hit_tokens,
            "miss_tokens": miss_tokens,
            "decision_count": len(decision_rows),
            "decision_semantic_sha256": semantic_sha256,
            "evicted_bytes": evicted_bytes,
            "final_resident_bytes": used_bytes,
        },
        feedback_rows=tuple(feedback_rows),
        feedback_summary=feedback_summary,
    )


def replay_reference_snapshot(
    access_rows: Sequence[Mapping[str, Any]],
    *,
    recorded_decisions: Sequence[Mapping[str, Any]],
    capacity_bytes: int,
) -> ReplayResult:
    """Reject unsafe current-SAVER reconstruction from logical demand alone."""
    del access_rows, recorded_decisions, capacity_bytes
    raise ReplayError(
        "current SAVER reference replay requires native resident/candidate, protected/ref, "
        "backing and GPU-completion snapshots; logical access replay intentionally fails closed"
    )
