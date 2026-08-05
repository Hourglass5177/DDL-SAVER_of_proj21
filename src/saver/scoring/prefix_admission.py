"""Pure bounded core for analysis-only adaptive prefix admission.

The core sees only the incoming logical block, an oldest-first LRU window, and
causal pressure.  Request-local outcomes are staged by opaque generation and
cannot affect frequency or action weights until the request closes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


PREFIX_ADMISSION_POLICY_ID = "ghost-adaptive-prefix-admission.v1"
PREFIX_ADMISSION_CONTRACT = (
    "dual-ghost-negative-entropy-multiplicative-prefix-admission.v1"
)
PREFIX_ADMISSION_ACTIONS = ("admit", "reject")
PREFIX_ADMISSION_WINDOW = 64
PREFIX_ADMISSION_RESIDENT_CAP = 455
PREFIX_ADMISSION_EVICTION_GHOST_CAP = 512
PREFIX_ADMISSION_REJECTION_GHOST_CAP = 512
PREFIX_ADMISSION_RECENT_CAP = 4096
PREFIX_ADMISSION_PENDING_CAP = 2048
PREFIX_ADMISSION_WARMUP = 128
PREFIX_ADMISSION_LOW_PRESSURE = 0.20
PREFIX_ADMISSION_MIN_EVIDENCE = 2
PREFIX_ADMISSION_FIXED_SHARE = 1.0 / 128.0

_PREFIX_HIT = "prefix_hit"
_SCATTER_HIT = "scatter_hit"
_UNKNOWN = "unknown"
_BREAK_TRUE = "true"
_BREAK_FALSE = "false"
_BREAK_UNKNOWN = "unknown"


@dataclass(frozen=True)
class AdmissionCandidate:
    content_id: str
    logical_bytes: int
    last_access_event_seq: int
    access_count: int


@dataclass(frozen=True)
class AdmissionPlan:
    plan_id: int
    event_seq: int
    incoming: AdmissionCandidate
    capacity_conflict: bool
    required_free_bytes: int
    candidate_ids: tuple[str, ...]
    victim_id: str | None
    action: str
    reason: str
    effective_pressure: float
    incoming_frequency: int
    victim_frequency: int
    action_scores: tuple[float, float]


@dataclass(frozen=True)
class _Resident:
    logical_bytes: int


@dataclass(frozen=True)
class _Ghost:
    content_id: str
    action: str
    action_event_seq: int
    plan_id: int


@dataclass(frozen=True)
class _Observation:
    content_id: str
    event_seq: int
    access_role: str
    prefix_break_recall: str
    missed: bool


class _GhostStore:
    """Bounded Ghost store with constant-time content lookup.

    At most two origins are retained for one content: the action controlling
    the current access and a same-event action controlling a future access.
    Older origins are exactly censored when superseded.
    """

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self._by_plan: OrderedDict[int, _Ghost] = OrderedDict()
        self._by_content: dict[str, deque[int]] = {}

    def __len__(self) -> int:
        return len(self._by_plan)

    def _remove(self, plan_id: int) -> _Ghost:
        ghost = self._by_plan.pop(plan_id)
        plans = self._by_content[ghost.content_id]
        plans.remove(plan_id)
        if not plans:
            del self._by_content[ghost.content_id]
        return ghost

    def publish(self, ghost: _Ghost) -> tuple[int, ...]:
        plans = self._by_content.setdefault(ghost.content_id, deque())
        censored: list[int] = []
        while len(plans) >= 2:
            censored.append(self._remove(plans[0]).plan_id)
            plans = self._by_content.setdefault(ghost.content_id, deque())
        self._by_plan[ghost.plan_id] = ghost
        plans.append(ghost.plan_id)
        while len(self._by_plan) > self.cap:
            oldest_plan_id = next(iter(self._by_plan))
            censored.append(self._remove(oldest_plan_id).plan_id)
        return tuple(censored)

    def consume_prior(
        self,
        content_id: str,
        *,
        event_seq: int,
    ) -> tuple[_Ghost | None, int]:
        plans = self._by_content.get(content_id)
        if plans is None:
            return None, 0
        prior = tuple(
            plan_id
            for plan_id in plans
            if self._by_plan[plan_id].action_event_seq < event_seq
        )
        if not prior:
            return None, 0
        selected = max(
            (self._by_plan[plan_id] for plan_id in prior),
            key=lambda ghost: (ghost.action_event_seq, ghost.plan_id),
        )
        for plan_id in prior:
            self._remove(plan_id)
        return selected, len(prior) - 1


class AdaptivePrefixAdmission:
    """Two-action admission learner with exact, bounded Ghost responsibility."""

    policy_id = PREFIX_ADMISSION_POLICY_ID
    scoring_contract = PREFIX_ADMISSION_CONTRACT
    analysis_only = True

    def __init__(
        self,
        *,
        resident_cap: int = PREFIX_ADMISSION_RESIDENT_CAP,
        eviction_ghost_cap: int = PREFIX_ADMISSION_EVICTION_GHOST_CAP,
        rejection_ghost_cap: int = PREFIX_ADMISSION_REJECTION_GHOST_CAP,
        recent_cap: int = PREFIX_ADMISSION_RECENT_CAP,
        pending_cap: int = PREFIX_ADMISSION_PENDING_CAP,
        warmup: int = PREFIX_ADMISSION_WARMUP,
        low_pressure: float = PREFIX_ADMISSION_LOW_PRESSURE,
        min_evidence: int = PREFIX_ADMISSION_MIN_EVIDENCE,
    ) -> None:
        bounds = (
            (resident_cap, PREFIX_ADMISSION_RESIDENT_CAP, "resident"),
            (
                eviction_ghost_cap,
                PREFIX_ADMISSION_EVICTION_GHOST_CAP,
                "eviction Ghost",
            ),
            (
                rejection_ghost_cap,
                PREFIX_ADMISSION_REJECTION_GHOST_CAP,
                "rejection Ghost",
            ),
            (recent_cap, PREFIX_ADMISSION_RECENT_CAP, "recent history"),
            (pending_cap, PREFIX_ADMISSION_PENDING_CAP, "pending"),
        )
        for value, maximum, label in bounds:
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"prefix admission {label} cap is invalid")
        if type(warmup) is not int or warmup < 0:
            raise ValueError("prefix admission warmup is invalid")
        if not math.isfinite(low_pressure) or not 0.0 <= low_pressure <= 1.0:
            raise ValueError("prefix admission low-pressure threshold is invalid")
        if type(min_evidence) is not int or min_evidence < 1:
            raise ValueError("prefix admission minimum evidence is invalid")

        self.resident_cap = resident_cap
        self.eviction_ghost_cap = eviction_ghost_cap
        self.rejection_ghost_cap = rejection_ghost_cap
        self.recent_cap = recent_cap
        self.pending_cap = pending_cap
        self.warmup = warmup
        self.low_pressure = float(low_pressure)
        self.min_evidence = min_evidence

        self._resident: OrderedDict[str, _Resident] = OrderedDict()
        self._eviction_ghosts = _GhostStore(self.eviction_ghost_cap)
        self._rejection_ghosts = _GhostStore(self.rejection_ghost_cap)
        self._recent: deque[str] = deque()
        self._recent_counts: Counter[str] = Counter()
        self._pending_observations: OrderedDict[int, list[_Observation]] = (
            OrderedDict()
        )
        self._pending_observation_count = 0
        self._pending_plan: AdmissionPlan | None = None
        self._next_plan_id = 1
        self._last_seen_event_seq = -1
        self._last_committed_event_seq = -1

        self._action_weights = [0.5, 0.5]
        self._fast_miss_pressure = 0.0
        self._slow_miss_pressure = 0.0
        self._pressure_updates = 0

        self.action_weight_updates = 0
        self.eviction_ghost_feedback = 0
        self.rejection_ghost_feedback = 0
        self.neutral_ghost_recalls = 0
        self.censored_ghosts = 0
        self.recent_observations = 0
        self.prefix_observations = 0
        self.scatter_observations = 0
        self.unknown_observations = 0

        initial = {
            "policy_id": self.policy_id,
            "scoring_contract": self.scoring_contract,
            "actions": list(PREFIX_ADMISSION_ACTIONS),
            "resident_cap": self.resident_cap,
            "eviction_ghost_cap": self.eviction_ghost_cap,
            "rejection_ghost_cap": self.rejection_ghost_cap,
            "recent_cap": self.recent_cap,
            "pending_cap": self.pending_cap,
            "warmup": self.warmup,
            "low_pressure": self.low_pressure,
            "min_evidence": self.min_evidence,
        }
        self._state_version = 0
        self._state_digest = self._digest(initial)

    @staticmethod
    def _digest(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    def _record_mutation(self, kind: str, payload: Mapping[str, Any]) -> None:
        self._state_version += 1
        self._state_digest = self._digest(
            {
                "previous": self._state_digest,
                "version": self._state_version,
                "kind": kind,
                "payload": dict(payload),
            }
        )

    @staticmethod
    def _validate_candidate(candidate: AdmissionCandidate, event_seq: int) -> None:
        if (
            not isinstance(candidate.content_id, str)
            or not candidate.content_id
            or type(candidate.logical_bytes) is not int
            or candidate.logical_bytes <= 0
            or type(candidate.last_access_event_seq) is not int
            or candidate.last_access_event_seq < 0
            or candidate.last_access_event_seq > event_seq
            or type(candidate.access_count) is not int
            or candidate.access_count <= 0
        ):
            raise ValueError("prefix admission candidate is invalid")

    def _effective_pressure(self, cpu_pressure: float) -> float:
        if not math.isfinite(cpu_pressure) or not 0.0 <= cpu_pressure <= 1.0:
            raise ValueError("prefix admission CPU pressure must be finite in [0,1]")
        miss_pressure = (
            0.75 * self._fast_miss_pressure
            + 0.25 * self._slow_miss_pressure
        )
        return min(1.0, max(0.0, 0.15 * cpu_pressure + 0.85 * miss_pressure))

    def plan_admission(
        self,
        incoming: AdmissionCandidate,
        candidates: Sequence[AdmissionCandidate],
        *,
        event_seq: int,
        capacity_conflict: bool,
        required_free_bytes: int,
        cpu_pressure: float,
    ) -> AdmissionPlan:
        """Open one read-only O(window) admission plan."""
        if self._pending_plan is not None:
            raise ValueError("prefix admission has an unclosed plan")
        if type(event_seq) is not int or event_seq < 0:
            raise ValueError("prefix admission event sequence is invalid")
        if not isinstance(capacity_conflict, bool):
            raise ValueError("prefix admission conflict flag must be boolean")
        if type(required_free_bytes) is not int or required_free_bytes < 0:
            raise ValueError("prefix admission required bytes are invalid")
        self._validate_candidate(incoming, event_seq)
        if incoming.content_id in self._resident:
            raise ValueError("prefix admission incoming block is already resident")
        if len(candidates) > PREFIX_ADMISSION_WINDOW:
            raise ValueError("prefix admission candidates exceed the 64-block window")
        candidate_ids: list[str] = []
        for candidate in candidates:
            self._validate_candidate(candidate, event_seq)
            if candidate.content_id not in self._resident:
                raise ValueError("prefix admission candidate is not resident")
            if self._resident[candidate.content_id].logical_bytes != candidate.logical_bytes:
                raise ValueError("prefix admission candidate geometry differs")
            candidate_ids.append(candidate.content_id)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("prefix admission candidate identities must be unique")
        if capacity_conflict:
            if required_free_bytes <= 0 or not candidates:
                raise ValueError("prefix admission conflict lacks an LRU victim")
            if candidates[0].logical_bytes < required_free_bytes:
                raise ValueError(
                    "prefix admission requires more than the deterministic LRU victim"
                )
        elif required_free_bytes != 0:
            raise ValueError("prefix admission no-conflict plan requires zero free bytes")

        effective_pressure = self._effective_pressure(cpu_pressure)
        victim_id = candidates[0].content_id if capacity_conflict else None
        incoming_frequency = self._recent_counts[incoming.content_id]
        victim_frequency = (
            0 if victim_id is None else self._recent_counts[victim_id]
        )
        action_scores = (
            self._action_weights[0] * (incoming_frequency + 1.0),
            self._action_weights[1] * (victim_frequency + 1.0),
        )

        if not capacity_conflict:
            action, reason = "admit", "no_capacity_conflict_admit"
        elif effective_pressure <= self.low_pressure:
            action, reason = "admit", "low_pressure_admit_lru"
        elif self.recent_observations < self.warmup:
            action, reason = "admit", "frequency_warmup_admit_lru"
        elif incoming_frequency + victim_frequency < self.min_evidence:
            action, reason = "admit", "insufficient_frequency_admit_lru"
        elif incoming_frequency == victim_frequency:
            action, reason = "admit", "frequency_tie_admit_lru"
        elif action_scores[1] > action_scores[0]:
            action, reason = "reject", "adaptive_reject_keep_lru_victim"
        else:
            action, reason = "admit", "adaptive_admit_evict_lru_victim"

        plan = AdmissionPlan(
            plan_id=self._next_plan_id,
            event_seq=event_seq,
            incoming=incoming,
            capacity_conflict=capacity_conflict,
            required_free_bytes=required_free_bytes,
            candidate_ids=tuple(candidate_ids),
            victim_id=victim_id,
            action=action,
            reason=reason,
            effective_pressure=effective_pressure,
            incoming_frequency=incoming_frequency,
            victim_frequency=victim_frequency,
            action_scores=action_scores,
        )
        self._next_plan_id += 1
        self._pending_plan = plan
        self._record_mutation(
            "admission_plan_opened",
            {
                "plan_id": plan.plan_id,
                "event_seq": event_seq,
                "incoming": incoming.content_id,
                "candidate_ids": candidate_ids,
                "action": action,
                "reason": reason,
                "incoming_frequency": incoming_frequency,
                "victim_frequency": victim_frequency,
                "action_scores": list(action_scores),
            },
        )
        return plan

    def _publish_ghost(
        self,
        ghosts: _GhostStore,
        ghost: _Ghost,
    ) -> tuple[int, ...]:
        censored = ghosts.publish(ghost)
        self.censored_ghosts += len(censored)
        return censored

    def commit_admission(
        self,
        plan: AdmissionPlan,
        *,
        action: str,
        evicted_ids: Sequence[str],
        inserted: bool,
        success: bool,
    ) -> None:
        """Commit exact logical application before publishing action Ghost state."""
        if self._pending_plan is None or self._pending_plan != plan:
            raise ValueError("prefix admission plan is unknown, stale, or consumed")
        self._pending_plan = None
        if not isinstance(success, bool) or not isinstance(inserted, bool):
            raise ValueError("prefix admission terminal flags must be boolean")
        if not success:
            self._record_mutation(
                "admission_plan_closed",
                {"plan_id": plan.plan_id, "success": False},
            )
            return
        if action not in PREFIX_ADMISSION_ACTIONS or action != plan.action:
            raise ValueError("prefix admission applied action differs from plan")
        evicted = tuple(evicted_ids)
        expected_evicted = (
            (plan.victim_id,)
            if plan.capacity_conflict and action == "admit"
            else ()
        )
        expected_inserted = action == "admit"
        if evicted != expected_evicted or inserted is not expected_inserted:
            raise ValueError("prefix admission terminal application is inexact")
        if inserted and (
            len(self._resident) - len(evicted) + 1 > self.resident_cap
        ):
            raise ValueError("prefix admission resident cap would be exceeded")

        censored_plan_ids: tuple[int, ...] = ()
        if evicted:
            victim_id = evicted[0]
            victim = self._resident.pop(victim_id, None)
            if victim is None:
                raise ValueError("prefix admission victim is no longer resident")
            censored_plan_ids = self._publish_ghost(
                self._eviction_ghosts,
                _Ghost(victim_id, "admit", plan.event_seq, plan.plan_id),
            )
        if inserted:
            self._resident[plan.incoming.content_id] = _Resident(
                plan.incoming.logical_bytes
            )
        else:
            censored_plan_ids = self._publish_ghost(
                self._rejection_ghosts,
                _Ghost(
                    plan.incoming.content_id,
                    "reject",
                    plan.event_seq,
                    plan.plan_id,
                ),
            )
        self._record_mutation(
            "admission_plan_closed",
            {
                "plan_id": plan.plan_id,
                "success": True,
                "action": action,
                "evicted_ids": list(evicted),
                "inserted": inserted,
                "censored_ghost_plan_ids": list(censored_plan_ids),
            },
        )

    def commit_hit(self, content_id: str, *, event_seq: int) -> None:
        if not isinstance(content_id, str) or not content_id:
            raise ValueError("prefix admission hit identity is invalid")
        if type(event_seq) is not int or event_seq < 0:
            raise ValueError("prefix admission hit event sequence is invalid")
        if content_id not in self._resident:
            raise ValueError("prefix admission hit is not resident")
        self._resident.move_to_end(content_id)
        self._record_mutation(
            "resident_hit_committed",
            {"content_id": content_id, "event_seq": event_seq},
        )

    def stage_completed_access(
        self,
        generation: int,
        *,
        content_id: str,
        event_seq: int,
        access_role: str,
        prefix_break_recall: str,
        missed: bool,
    ) -> None:
        """Stage causal feedback without changing frequency, pressure, or weights."""
        if type(generation) is not int or generation <= 0:
            raise ValueError("prefix admission generation must be positive")
        if not isinstance(content_id, str) or not content_id:
            raise ValueError("prefix admission observation identity is invalid")
        if type(event_seq) is not int or event_seq < 0:
            raise ValueError("prefix admission observation event is invalid")
        if access_role not in {_PREFIX_HIT, _SCATTER_HIT, _UNKNOWN}:
            raise ValueError("prefix admission access role is invalid")
        if prefix_break_recall not in {
            _BREAK_TRUE,
            _BREAK_FALSE,
            _BREAK_UNKNOWN,
        }:
            raise ValueError("prefix admission prefix-break class is invalid")
        if not isinstance(missed, bool):
            raise ValueError("prefix admission miss flag must be boolean")
        if event_seq <= self._last_seen_event_seq:
            raise ValueError("prefix admission observations are non-monotonic")
        if self._pending_observation_count >= self.pending_cap:
            raise ValueError("prefix admission pending cap is exhausted")
        observations = self._pending_observations.setdefault(generation, [])
        observations.append(
            _Observation(
                content_id,
                event_seq,
                access_role,
                prefix_break_recall,
                missed,
            )
        )
        self._pending_observation_count += 1
        self._last_seen_event_seq = event_seq
        self._record_mutation(
            "completed_access_staged",
            {
                "generation": generation,
                "content_id": content_id,
                "event_seq": event_seq,
                "access_role": access_role,
                "prefix_break_recall": prefix_break_recall,
                "missed": missed,
            },
        )

    def _remove_prior_ghosts(self, observation: _Observation) -> _Ghost | None:
        eviction, eviction_censored = self._eviction_ghosts.consume_prior(
            observation.content_id,
            event_seq=observation.event_seq,
        )
        rejection, rejection_censored = self._rejection_ghosts.consume_prior(
            observation.content_id,
            event_seq=observation.event_seq,
        )
        matches = tuple(
            ghost for ghost in (eviction, rejection) if ghost is not None
        )
        self.censored_ghosts += eviction_censored + rejection_censored
        if not matches:
            return None
        selected = max(
            matches,
            key=lambda ghost: (ghost.action_event_seq, ghost.plan_id),
        )
        if len(matches) > 1:
            self.censored_ghosts += len(matches) - 1
        return selected

    def _update_action_weights(self, action: str) -> None:
        action_index = PREFIX_ADMISSION_ACTIONS.index(action)
        self.action_weight_updates += 1
        eta = min(
            0.5,
            math.sqrt(
                2.0 * math.log(len(PREFIX_ADMISSION_ACTIONS))
                / self.action_weight_updates
            ),
        )
        raw = list(self._action_weights)
        raw[action_index] *= math.exp(-eta)
        total = sum(raw)
        normalized = [value / total for value in raw]
        floor = PREFIX_ADMISSION_FIXED_SHARE / len(normalized)
        self._action_weights = [
            (1.0 - PREFIX_ADMISSION_FIXED_SHARE) * value + floor
            for value in normalized
        ]

    def _append_recent(self, content_id: str) -> None:
        if len(self._recent) >= self.recent_cap:
            old = self._recent.popleft()
            self._recent_counts[old] -= 1
            if self._recent_counts[old] <= 0:
                del self._recent_counts[old]
        self._recent.append(content_id)
        self._recent_counts[content_id] += 1
        self.recent_observations += 1

    def _apply_observation(self, observation: _Observation) -> None:
        ghost = self._remove_prior_ghosts(observation)
        if ghost is not None:
            if observation.prefix_break_recall == _BREAK_TRUE:
                self._update_action_weights(ghost.action)
                if ghost.action == "admit":
                    self.eviction_ghost_feedback += 1
                else:
                    self.rejection_ghost_feedback += 1
            else:
                self.neutral_ghost_recalls += 1

        if (
            observation.access_role == _PREFIX_HIT
            or observation.prefix_break_recall == _BREAK_TRUE
        ):
            self._append_recent(observation.content_id)
            self.prefix_observations += 1
        elif observation.access_role == _SCATTER_HIT:
            self.scatter_observations += 1
        else:
            self.unknown_observations += 1

        target = 1.0 if observation.missed else 0.0
        self._fast_miss_pressure += (target - self._fast_miss_pressure) / 16.0
        self._slow_miss_pressure += (target - self._slow_miss_pressure) / 256.0
        self._pressure_updates += 1

    def finish_chain(
        self,
        generation: int,
        *,
        event_seq: int,
        commit_allowed: bool,
    ) -> None:
        """Atomically publish one request's staged causal observations."""
        if type(generation) is not int or generation <= 0:
            raise ValueError("prefix admission generation must be positive")
        if not isinstance(commit_allowed, bool):
            raise ValueError("prefix admission commit flag must be boolean")
        observations = self._pending_observations.get(generation)
        if observations is None:
            raise ValueError("prefix admission chain is unknown or already closed")
        if type(event_seq) is not int or event_seq < observations[-1].event_seq:
            raise ValueError("prefix admission chain close precedes feedback")
        previous = self._last_committed_event_seq
        if commit_allowed:
            for observation in observations:
                if observation.event_seq <= previous:
                    raise ValueError("prefix admission committed feedback is non-monotonic")
                previous = observation.event_seq

        self._pending_observations.pop(generation)
        self._pending_observation_count -= len(observations)
        if commit_allowed:
            for observation in observations:
                self._apply_observation(observation)
            self._last_committed_event_seq = observations[-1].event_seq
        self._record_mutation(
            "chain_closed",
            {
                "generation": generation,
                "event_seq": event_seq,
                "commit_allowed": commit_allowed,
                "observation_count": len(observations),
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "scoring_contract": self.scoring_contract,
            "analysis_only": self.analysis_only,
            "actions": list(PREFIX_ADMISSION_ACTIONS),
            "action_weights": list(self._action_weights),
            "action_weight_updates": self.action_weight_updates,
            "resident_count": len(self._resident),
            "resident_cap": self.resident_cap,
            "eviction_ghost_count": len(self._eviction_ghosts),
            "eviction_ghost_cap": self.eviction_ghost_cap,
            "rejection_ghost_count": len(self._rejection_ghosts),
            "rejection_ghost_cap": self.rejection_ghost_cap,
            "recent_history_count": len(self._recent),
            "recent_history_cap": self.recent_cap,
            "recent_distinct_count": len(self._recent_counts),
            "pending_observation_count": self._pending_observation_count,
            "pending_generation_count": len(self._pending_observations),
            "pending_cap": self.pending_cap,
            "pending_plan_id": (
                None if self._pending_plan is None else self._pending_plan.plan_id
            ),
            "warmup": self.warmup,
            "low_pressure": self.low_pressure,
            "min_evidence": self.min_evidence,
            "recent_observations": self.recent_observations,
            "prefix_observations": self.prefix_observations,
            "scatter_observations": self.scatter_observations,
            "unknown_observations": self.unknown_observations,
            "eviction_ghost_feedback": self.eviction_ghost_feedback,
            "rejection_ghost_feedback": self.rejection_ghost_feedback,
            "neutral_ghost_recalls": self.neutral_ghost_recalls,
            "censored_ghosts": self.censored_ghosts,
            "pressure": {
                "fast_miss_ewma": self._fast_miss_pressure,
                "slow_miss_ewma": self._slow_miss_pressure,
                "updates": self._pressure_updates,
            },
            "last_committed_event_seq": self._last_committed_event_seq,
            "state_version": self._state_version,
            "state_digest": self._state_digest,
        }


__all__ = [
    "AdaptivePrefixAdmission",
    "AdmissionCandidate",
    "AdmissionPlan",
    "PREFIX_ADMISSION_ACTIONS",
    "PREFIX_ADMISSION_CONTRACT",
    "PREFIX_ADMISSION_EVICTION_GHOST_CAP",
    "PREFIX_ADMISSION_PENDING_CAP",
    "PREFIX_ADMISSION_POLICY_ID",
    "PREFIX_ADMISSION_RECENT_CAP",
    "PREFIX_ADMISSION_REJECTION_GHOST_CAP",
    "PREFIX_ADMISSION_RESIDENT_CAP",
    "PREFIX_ADMISSION_WINDOW",
]
