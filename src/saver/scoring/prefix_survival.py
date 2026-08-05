"""Bounded causal scoring core for adaptive continuous-prefix retention.

The core owns no payload, physical slot, refcount, request identity or future
label.  Adapters stage request-local access outcomes and call the mutating
methods only after the request transaction closes successfully.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


SURVIVAL_POLICY_ID = "ghost-survival-ranker.v1"
SURVIVAL_SCORING_CONTRACT = (
    "ghost-guided-negative-entropy-prefix-survival-ranker.v1"
)
SURVIVAL_FEATURES = (
    "recency",
    "prefix_fast",
    "prefix_slow",
    "survival",
    "reuse",
    "ghost_regret",
)
SURVIVAL_WINDOW = 64
SURVIVAL_LOW_PRESSURE = 0.20
SURVIVAL_WARMUP_FEEDBACK = 128
SURVIVAL_CONTENT_CAP = 4096
SURVIVAL_GHOST_CAP = 512
SURVIVAL_BUCKETS = 64
SURVIVAL_AGE_BUCKETS = 16
SURVIVAL_REUSE_BUCKETS = 4
SURVIVAL_FIXED_SHARE = 1.0 / 128.0

_PREFIX_HIT = "prefix_hit"
_SCATTER_HIT = "scatter_hit"
_UNKNOWN = "unknown"
_BREAK_TRUE = "true"
_BREAK_FALSE = "false"
_BREAK_UNKNOWN = "unknown"


def _clamp_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _decay(value: float, delta: int, half_life: float) -> float:
    if value <= 0.0 or delta <= 0:
        return max(0.0, value)
    return value * math.exp2(-float(delta) / half_life)


def _age_bucket(age: int) -> int:
    return min(
        SURVIVAL_AGE_BUCKETS - 1,
        max(0, max(1, int(age)).bit_length() - 1),
    )


def _reuse_bucket(accesses: int) -> int:
    return min(SURVIVAL_REUSE_BUCKETS - 1, max(1, int(accesses)).bit_length() - 1)


@dataclass(frozen=True)
class SurvivalCandidate:
    content_id: str
    logical_bytes: int
    last_access_event_seq: int
    access_count: int


@dataclass(frozen=True)
class SurvivalRankPlan:
    plan_id: int
    event_seq: int
    pressure: float
    candidate_ids: tuple[str, ...]
    features: tuple[tuple[float, ...], ...]
    scores: tuple[float, ...]
    selected_ids: tuple[str, ...]
    reason: str


@dataclass
class _ContentEvidence:
    last_event_seq: int | None = None
    accesses: int = 0
    fast_prefix: float = 0.0
    fast_total: float = 0.0
    slow_prefix: float = 0.0
    slow_total: float = 0.0
    last_decay_event_seq: int = 0
    ghost_regret: float = 0.0
    ghost_regret_event_seq: int = 0
    prediction: tuple[float, ...] | None = None


@dataclass
class _SurvivalCell:
    fast_prefix: float = 0.0
    fast_total: float = 0.0
    slow_prefix: float = 0.0
    slow_total: float = 0.0
    last_event_seq: int = 0


@dataclass(frozen=True)
class _GhostEvidence:
    event_seq: int
    features: tuple[float, ...]


class _NegativeEntropyBank:
    def __init__(self, *, fixed_share: float, max_eta: float) -> None:
        if not 0.0 < fixed_share < 1.0 or not 0.0 < max_eta <= 1.0:
            raise ValueError("negative-entropy bank parameters are invalid")
        self.fixed_share = float(fixed_share)
        self.max_eta = float(max_eta)
        self.weights = [1.0 / len(SURVIVAL_FEATURES)] * len(SURVIVAL_FEATURES)
        self.updates = 0

    def prediction(self, features: Sequence[float]) -> float:
        return _clamp_unit(sum(weight * value for weight, value in zip(self.weights, features)))

    def update(self, losses: Sequence[float], *, importance: float) -> None:
        if len(losses) != len(self.weights):
            raise ValueError("feature loss dimension is inconsistent")
        self.updates += 1
        eta = min(
            self.max_eta,
            math.sqrt(2.0 * math.log(len(self.weights)) / self.updates),
        )
        raw = [
            weight * math.exp(-eta * max(0.0, float(loss)) * importance)
            for weight, loss in zip(self.weights, losses)
        ]
        total = sum(raw)
        normalized = (
            [1.0 / len(raw)] * len(raw)
            if total <= 0.0 or not math.isfinite(total)
            else [value / total for value in raw]
        )
        floor = self.fixed_share / len(normalized)
        self.weights = [
            (1.0 - self.fixed_share) * value + floor for value in normalized
        ]

    def snapshot(self) -> dict[str, Any]:
        return {"updates": self.updates, "weights": list(self.weights)}


class PrefixSurvivalRanker:
    """Causal candidate-local ranker with bounded feedback and state."""

    policy_id = SURVIVAL_POLICY_ID
    scoring_contract = SURVIVAL_SCORING_CONTRACT

    def __init__(
        self,
        *,
        content_cap: int = SURVIVAL_CONTENT_CAP,
        ghost_cap: int = SURVIVAL_GHOST_CAP,
        warmup_feedback: int = SURVIVAL_WARMUP_FEEDBACK,
        low_pressure: float = SURVIVAL_LOW_PRESSURE,
    ) -> None:
        if not 1 <= content_cap <= SURVIVAL_CONTENT_CAP:
            raise ValueError("survival content cap is invalid")
        if not 1 <= ghost_cap <= SURVIVAL_GHOST_CAP:
            raise ValueError("survival Ghost cap is invalid")
        if warmup_feedback < 0:
            raise ValueError("survival warmup feedback must be non-negative")
        if not 0.0 <= low_pressure <= 1.0:
            raise ValueError("survival low-pressure threshold is invalid")
        self.content_cap = int(content_cap)
        self.ghost_cap = int(ghost_cap)
        self.warmup_feedback = int(warmup_feedback)
        self.low_pressure = float(low_pressure)
        self._contents: OrderedDict[str, _ContentEvidence] = OrderedDict()
        self._ghosts: OrderedDict[str, _GhostEvidence] = OrderedDict()
        self._cells = [
            _SurvivalCell()
            for _ in range(SURVIVAL_AGE_BUCKETS * SURVIVAL_REUSE_BUCKETS)
        ]
        self._fast_bank = _NegativeEntropyBank(fixed_share=1.0 / 32.0, max_eta=0.25)
        self._slow_bank = _NegativeEntropyBank(fixed_share=1.0 / 256.0, max_eta=0.05)
        self._bank_weights = [0.5, 0.5]
        self.feedback_updates = 0
        self.dense_feedback_updates = 0
        self.ghost_feedback_updates = 0
        self.prefix_observations = 0
        self.scatter_observations = 0
        self.censored_ghosts = 0
        self.evicted_content_states = 0
        self.dropped_predictions = 0
        self._next_plan_id = 1
        self._pending_plan: SurvivalRankPlan | None = None
        self._last_committed_event_seq = -1
        initial_state = {
            "policy_id": self.policy_id,
            "scoring_contract": self.scoring_contract,
            "content_cap": self.content_cap,
            "ghost_cap": self.ghost_cap,
            "warmup_feedback": self.warmup_feedback,
            "low_pressure": self.low_pressure,
            "features": list(SURVIVAL_FEATURES),
        }
        self._state_version = 0
        self._state_digest = hashlib.sha256(
            json.dumps(
                initial_state,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    def _record_mutation(self, kind: str, payload: Mapping[str, Any]) -> None:
        self._state_version += 1
        encoded = json.dumps(
            {
                "previous": self._state_digest,
                "version": self._state_version,
                "kind": kind,
                "payload": dict(payload),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        self._state_digest = hashlib.sha256(encoded).hexdigest()

    def _content(self, content_id: str) -> _ContentEvidence:
        if not isinstance(content_id, str) or not content_id:
            raise ValueError("survival content identity must be non-empty")
        state = self._contents.get(content_id)
        if state is None:
            state = _ContentEvidence()
            self._contents[content_id] = state
            while len(self._contents) > self.content_cap:
                _, removed = self._contents.popitem(last=False)
                self.evicted_content_states += 1
                if removed.prediction is not None:
                    self.dropped_predictions += 1
        else:
            self._contents.move_to_end(content_id)
        return state

    @staticmethod
    def _cell_index(age: int, accesses: int) -> int:
        return _reuse_bucket(accesses) * SURVIVAL_AGE_BUCKETS + _age_bucket(age)

    def _cell_probability(self, age: int, accesses: int, event_seq: int) -> float:
        cell = self._cells[self._cell_index(age, accesses)]
        delta = max(0, event_seq - cell.last_event_seq)
        fast_prefix = _decay(cell.fast_prefix, delta, 128.0)
        fast_total = _decay(cell.fast_total, delta, 128.0)
        slow_prefix = _decay(cell.slow_prefix, delta, 2048.0)
        slow_total = _decay(cell.slow_total, delta, 2048.0)
        fast = (fast_prefix + 1.0) / (fast_total + 2.0)
        slow = (slow_prefix + 1.0) / (slow_total + 2.0)
        return 0.5 * fast + 0.5 * slow

    def _update_cell(
        self, *, age: int, accesses: int, event_seq: int, target: float
    ) -> None:
        cell = self._cells[self._cell_index(age, accesses)]
        delta = max(0, event_seq - cell.last_event_seq)
        cell.fast_prefix = _decay(cell.fast_prefix, delta, 128.0) + target
        cell.fast_total = _decay(cell.fast_total, delta, 128.0) + 1.0
        cell.slow_prefix = _decay(cell.slow_prefix, delta, 2048.0) + target
        cell.slow_total = _decay(cell.slow_total, delta, 2048.0) + 1.0
        cell.last_event_seq = event_seq

    @staticmethod
    def _ratio(positive: float, total: float) -> float:
        return (positive + 1.0) / (total + 2.0)

    def _feature_vector(
        self,
        candidate: SurvivalCandidate,
        *,
        recency_rank: int,
        candidate_count: int,
        event_seq: int,
    ) -> tuple[float, ...]:
        state = self._contents.get(candidate.content_id)
        age = max(0, event_seq - candidate.last_access_event_seq)
        if state is None:
            prefix_fast = prefix_slow = 0.5
            ghost_regret = 0.0
        else:
            delta = max(0, event_seq - state.last_decay_event_seq)
            prefix_fast = self._ratio(
                _decay(state.fast_prefix, delta, 128.0),
                _decay(state.fast_total, delta, 128.0),
            )
            prefix_slow = self._ratio(
                _decay(state.slow_prefix, delta, 2048.0),
                _decay(state.slow_total, delta, 2048.0),
            )
            ghost_regret = _decay(
                state.ghost_regret,
                max(0, event_seq - state.ghost_regret_event_seq),
                256.0,
            )
        recency = (
            1.0
            if candidate_count <= 1
            else recency_rank / float(candidate_count - 1)
        )
        survival = self._cell_probability(age, candidate.access_count, event_seq)
        reuse = min(1.0, math.log2(max(1, candidate.access_count) + 1.0) / 4.0)
        return tuple(
            _clamp_unit(value)
            for value in (
                recency,
                prefix_fast,
                prefix_slow,
                survival,
                reuse,
                ghost_regret,
            )
        )

    def _combined_weights(self) -> tuple[float, ...]:
        return tuple(
            self._bank_weights[0] * fast + self._bank_weights[1] * slow
            for fast, slow in zip(self._fast_bank.weights, self._slow_bank.weights)
        )

    def rank(
        self,
        candidates: Sequence[SurvivalCandidate],
        *,
        required_free_bytes: int,
        event_seq: int,
        pressure: float,
    ) -> SurvivalRankPlan:
        if self._pending_plan is not None:
            raise ValueError("survival ranker has an unclosed plan")
        if not candidates or len(candidates) > SURVIVAL_WINDOW:
            raise ValueError("survival candidates must be within the 64-block window")
        if (
            required_free_bytes <= 0
            or event_seq < 0
            or event_seq < self._last_committed_event_seq
        ):
            raise ValueError("survival rank request is invalid")
        if not math.isfinite(pressure) or not 0.0 <= pressure <= 1.0:
            raise ValueError("survival pressure must be finite in [0,1]")
        candidate_ids = tuple(candidate.content_id for candidate in candidates)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("survival candidate identities must be unique")
        if any(
            not candidate.content_id
            or candidate.logical_bytes <= 0
            or candidate.last_access_event_seq < 0
            or candidate.last_access_event_seq > event_seq
            or candidate.access_count <= 0
            for candidate in candidates
        ):
            raise ValueError("survival candidate is invalid")
        features = tuple(
            self._feature_vector(
                candidate,
                recency_rank=index,
                candidate_count=len(candidates),
                event_seq=event_seq,
            )
            for index, candidate in enumerate(candidates)
        )
        weights = self._combined_weights()
        scores = tuple(
            _clamp_unit(sum(weight * value for weight, value in zip(weights, row)))
            for row in features
        )
        learned = pressure > self.low_pressure and self.feedback_updates >= self.warmup_feedback
        selected: list[str] = []
        released = 0
        if learned:
            buckets: list[list[int]] = [[] for _ in range(SURVIVAL_BUCKETS)]
            for index, score in enumerate(scores):
                bucket = min(SURVIVAL_BUCKETS - 1, int(score * SURVIVAL_BUCKETS))
                buckets[bucket].append(index)
            order: Iterable[int] = (
                index for bucket in buckets for index in bucket
            )
            reason = "adaptive_prefix_survival_lowest_value"
        else:
            order = range(len(candidates))
            reason = (
                "low_pressure_lru"
                if pressure <= self.low_pressure
                else "feedback_warmup_lru"
            )
        for index in order:
            selected.append(candidates[index].content_id)
            released += candidates[index].logical_bytes
            if released >= required_free_bytes:
                break
        if released < required_free_bytes:
            raise ValueError("survival candidate window cannot release required bytes")
        plan = SurvivalRankPlan(
            plan_id=self._next_plan_id,
            event_seq=event_seq,
            pressure=pressure,
            candidate_ids=candidate_ids,
            features=features,
            scores=scores,
            selected_ids=tuple(selected),
            reason=reason,
        )
        self._next_plan_id += 1
        self._pending_plan = plan
        self._record_mutation(
            "rank_plan_opened",
            {
                "plan_id": plan.plan_id,
                "event_seq": plan.event_seq,
                "pressure": plan.pressure,
                "candidate_ids": list(plan.candidate_ids),
                "features": [list(row) for row in plan.features],
                "scores": list(plan.scores),
                "selected_ids": list(plan.selected_ids),
                "reason": plan.reason,
            },
        )
        return plan

    def commit_decision(
        self,
        plan: SurvivalRankPlan,
        *,
        applied_ids: Sequence[str],
        success: bool,
    ) -> None:
        """Publish prediction/Ghost state only after exact terminal closure."""
        if self._pending_plan is None or self._pending_plan != plan:
            raise ValueError("survival plan is unknown, stale, or already consumed")
        self._pending_plan = None
        if not success:
            self._record_mutation(
                "rank_plan_closed",
                {"plan_id": plan.plan_id, "success": False},
            )
            return
        applied = tuple(applied_ids)
        if applied != plan.selected_ids:
            self._record_mutation(
                "rank_plan_invalidated",
                {
                    "plan_id": plan.plan_id,
                    "applied_ids": list(applied),
                    "expected_ids": list(plan.selected_ids),
                },
            )
            raise ValueError("survival applied victims differ from the exact plan")
        applied_set = set(applied)
        for content_id, features in zip(plan.candidate_ids, plan.features):
            if content_id in applied_set:
                state = self._contents.get(content_id)
                if state is not None:
                    state.prediction = None
                self._ghosts.pop(content_id, None)
                self._ghosts[content_id] = _GhostEvidence(plan.event_seq, features)
                while len(self._ghosts) > self.ghost_cap:
                    self._ghosts.popitem(last=False)
                    self.censored_ghosts += 1
            else:
                self._content(content_id).prediction = features
        self._record_mutation(
            "rank_plan_closed",
            {
                "plan_id": plan.plan_id,
                "success": True,
                "applied_ids": list(applied),
            },
        )

    def _update_weights(
        self, features: Sequence[float], *, target: float, importance: float
    ) -> None:
        losses = [(value - target) ** 2 for value in features]
        fast_prediction = self._fast_bank.prediction(features)
        slow_prediction = self._slow_bank.prediction(features)
        bank_losses = [
            (fast_prediction - target) ** 2,
            (slow_prediction - target) ** 2,
        ]
        self._fast_bank.update(losses, importance=importance)
        self._slow_bank.update(losses, importance=importance)
        eta = min(0.10, math.sqrt(math.log(2.0) / max(1, self.feedback_updates + 1)))
        raw = [
            weight * math.exp(-eta * loss * importance)
            for weight, loss in zip(self._bank_weights, bank_losses)
        ]
        total = sum(raw)
        normalized = [value / total for value in raw] if total > 0.0 else [0.5, 0.5]
        floor = SURVIVAL_FIXED_SHARE / 2.0
        self._bank_weights = [
            (1.0 - SURVIVAL_FIXED_SHARE) * value + floor
            for value in normalized
        ]
        self.feedback_updates += 1

    def observe_completed_access(
        self,
        content_id: str,
        *,
        event_seq: int,
        access_role: str,
        prefix_break_recall: str,
    ) -> None:
        """Commit one already-completed causal access outcome."""
        self.validate_completed_accesses(
            ((content_id, event_seq, access_role, prefix_break_recall),)
        )
        state = self._content(content_id)
        previous_event = state.last_event_seq
        previous_accesses = max(1, state.accesses)
        target: float | None = None
        if access_role == _PREFIX_HIT:
            target = 1.0
            self.prefix_observations += 1
        elif access_role == _SCATTER_HIT:
            target = 0.0
            self.scatter_observations += 1
        if target is not None:
            if state.prediction is not None:
                self._update_weights(state.prediction, target=target, importance=1.0)
                self.dense_feedback_updates += 1
            if previous_event is not None:
                self._update_cell(
                    age=max(0, event_seq - previous_event),
                    accesses=previous_accesses,
                    event_seq=event_seq,
                    target=target,
                )
            delta = max(0, event_seq - state.last_decay_event_seq)
            state.fast_prefix = _decay(state.fast_prefix, delta, 128.0) + target
            state.fast_total = _decay(state.fast_total, delta, 128.0) + 1.0
            state.slow_prefix = _decay(state.slow_prefix, delta, 2048.0) + target
            state.slow_total = _decay(state.slow_total, delta, 2048.0) + 1.0
            state.last_decay_event_seq = event_seq
        ghost = self._ghosts.get(content_id)
        if ghost is not None:
            self._ghosts.pop(content_id)
            if prefix_break_recall == _BREAK_TRUE:
                self._update_weights(ghost.features, target=1.0, importance=4.0)
                self.ghost_feedback_updates += 1
                state.ghost_regret = 1.0
                state.ghost_regret_event_seq = event_seq
            elif prefix_break_recall == _BREAK_FALSE:
                self._update_weights(ghost.features, target=0.0, importance=1.0)
                self.ghost_feedback_updates += 1
            else:
                self.censored_ghosts += 1
        state.prediction = None
        state.last_event_seq = event_seq
        state.accesses += 1
        self._last_committed_event_seq = event_seq
        self._record_mutation(
            "completed_access",
            {
                "content_id": content_id,
                "event_seq": event_seq,
                "access_role": access_role,
                "prefix_break_recall": prefix_break_recall,
            },
        )

    def validate_completed_accesses(
        self,
        observations: Sequence[tuple[str, int, str, str]],
    ) -> None:
        """Preflight a completed causal batch without mutating learner state."""
        if self._pending_plan is not None:
            raise ValueError("survival access cannot commit with an open plan")
        last_global = self._last_committed_event_seq
        content_events = {
            content_id: state.last_event_seq
            for content_id, state in self._contents.items()
        }
        for content_id, event_seq, access_role, prefix_break_recall in observations:
            if not isinstance(content_id, str) or not content_id:
                raise ValueError("survival content identity must be non-empty")
            if type(event_seq) is not int or event_seq < 0 or event_seq < last_global:
                raise ValueError("survival access event is non-monotonic")
            if access_role not in {_PREFIX_HIT, _SCATTER_HIT, _UNKNOWN}:
                raise ValueError("survival access role is invalid")
            if prefix_break_recall not in {
                _BREAK_TRUE,
                _BREAK_FALSE,
                _BREAK_UNKNOWN,
            }:
                raise ValueError("survival prefix-break class is invalid")
            prior = content_events.get(content_id)
            if prior is not None and event_seq < prior:
                raise ValueError("survival content event is non-monotonic")
            ghost = self._ghosts.get(content_id)
            if ghost is not None and event_seq < ghost.event_seq:
                raise ValueError("survival Ghost cannot be recalled before eviction")
            content_events[content_id] = event_seq
            last_global = event_seq

    def snapshot(self) -> dict[str, Any]:
        snapshot = {
            "policy_id": self.policy_id,
            "scoring_contract": self.scoring_contract,
            "feature_names": list(SURVIVAL_FEATURES),
            "content_count": len(self._contents),
            "content_cap": self.content_cap,
            "warmup_feedback": self.warmup_feedback,
            "low_pressure": self.low_pressure,
            "ghost_count": len(self._ghosts),
            "ghost_cap": self.ghost_cap,
            "feedback_updates": self.feedback_updates,
            "dense_feedback_updates": self.dense_feedback_updates,
            "ghost_feedback_updates": self.ghost_feedback_updates,
            "prefix_observations": self.prefix_observations,
            "scatter_observations": self.scatter_observations,
            "censored_ghosts": self.censored_ghosts,
            "evicted_content_states": self.evicted_content_states,
            "dropped_predictions": self.dropped_predictions,
            "last_committed_event_seq": self._last_committed_event_seq,
            "pending_plan_id": (
                None if self._pending_plan is None else self._pending_plan.plan_id
            ),
            "state_version": self._state_version,
            "fast_bank": self._fast_bank.snapshot(),
            "slow_bank": self._slow_bank.snapshot(),
            "bank_weights": list(self._bank_weights),
        }
        return {**snapshot, "state_digest": self._state_digest}


__all__ = [
    "PrefixSurvivalRanker",
    "SURVIVAL_FEATURES",
    "SURVIVAL_GHOST_CAP",
    "SURVIVAL_POLICY_ID",
    "SURVIVAL_SCORING_CONTRACT",
    "SURVIVAL_WINDOW",
    "SurvivalCandidate",
    "SurvivalRankPlan",
]
