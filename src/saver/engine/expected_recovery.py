"""Pure offline, action-level paired evaluation for expected recovery cost."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any

_EXPERTS = ("lru", "reuse_prefix", "expected_recovery_cost")
_HORIZON = 64


def _integer(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _content_id(value: Any) -> Hashable:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError("content_id must be hashable") from exc
    return value


def _optional_cost(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric or None")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] or None")
    return result


def _optional_source(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or None")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value.lower()


def _name(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _stable_id(value: Hashable) -> tuple[str, str]:
    return type(value).__name__, repr(value)


def _set(instance: Any, field: str, value: Any) -> None:
    object.__setattr__(instance, field, value)


@dataclass(frozen=True)
class CandidateSnapshot:
    """One complete logical eviction candidate at action time."""

    content_id: Hashable
    release_units: int
    reuse_count: int = 0
    clean_seen_count: int = 0
    clean_age: int = 0
    lru_event: int = 0
    token_start: int = 0
    epoch: int | None = None
    fallback_source: str | None = None
    fallback_cost: float | None = None

    def __post_init__(self) -> None:
        _set(self, "content_id", _content_id(self.content_id))
        units = _integer(self.release_units, "release_units", minimum=1)
        _set(self, "release_units", units)
        count_fields = ("reuse_count", "clean_seen_count", "clean_age", "lru_event", "token_start")
        for field in count_fields:
            _set(self, field, _integer(getattr(self, field), field, minimum=0))
        if self.reuse_count > self.clean_seen_count:
            raise ValueError("reuse_count must not exceed clean_seen_count")
        if self.epoch is not None:
            _set(self, "epoch", _integer(self.epoch, "epoch"))
        source = _optional_source(self.fallback_source, "fallback_source")
        _set(self, "fallback_source", source)
        _set(self, "fallback_cost", _optional_cost(self.fallback_cost, "fallback_cost"))


@dataclass(frozen=True, init=False)
class ExpectedRecoveryPlan:
    """An ordered, exact-release plan for one frozen expert."""

    expert: str
    candidates: tuple[CandidateSnapshot, ...]

    def __init__(self, expert: str, candidates: Iterable[CandidateSnapshot]) -> None:
        expert = _name(expert, "expert").lower()
        values = tuple(candidates)
        if expert not in _EXPERTS:
            raise ValueError(f"unknown expert: {expert}")
        if not values or not all(
            isinstance(candidate, CandidateSnapshot) for candidate in values
        ):
            raise ValueError("a plan requires CandidateSnapshot values")
        if expert == _EXPERTS[2] and any(item.fallback_cost is None for item in values):
            raise ValueError("expected recovery cost plan requires every fallback_cost")
        ids = tuple(candidate.content_id for candidate in values)
        if len(ids) != len(set(ids)):
            raise ValueError("plan content ids must be unique")
        _set(self, "expert", expert)
        _set(self, "candidates", values)

    @property
    def content_ids(self) -> tuple[Hashable, ...]:
        return tuple(candidate.content_id for candidate in self.candidates)

    @property
    def release_units(self) -> tuple[int, ...]:
        return tuple(candidate.release_units for candidate in self.candidates)

    @property
    def total_release_units(self) -> int:
        return sum(self.release_units)


class ExpectedRecoveryPlanner:
    """Build the three deterministic plans from one homogeneous snapshot."""

    experts = _EXPERTS

    @staticmethod
    def q(candidate: CandidateSnapshot) -> float:
        return (candidate.reuse_count + 1.0) / (candidate.clean_seen_count + 2.0)

    @classmethod
    def p(cls, candidate: CandidateSnapshot) -> float:
        return cls.q(candidate) * 2.0 ** (-candidate.clean_age / 64.0)

    @classmethod
    def erc(cls, candidate: CandidateSnapshot) -> float | None:
        if candidate.fallback_cost is None:
            return None
        return cls.p(candidate) * candidate.fallback_cost

    @classmethod
    def priority(cls, expert: str, candidate: CandidateSnapshot) -> tuple[Any, ...]:
        """Return the frozen ascending priority for one expert."""

        expert = expert.lower()
        stable = _stable_id(candidate.content_id)
        if expert == "lru":
            return candidate.lru_event, stable
        if expert == "reuse_prefix":
            return (
                candidate.reuse_count,
                candidate.clean_seen_count,
                -candidate.token_start,
                candidate.lru_event,
                stable,
            )
        if expert != "expected_recovery_cost":
            raise ValueError(f"unknown expert: {expert}")
        value = cls.erc(candidate)
        if value is None:
            raise ValueError("expected recovery cost requires fallback_cost")
        return (
            value,
            candidate.fallback_cost,
            cls.p(candidate),
            candidate.lru_event,
            -candidate.token_start,
            stable,
        )

    @staticmethod
    def _valid_set(
        candidates: tuple[CandidateSnapshot, ...], required_units: Any
    ) -> tuple[int, int] | None:
        try:
            required = _integer(required_units, "required_units", minimum=1)
        except (TypeError, ValueError):
            return None
        if not candidates or not all(
            isinstance(candidate, CandidateSnapshot) for candidate in candidates
        ):
            return None
        if len({candidate.content_id for candidate in candidates}) != len(candidates):
            return None
        units = {candidate.release_units for candidate in candidates}
        if len(units) != 1:
            return None
        unit = next(iter(units))
        count, remainder = divmod(required, unit)
        if remainder or count == 0 or count > len(candidates):
            return None
        return required, count

    def plan(
        self,
        expert: str,
        candidates: Iterable[CandidateSnapshot],
        required_units: int,
    ) -> ExpectedRecoveryPlan | None:
        expert = str(expert).lower()
        values = tuple(candidates)
        valid = self._valid_set(values, required_units)
        if expert not in self.experts or valid is None:
            return None
        if expert == "expected_recovery_cost" and any(
            candidate.fallback_cost is None for candidate in values
        ):
            return None
        required, count = valid
        ordered = sorted(values, key=lambda candidate: self.priority(expert, candidate))
        result = ExpectedRecoveryPlan(expert, ordered[:count])
        return result if result.total_release_units == required else None

    def plans(
        self,
        candidates: Iterable[CandidateSnapshot],
        required_units: int,
    ) -> tuple[ExpectedRecoveryPlan, ...] | None:
        values = tuple(candidates)
        if self._valid_set(values, required_units) is None:
            return None
        result = tuple(
            self.plan(expert, values, required_units) for expert in self.experts
        )
        if any(plan is None for plan in result):
            return None
        return result  # type: ignore[return-value]


@dataclass(frozen=True)
class ShadowAction:
    """One exact applied baseline action and its three action-time plans."""

    action_sequence: int
    clean_serial: int
    request_id: str
    tier: str
    selected_expert: str
    plans: tuple[ExpectedRecoveryPlan, ...]
    applied_content_ids: tuple[Hashable, ...]
    applied_release_units: tuple[int, ...]
    committed_clean: bool

    def __post_init__(self) -> None:
        sequence = _integer(self.action_sequence, "action_sequence", minimum=0)
        serial = _integer(self.clean_serial, "clean_serial", minimum=0)
        _set(self, "action_sequence", sequence)
        _set(self, "clean_serial", serial)
        _set(self, "request_id", _name(self.request_id, "request_id"))
        _set(self, "tier", _name(self.tier, "tier").lower())
        selected = _name(self.selected_expert, "selected_expert").lower()
        if selected not in _EXPERTS[:2]:
            raise ValueError("selected_expert must be lru or reuse_prefix")
        _set(self, "selected_expert", selected)
        if not isinstance(self.committed_clean, bool):
            raise TypeError("committed_clean must be bool")

        plans = tuple(self.plans)
        if len(plans) != 3 or not all(isinstance(plan, ExpectedRecoveryPlan) for plan in plans):
            raise ValueError("plans must contain exactly three plans")
        by_expert = {plan.expert: plan for plan in plans}
        if set(by_expert) != set(_EXPERTS):
            raise ValueError("plans must contain each frozen expert exactly once")
        plans = tuple(by_expert[expert] for expert in _EXPERTS)
        _set(self, "plans", plans)

        totals = {plan.total_release_units for plan in plans}
        union = {item.content_id: item for plan in plans for item in plan.candidates}
        if len(totals) != 1 or len({item.release_units for item in union.values()}) != 1:
            raise ValueError("all plans must use exact equal homogeneous units")
        snapshots: dict[Hashable, CandidateSnapshot] = {}
        for plan in plans:
            for candidate in plan.candidates:
                prior = snapshots.setdefault(candidate.content_id, candidate)
                if prior != candidate:
                    raise ValueError(
                        "shared plan content has inconsistent snapshot data"
                    )

        applied_ids = tuple(_content_id(value) for value in self.applied_content_ids)
        applied_units = tuple(_integer(value, "applied_release_units", minimum=1)
                              for value in self.applied_release_units)
        _set(self, "applied_content_ids", applied_ids)
        _set(self, "applied_release_units", applied_units)
        baseline = by_expert[selected]
        if applied_ids != baseline.content_ids or applied_units != baseline.release_units:
            raise ValueError("applied ids/units must exactly match the baseline plan")

    @property
    def baseline_plan(self) -> ExpectedRecoveryPlan:
        return next(plan for plan in self.plans if plan.expert == self.selected_expert)

    @property
    def total_release_units(self) -> int:
        return self.plans[0].total_release_units


@dataclass(frozen=True)
class AccessObservation:
    """One complete access from a committed clean request."""

    clean_serial: int
    request_id: str
    content_id: Hashable
    source: str | None
    normalized_cost: float | None
    epoch: int | None
    access_tier: str | None

    def __post_init__(self) -> None:
        serial = _integer(self.clean_serial, "clean_serial", minimum=0)
        _set(self, "clean_serial", serial)
        _set(self, "request_id", _name(self.request_id, "request_id"))
        _set(self, "content_id", _content_id(self.content_id))
        _set(self, "source", _optional_source(self.source, "source"))
        cost = _optional_cost(self.normalized_cost, "normalized_cost")
        _set(self, "normalized_cost", cost)
        if self.epoch is not None:
            _set(self, "epoch", _integer(self.epoch, "epoch"))
        _set(self, "access_tier", _optional_source(self.access_tier, "access_tier"))


def _union(action: ShadowAction) -> dict[Hashable, CandidateSnapshot]:
    return {
        candidate.content_id: candidate
        for plan in action.plans
        for candidate in plan.candidates
    }


def _distance(action: ShadowAction) -> float:
    distances = []
    erc = action.plans[2]
    for existing in action.plans[:2]:
        left, right = erc, existing
        left_units = {
            candidate.content_id: candidate.release_units
            for candidate in left.candidates
        }
        right_units = {
            candidate.content_id: candidate.release_units
            for candidate in right.candidates
        }
        overlap = sum(
            min(left_units[content], right_units[content])
            for content in left_units.keys() & right_units.keys()
        )
        distances.append(1.0 - overlap / action.total_release_units)
    return min(distances)


def _observation_key(observation: AccessObservation) -> tuple[Any, ...]:
    return (
        observation.clean_serial,
        observation.request_id,
        _stable_id(observation.content_id),
        repr(observation),
    )


def _evaluate_action(
    action: ShadowAction,
    actions: tuple[ShadowAction, ...],
    observations: tuple[AccessObservation, ...],
    trace_end: int,
) -> tuple[dict[str, Any] | None, str | None]:
    deadline = action.clean_serial + _HORIZON
    union = _union(action)
    pending = set(union)
    attributed: dict[Hashable, float] = {}
    modes: dict[Hashable, str] = {}
    baseline_ids = set(action.baseline_plan.content_ids)
    memberships = {
        content: sum(content in plan.content_ids for plan in action.plans)
        for content in union
    }

    for serial in range(action.clean_serial, min(deadline, trace_end) + 1):
        for newer in actions:
            if newer.clean_serial != serial or newer.tier != action.tier:
                continue
            if (newer.clean_serial, newer.action_sequence) <= (
                action.clean_serial,
                action.action_sequence,
            ):
                continue
            newer_union = _union(newer)
            if any(
                content in newer_union
                and newer_union[content].epoch == union[content].epoch
                for content in pending
            ):
                return None, "superseded"

        if serial == action.clean_serial:
            continue
        for observed in observations:
            if observed.clean_serial != serial:
                continue
            content = observed.content_id
            if observed.request_id == action.request_id or content not in pending:
                continue
            candidate = union[content]
            if observed.epoch != candidate.epoch:
                return None, "epoch_mismatch"
            if content in baseline_ids:
                if observed.source is None:
                    return None, "missing_source"
                if observed.normalized_cost is None:
                    return None, "missing_cost"
                attributed[content] = observed.normalized_cost
                modes[content] = "overlap" if memberships[content] > 1 else "factual"
                pending.remove(content)
            elif observed.access_tier == action.tier:
                if candidate.fallback_source is None:
                    return None, "missing_source"
                if candidate.fallback_cost is None:
                    return None, "missing_cost"
                attributed[content] = candidate.fallback_cost
                modes[content] = "counterfactual"
                pending.remove(content)
        if not pending:
            break

    if pending:
        if trace_end < deadline:
            return None, "tail"
        for content in pending:
            attributed[content] = 0.0
            modes[content] = "matured_zero"

    losses = {}
    for plan in action.plans:
        losses[plan.expert] = sum(
            candidate.release_units
            / action.total_release_units
            * attributed[candidate.content_id]
            for candidate in plan.candidates
        )
    return (
        {
            "action_sequence": action.action_sequence,
            "clean_serial": action.clean_serial,
            "request_id": action.request_id,
            "tier": action.tier,
            "release_units": action.total_release_units,
            "loss_vector": tuple(losses[expert] for expert in _EXPERTS),
            "loss_by_expert": losses,
            "attributions": tuple(
                {
                    "content_id": content,
                    "mode": modes[content],
                    "cost": attributed[content],
                }
                for content in sorted(union, key=_stable_id)
            ),
        },
        None,
    )


def evaluate_expected_recovery(
    actions: Iterable[ShadowAction],
    observations: Iterable[AccessObservation],
    *,
    trace_end_clean_serial: int | None = None,
) -> dict[str, Any]:
    """Evaluate committed exact actions as paired action-level samples."""

    action_values = tuple(actions)
    observation_values = tuple(observations)
    if not all(isinstance(action, ShadowAction) for action in action_values):
        raise TypeError("actions must contain ShadowAction values")
    if not all(
        isinstance(observation, AccessObservation) for observation in observation_values
    ):
        raise TypeError("observations must contain AccessObservation values")

    committed = tuple(
        sorted(
            (action for action in action_values if action.committed_clean),
            key=lambda action: (
                action.clean_serial,
                action.action_sequence,
                action.request_id,
                action.tier,
            ),
        )
    )
    sequences = [action.action_sequence for action in committed]
    if len(sequences) != len(set(sequences)):
        raise ValueError("committed action_sequence values must be unique")
    observed = tuple(sorted(observation_values, key=_observation_key))
    serials = (action.clean_serial for action in committed)
    observed_serials = (item.clean_serial for item in observed)
    known_end = max((0, *serials, *observed_serials))
    if trace_end_clean_serial is None:
        trace_end = known_end
    else:
        trace_end = _integer(
            trace_end_clean_serial, "trace_end_clean_serial", minimum=0
        )
        if trace_end < known_end:
            raise ValueError("trace_end_clean_serial precedes supplied clean data")

    reasons = ("epoch_mismatch", "missing_source", "missing_cost", "superseded", "tail", "capacity")
    censors = dict.fromkeys(reasons, 0)
    paired = []
    for action in committed:
        result, reason = _evaluate_action(action, committed, observed, trace_end)
        if reason is not None:
            censors[reason] += 1
        else:
            assert result is not None
            paired.append(result)

    action_count = len(committed)
    paired_count = len(paired)
    censor_count = sum(censors.values())
    coverage = paired_count / action_count if action_count else None
    censor_rate = censor_count / action_count if action_count else None
    paired_units = sum(result["release_units"] for result in paired)
    loss_by_expert = {
        expert: (
            sum(
                result["loss_by_expert"][expert] * result["release_units"]
                for result in paired
            )
            / paired_units
            if paired_units
            else None
        )
        for expert in _EXPERTS
    }
    paired_sequences = {result["action_sequence"] for result in paired}
    distances = tuple(
        (_distance(action), action.total_release_units)
        for action in committed
        if action.action_sequence in paired_sequences
    )
    total_action_units = sum(units for _distance_value, units in distances)
    weighted_d_min = (
        sum(distance * units for distance, units in distances) / total_action_units
        if total_action_units
        else None
    )
    strict_new_count = sum(distance > 0.0 for distance, _units in distances)
    existing = [loss_by_expert[expert] for expert in _EXPERTS[:2]]
    erc_loss = loss_by_expert[_EXPERTS[2]]
    best_existing = (
        min(existing) if all(value is not None for value in existing) else None
    )
    improvement = (
        (best_existing - erc_loss) / best_existing
        if best_existing is not None and erc_loss is not None and best_existing > 0.0
        else None
    )

    checks = {
        "coverage>=0.95": coverage is not None and coverage >= 0.95,
        "censor_rate<=0.01": censor_rate is not None and censor_rate <= 0.01,
        "strict_new_count>=64": strict_new_count >= 64,
        "weighted_d_min>=0.10": weighted_d_min is not None and weighted_d_min >= 0.10,
        "improvement>=0.05": improvement is not None and improvement >= 0.05,
        "capacity_censor==0": censors["capacity"] == 0,
    }
    return {
        "experts": _EXPERTS,
        "action_count": action_count,
        "paired_count": paired_count,
        "paired_actions": tuple(paired),
        "censors": censors,
        "coverage": coverage,
        "censor_rate": censor_rate,
        "strict_new_count": strict_new_count,
        "weighted_d_min": weighted_d_min,
        "loss_by_expert": loss_by_expert,
        "best_existing_loss": best_existing,
        "erc_improvement_vs_best_existing": improvement,
        "gate": {
            "passes": all(checks.values()),
            "checks": checks,
            "failures": tuple(name for name, passed in checks.items() if not passed),
        },
    }


__all__ = ["AccessObservation", "CandidateSnapshot", "ExpectedRecoveryPlan",
           "ExpectedRecoveryPlanner", "ShadowAction", "evaluate_expected_recovery"]
