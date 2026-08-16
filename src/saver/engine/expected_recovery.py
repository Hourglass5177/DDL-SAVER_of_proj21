"""Pure offline, action-level paired evaluation for expected recovery cost."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_EXPERTS = ("lru", "reuse_recency", "expected_recovery_cost")
_HORIZON = 64
RISK_BUDGET_MAX_CANDIDATES = 256
RISK_BUDGET_MAX_STATES = 20_000
# Incremental pair evaluation no longer rebuilds a full plan per pair.  Match
# the pure planner safety envelope so large actions can retain both feasible
# baselines without spuriously failing the historical Q=32 limit.
RISK_BUDGET_GREEDY_MAX_CANDIDATES = RISK_BUDGET_MAX_CANDIDATES


def _integer(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _content_id(value: Any) -> Hashable:
    if value is None:
        raise TypeError("content_id must not be None")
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


@dataclass(frozen=True)
class _RiskBudgetState:
    risk: float
    loss: float
    candidates: tuple[CandidateSnapshot, ...]

    @property
    def stable_ids(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            _stable_id(candidate.content_id) for candidate in self.candidates
        )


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
    def risk(cls, candidates: Iterable[CandidateSnapshot]) -> float:
        return sum(
            cls.p(candidate) * candidate.release_units
            for candidate in candidates
        )

    @classmethod
    def loss(cls, candidates: Iterable[CandidateSnapshot]) -> float | None:
        values = tuple(candidates)
        if any(candidate.fallback_cost is None for candidate in values):
            return None
        return sum(
            cls.p(candidate)
            * float(candidate.fallback_cost)
            * candidate.release_units
            for candidate in values
        )

    @classmethod
    def priority(cls, expert: str, candidate: CandidateSnapshot) -> tuple[Any, ...]:
        """Return the frozen ascending priority for one expert."""

        expert = expert.lower()
        stable = _stable_id(candidate.content_id)
        if expert == "lru":
            return candidate.lru_event, stable
        if expert == "reuse_recency":
            return (
                candidate.reuse_count,
                candidate.clean_seen_count,
                -candidate.token_start,
                candidate.lru_event,
                stable,
            )
        if expert != "expected_recovery_cost":
            raise ValueError(f"unknown expert: {expert}")
        if candidate.fallback_cost is None:
            raise ValueError("expected recovery cost requires fallback_cost")
        # Evict by hit probability first.  Recovery cost only breaks exact
        # probability ties, so a cheap fallback can never make a hotter
        # candidate rank ahead of a colder one.
        log_p = math.log2(cls.q(candidate)) - candidate.clean_age / _HORIZON
        return (
            log_p,
            candidate.fallback_cost,
            candidate.reuse_count,
            candidate.clean_seen_count,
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

    @staticmethod
    def _prune_risk_budget_states(
        states: Iterable[_RiskBudgetState],
    ) -> tuple[_RiskBudgetState, ...]:
        """Keep the deterministic, strictly non-dominated risk/loss frontier."""

        ordered = sorted(
            states,
            key=lambda state: (state.risk, state.loss, state.stable_ids),
        )
        result: list[_RiskBudgetState] = []
        best_loss = math.inf
        for state in ordered:
            # A prior state has no greater risk.  A strictly smaller loss
            # dominates this state; equal objectives use the stable-id order.
            if state.loss >= best_loss:
                continue
            result.append(state)
            best_loss = state.loss
        return tuple(result)

    def plan_risk_budget(
        self,
        candidates: Iterable[CandidateSnapshot],
        required_units: int,
        lru_plan: ExpectedRecoveryPlan,
        reuse_plan: ExpectedRecoveryPlan,
        epsilon: float,
        *,
        max_states: int = RISK_BUDGET_MAX_STATES,
        diagnostics: dict[str, Any] | None = None,
    ) -> ExpectedRecoveryPlan | None:
        """Minimize recovery loss under the two baseline experts' risk budget.

        This planner is deterministic and has no resident or scheduler state.
        Candidates must release one homogeneous unit size, so exact release is
        equivalent to selecting a fixed count.  Missing-cost candidates remain
        valid baseline evidence but are never selectable by the new expert.
        """

        details = diagnostics if diagnostics is not None else {}
        details.clear()
        details["planner"] = "exact"

        def fail(reason: str) -> None:
            details["fail_reason"] = reason

        values = tuple(candidates)
        valid = self._valid_set(values, required_units)
        if valid is None:
            fail("invalid_candidates")
            return None
        if len(values) > RISK_BUDGET_MAX_CANDIDATES:
            fail("candidate_limit")
            return None
        if (
            isinstance(max_states, bool)
            or not isinstance(max_states, int)
            or max_states < 1
        ):
            fail("invalid_state_limit")
            return None
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or not 0.0 <= float(epsilon) <= 0.25
        ):
            fail("invalid_epsilon")
            return None
        if (
            not isinstance(lru_plan, ExpectedRecoveryPlan)
            or lru_plan.expert != "lru"
            or not isinstance(reuse_plan, ExpectedRecoveryPlan)
            or reuse_plan.expert != "reuse_recency"
            or lru_plan.total_release_units != required_units
            or reuse_plan.total_release_units != required_units
        ):
            fail("invalid_baseline")
            return None

        unit = values[0].release_units
        if any(
            candidate.release_units != unit
            for plan in (lru_plan, reuse_plan)
            for candidate in plan.candidates
        ):
            fail("heterogeneous_baseline")
            return None
        candidate_features = {
            candidate.content_id: (
                candidate.release_units,
                candidate.reuse_count,
                candidate.clean_seen_count,
                candidate.clean_age,
            )
            for candidate in values
        }
        if any(
            candidate.content_id in candidate_features
            and candidate_features[candidate.content_id]
            != (
                candidate.release_units,
                candidate.reuse_count,
                candidate.clean_seen_count,
                candidate.clean_age,
            )
            for plan in (lru_plan, reuse_plan)
            for candidate in plan.candidates
        ):
            fail("inconsistent_baseline_features")
            return None

        _required, selected_count = valid
        lru_risk = self.risk(lru_plan.candidates)
        reuse_risk = self.risk(reuse_plan.candidates)
        budget = (
            min(lru_risk, reuse_risk) + float(epsilon) * required_units
        )
        details.update(
            {
                "budget": budget,
                "lru_risk": lru_risk,
                "reuse_risk": reuse_risk,
                "lru_loss": self.loss(lru_plan.candidates),
                "reuse_loss": self.loss(reuse_plan.candidates),
                "candidate_count": len(values),
                "select_count": selected_count,
                "frontier_nodes": 1,
            }
        )

        eligible = tuple(
            sorted(
                (
                    candidate
                    for candidate in values
                    if candidate.fallback_cost is not None
                ),
                key=lambda candidate: _stable_id(candidate.content_id),
            )
        )
        details["costed_candidate_count"] = len(eligible)
        if len(eligible) < selected_count:
            fail("insufficient_costed_candidates")
            return None

        frontiers: list[tuple[_RiskBudgetState, ...]] = [
            (_RiskBudgetState(0.0, 0.0, ()),),
            *(() for _ in range(selected_count)),
        ]
        peak_nodes = 1
        for position, candidate in enumerate(eligible, start=1):
            candidate_risk = self.p(candidate) * candidate.release_units
            candidate_loss = candidate_risk * float(candidate.fallback_cost)
            upper = min(position, selected_count)
            for count in range(upper, 0, -1):
                taken = (
                    _RiskBudgetState(
                        state.risk + candidate_risk,
                        state.loss + candidate_loss,
                        (*state.candidates, candidate),
                    )
                    for state in frontiers[count - 1]
                    if state.risk + candidate_risk <= budget
                )
                frontiers[count] = self._prune_risk_budget_states(
                    (*frontiers[count], *taken)
                )
            node_count = sum(len(frontier) for frontier in frontiers)
            peak_nodes = max(peak_nodes, node_count)
            details["frontier_nodes"] = peak_nodes
            if node_count > max_states:
                fail("state_limit")
                return None

        feasible = frontiers[selected_count]
        if not feasible:
            fail("budget_infeasible")
            return None
        best = min(
            feasible,
            key=lambda state: (state.loss, state.risk, state.stable_ids),
        )
        result = ExpectedRecoveryPlan(
            "expected_recovery_cost", best.candidates
        )
        if result.total_release_units != required_units:
            fail("inexact_release")
            return None
        # The DP filters every transition against this exact budget.  Keep an
        # assertion at the boundary so future numeric or pruning changes fail
        # closed instead of silently returning an over-budget action.
        assert best.risk <= budget
        details.update(
            {
                "risk": best.risk,
                "loss": best.loss,
                "fail_reason": None,
            }
        )
        return result

    def plan_risk_budget_greedy(
        self,
        candidates: Iterable[CandidateSnapshot],
        required_units: int,
        lru_plan: ExpectedRecoveryPlan,
        reuse_plan: ExpectedRecoveryPlan,
        epsilon: float,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> ExpectedRecoveryPlan | None:
        """Improve the lower-risk baseline with bounded deterministic swaps.

        The seed is the lower-risk LRU/reuse plan and must be represented
        exactly in the supplied, fully costed frontier.  Each round applies
        the feasible one-for-one replacement with the greatest strict loss
        decrease.  This is intentionally a local online planner; the exact
        Pareto DP remains available through :meth:`plan_risk_budget`.
        """

        details = diagnostics if diagnostics is not None else {}
        details.clear()
        details.update(
            {
                "planner": "greedy_swap",
                "swaps": 0,
                "evaluated_pairs": 0,
            }
        )

        def fail(reason: str) -> None:
            details["fail_reason"] = reason

        values = tuple(candidates)
        valid = self._valid_set(values, required_units)
        if valid is None:
            fail("invalid_candidates")
            return None
        if len(values) > RISK_BUDGET_GREEDY_MAX_CANDIDATES:
            fail("candidate_limit")
            return None
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(float(epsilon))
            or not 0.0 <= float(epsilon) <= 0.25
        ):
            fail("invalid_epsilon")
            return None
        if (
            not isinstance(lru_plan, ExpectedRecoveryPlan)
            or lru_plan.expert != "lru"
            or not isinstance(reuse_plan, ExpectedRecoveryPlan)
            or reuse_plan.expert != "reuse_recency"
            or lru_plan.total_release_units != required_units
            or reuse_plan.total_release_units != required_units
        ):
            fail("invalid_baseline")
            return None

        unit = values[0].release_units
        if any(
            candidate.release_units != unit
            for plan in (lru_plan, reuse_plan)
            for candidate in plan.candidates
        ):
            fail("heterogeneous_baseline")
            return None

        _required, selected_count = valid
        lru_risk = self.risk(lru_plan.candidates)
        reuse_risk = self.risk(reuse_plan.candidates)
        budget = min(lru_risk, reuse_risk) + float(epsilon) * required_units
        details.update(
            {
                "budget": budget,
                "lru_risk": lru_risk,
                "reuse_risk": reuse_risk,
                "lru_loss": self.loss(lru_plan.candidates),
                "reuse_loss": self.loss(reuse_plan.candidates),
                "candidate_count": len(values),
                "select_count": selected_count,
                "frontier_nodes": len(values),
            }
        )

        seed_plan = lru_plan if lru_risk <= reuse_risk else reuse_plan
        details["seed_expert"] = seed_plan.expert
        frontier_by_id = {
            candidate.content_id: candidate for candidate in values
        }
        if any(
            candidate.content_id not in frontier_by_id
            for candidate in seed_plan.candidates
        ):
            fail("seed_not_in_frontier")
            return None
        if any(
            frontier_by_id[candidate.content_id] != candidate
            for candidate in seed_plan.candidates
        ):
            fail("inconsistent_seed_features")
            return None

        selected = tuple(
            sorted(
                (
                    frontier_by_id[candidate.content_id]
                    for candidate in seed_plan.candidates
                ),
                key=lambda candidate: _stable_id(candidate.content_id),
            )
        )
        if any(candidate.fallback_cost is None for candidate in selected):
            fail("seed_missing_cost")
            return None

        eligible = tuple(
            sorted(
                (
                    candidate
                    for candidate in values
                    if candidate.fallback_cost is not None
                ),
                key=lambda candidate: _stable_id(candidate.content_id),
            )
        )
        details["costed_candidate_count"] = len(eligible)
        stable_ids = {
            candidate.content_id: _stable_id(candidate.content_id)
            for candidate in eligible
        }
        risk_contributions: dict[Hashable, float] = {}
        loss_contributions: dict[Hashable, float] = {}
        for candidate in eligible:
            probability = self.p(candidate)
            risk_contributions[candidate.content_id] = (
                probability * candidate.release_units
            )
            assert candidate.fallback_cost is not None
            loss_contributions[candidate.content_id] = (
                probability
                * float(candidate.fallback_cost)
                * candidate.release_units
            )
        current_risk = self.risk(selected)
        current_loss = self.loss(selected)
        assert current_loss is not None
        assert current_risk <= budget

        for _round in range(len(values)):
            selected_ids = {candidate.content_id for candidate in selected}
            unselected = tuple(
                candidate
                for candidate in eligible
                if candidate.content_id not in selected_ids
            )
            best: tuple[
                tuple[Any, ...],
                CandidateSnapshot,
                CandidateSnapshot,
                float,
                float,
            ] | None = None
            for victim in selected:
                victim_risk = risk_contributions[victim.content_id]
                victim_loss = loss_contributions[victim.content_id]
                for candidate in unselected:
                    details["evaluated_pairs"] += 1
                    new_risk = (
                        current_risk
                        - victim_risk
                        + risk_contributions[candidate.content_id]
                    )
                    if new_risk > budget:
                        continue
                    new_loss = (
                        current_loss
                        - victim_loss
                        + loss_contributions[candidate.content_id]
                    )
                    if not new_loss < current_loss:
                        continue
                    loss_decrease = current_loss - new_loss
                    rank = (
                        -loss_decrease,
                        new_risk,
                        stable_ids[candidate.content_id],
                        stable_ids[victim.content_id],
                    )
                    if best is None or rank < best[0]:
                        best = rank, victim, candidate, new_risk, new_loss
            if best is None:
                break
            _rank, victim, candidate, _new_risk, _new_loss = best
            selected = tuple(
                sorted(
                    (
                        candidate,
                        *(
                            item
                            for item in selected
                            if item.content_id != victim.content_id
                        ),
                    ),
                    key=lambda item: stable_ids[item.content_id],
                )
            )
            # Re-anchor incremental totals after the winning swap.  Pair
            # evaluation remains O(1), while subsequent rounds and the final
            # budget assertion retain the planner's full-sum semantics.
            current_risk = self.risk(selected)
            current_loss = self.loss(selected)
            assert current_loss is not None
            assert current_risk <= budget
            details["swaps"] += 1

        result = ExpectedRecoveryPlan("expected_recovery_cost", selected)
        if result.total_release_units != required_units:
            fail("inexact_release")
            return None
        final_risk = self.risk(result.candidates)
        final_loss = self.loss(result.candidates)
        assert final_risk <= budget
        assert final_loss is not None
        details.update(
            {
                "risk": final_risk,
                "loss": final_loss,
                "fail_reason": None,
            }
        )
        return result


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
    mutation_sequence: int | None = None
    request_instance: Hashable | None = None
    online_erc_plan_content_ids: tuple[Hashable, ...] | None = None
    clean_erc_matches_online_erc: bool | None = None
    online_erc_source_safe: bool | None = None
    online_erc_backing_safe: bool | None = None
    online_erc_fallback_sources: tuple[str, ...] | None = None
    online_erc_delta_source_safe: bool | None = None
    online_erc_selected_delta_safe: bool | None = None

    def __post_init__(self) -> None:
        sequence = _integer(self.action_sequence, "action_sequence", minimum=0)
        serial = _integer(self.clean_serial, "clean_serial", minimum=0)
        _set(self, "action_sequence", sequence)
        _set(self, "clean_serial", serial)
        _set(self, "request_id", _name(self.request_id, "request_id"))
        _set(self, "tier", _name(self.tier, "tier").lower())
        selected = _name(self.selected_expert, "selected_expert").lower()
        if selected not in _EXPERTS[:2]:
            raise ValueError("selected_expert must be lru or reuse_recency")
        _set(self, "selected_expert", selected)
        if not isinstance(self.committed_clean, bool):
            raise TypeError("committed_clean must be bool")
        if self.mutation_sequence is not None:
            _set(
                self,
                "mutation_sequence",
                _integer(self.mutation_sequence, "mutation_sequence", minimum=0),
            )
        if self.request_instance is not None:
            _set(self, "request_instance", _content_id(self.request_instance))

        online_ids = self.online_erc_plan_content_ids
        online_flags = (
            self.clean_erc_matches_online_erc,
            self.online_erc_source_safe,
            self.online_erc_backing_safe,
        )
        if online_ids is None:
            if (
                any(flag is not None for flag in online_flags)
                or self.online_erc_fallback_sources is not None
                or self.online_erc_delta_source_safe is not None
                or self.online_erc_selected_delta_safe is not None
            ):
                raise ValueError("online ERC flags require an online ERC plan")
        else:
            online_ids = tuple(_content_id(value) for value in online_ids)
            if not online_ids or len(online_ids) != len(set(online_ids)):
                raise ValueError(
                    "online ERC plan content ids must be non-empty and unique"
                )
            if not all(isinstance(flag, bool) for flag in online_flags):
                raise TypeError("online ERC flags must be bool")
            _set(self, "online_erc_plan_content_ids", online_ids)
            if self.online_erc_fallback_sources is not None:
                sources = tuple(
                    _name(value, "online_erc_fallback_source").lower()
                    for value in self.online_erc_fallback_sources
                )
                if len(sources) != len(online_ids):
                    raise ValueError("online ERC sources must align with plan ids")
                _set(self, "online_erc_fallback_sources", sources)

        plans = tuple(self.plans)
        if len(plans) != 3 or not all(isinstance(plan, ExpectedRecoveryPlan) for plan in plans):
            raise ValueError("plans must contain exactly three plans")
        by_expert = {plan.expert: plan for plan in plans}
        if set(by_expert) != set(_EXPERTS):
            raise ValueError("plans must contain each frozen expert exactly once")
        plans = tuple(by_expert[expert] for expert in _EXPERTS)
        _set(self, "plans", plans)
        if online_ids is not None:
            clean_matches = plans[2].content_ids == online_ids
            if self.clean_erc_matches_online_erc is not clean_matches:
                raise ValueError(
                    "clean/online ERC consistency flag does not match the plans"
                )
            if self.online_erc_source_safe and self.tier != "gpu":
                raise ValueError("online ERC source safety requires the GPU tier")
            if self.online_erc_backing_safe and self.tier != "gpu":
                raise ValueError("online ERC backing safety requires the GPU tier")
            if self.online_erc_source_safe and not self.online_erc_backing_safe:
                raise ValueError("CPU source safety implies backing safety")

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

    @property
    def online_support(self) -> bool:
        return (
            self.clean_erc_matches_online_erc is True
            and self.online_erc_source_safe is True
        )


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
    request_instance: Hashable | None = None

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
        if self.request_instance is not None:
            _set(self, "request_instance", _content_id(self.request_instance))


@dataclass(frozen=True)
class ExpectedRecoveryMutation:
    """One physical cache mutation, whether or not its request committed."""

    mutation_sequence: int
    clean_serial: int
    request_id: str
    tier: str
    path: str
    applied_content_ids: tuple[Hashable, ...]
    applied_release_units: tuple[int, ...]

    def __post_init__(self) -> None:
        _set(
            self,
            "mutation_sequence",
            _integer(self.mutation_sequence, "mutation_sequence", minimum=0),
        )
        _set(
            self,
            "clean_serial",
            _integer(self.clean_serial, "clean_serial", minimum=0),
        )
        _set(self, "request_id", _name(self.request_id, "request_id"))
        _set(self, "tier", _name(self.tier, "tier").lower())
        _set(self, "path", _name(self.path, "path"))
        content_ids = tuple(_content_id(value) for value in self.applied_content_ids)
        release_units = tuple(
            _integer(value, "applied_release_units", minimum=1)
            for value in self.applied_release_units
        )
        if not content_ids or len(content_ids) != len(release_units):
            raise ValueError("applied ids/units must be non-empty and aligned")
        if len(content_ids) != len(set(content_ids)):
            raise ValueError("applied content ids must be unique")
        _set(self, "applied_content_ids", content_ids)
        _set(self, "applied_release_units", release_units)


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


def _request_key(value: ShadowAction | AccessObservation) -> tuple[Any, ...]:
    return value.request_id, _stable_id(value.request_instance)


def _request_is_scored(
    request_id: Any,
    scored_request_ids: frozenset[str] | None,
) -> bool:
    if scored_request_ids is None:
        return True
    if not isinstance(request_id, str):
        return False
    if request_id in scored_request_ids:
        return True
    return any(
        request_id.startswith(f"cmpl-{canonical_id}-")
        for canonical_id in scored_request_ids
    )


def _action_mutation(action: ShadowAction) -> ExpectedRecoveryMutation:
    return ExpectedRecoveryMutation(
        mutation_sequence=(
            action.action_sequence
            if action.mutation_sequence is None
            else action.mutation_sequence
        ),
        clean_serial=action.clean_serial,
        request_id=action.request_id,
        tier=action.tier,
        path="expected_recovery_action",
        applied_content_ids=action.applied_content_ids,
        applied_release_units=action.applied_release_units,
    )


def _action_output_fields(action: ShadowAction) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "action_sequence": action.action_sequence,
        "clean_serial": action.clean_serial,
        "request_id": action.request_id,
        "tier": action.tier,
    }
    if action.online_erc_plan_content_ids is not None:
        baseline_ids = set(action.baseline_plan.content_ids)
        source_by_id = dict(
            zip(
                action.online_erc_plan_content_ids,
                action.online_erc_fallback_sources or (),
                strict=False,
            )
        )
        added_ids = set(action.online_erc_plan_content_ids) - baseline_ids
        added_non_cpu_ids = {
            content_id for content_id in added_ids
            if source_by_id.get(content_id) != "cpu_primary"
        }
        fields.update(
            {
                "online_plan_ids": action.online_erc_plan_content_ids,
                "clean_online_consistent": action.clean_erc_matches_online_erc,
                "source_safe": action.online_erc_source_safe,
                "backing_safe": action.online_erc_backing_safe,
                "online_fallback_sources": action.online_erc_fallback_sources,
                "delta_source_safe": action.online_erc_delta_source_safe,
                "selected_delta_safe": action.online_erc_selected_delta_safe,
                "selected_added_group_count": len(added_ids),
                "selected_added_ids": tuple(sorted(added_ids, key=_stable_id)),
                "selected_added_non_cpu_count": sum(
                    source_by_id.get(content_id) != "cpu_primary"
                    for content_id in added_ids
                ),
                "selected_added_non_cpu_ids": tuple(
                    sorted(added_non_cpu_ids, key=_stable_id)
                ),
                "online_support": action.online_support,
            }
        )
    return fields


def _censor(
    action: ShadowAction,
    reason: str,
    **details: Any,
) -> dict[str, Any]:
    return {**_action_output_fields(action), "reason": reason, **details}


def _evaluate_action(
    action: ShadowAction,
    mutation_max_sequence: Mapping[tuple[str, int, Hashable], int],
    observations_by_serial_content: Mapping[
        tuple[int, Hashable], tuple[AccessObservation, ...]
    ],
    trace_end: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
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
    action_mutation_sequence = (
        action.action_sequence
        if action.mutation_sequence is None
        else action.mutation_sequence
    )
    stale_pre_action_observations = 0

    for serial in range(action.clean_serial, min(deadline, trace_end) + 1):
        converged = tuple(
            content
            for content in pending
            if (
                serial > action.clean_serial
                or mutation_max_sequence.get((action.tier, serial, content), -1)
                > action_mutation_sequence
            )
            and (action.tier, serial, content) in mutation_max_sequence
        )
        for content in converged:
            attributed[content] = 0.0
            modes[content] = "converged_zero"
            pending.remove(content)

        if not pending:
            break
        if serial == action.clean_serial:
            continue
        serial_observations = sorted(
            (
                observed
                for content in pending
                for observed in observations_by_serial_content.get(
                    (serial, content), ()
                )
            ),
            key=_observation_key,
        )
        for observed in serial_observations:
            content = observed.content_id
            if _request_key(observed) == _request_key(action) or content not in pending:
                continue
            candidate = union[content]
            baseline_recompute = (
                content in baseline_ids
                and observed.source == "recompute"
                and observed.access_tier == "gpu"
                and observed.normalized_cost == 1.0
                and candidate.epoch is not None
                and observed.epoch is not None
                and observed.epoch > candidate.epoch
            )
            if (
                candidate.epoch is not None
                and observed.epoch is not None
                and observed.epoch < candidate.epoch
                and observed.source in {"cpu_primary", "ssd_promotion"}
            ):
                # External loads capture their residency epoch at prepare
                # time and may complete after this action was applied.  A
                # lower monotonic generation therefore predates the action;
                # it is not feedback about this action.  Ignore it and keep
                # waiting for a causally eligible observation or maturity.
                stale_pre_action_observations += 1
                continue
            if observed.epoch != candidate.epoch and not baseline_recompute:
                return None, _censor(
                    action,
                    "epoch_mismatch",
                    content_id=content,
                    candidate_epoch=candidate.epoch,
                    observed_epoch=observed.epoch,
                    baseline_member=content in baseline_ids,
                    source=observed.source,
                    access_tier=observed.access_tier,
                )
            if content in baseline_ids:
                if observed.source is None:
                    return None, _censor(action, "missing_source")
                if observed.normalized_cost is None:
                    return None, _censor(action, "missing_cost")
                attributed[content] = observed.normalized_cost
                modes[content] = (
                    "overlap"
                    if memberships[content] > 1
                    else (
                        "factual_recompute"
                        if baseline_recompute
                        else "factual"
                    )
                )
                pending.remove(content)
            else:
                if observed.access_tier != action.tier:
                    return None, _censor(action, "wrong_tier")
                if candidate.fallback_source is None:
                    return None, _censor(action, "missing_source")
                if candidate.fallback_cost is None:
                    return None, _censor(action, "missing_cost")
                attributed[content] = candidate.fallback_cost
                modes[content] = "counterfactual"
                pending.remove(content)
        if not pending:
            break

    if pending:
        if trace_end < deadline:
            return None, _censor(
                action,
                "tail",
                deadline=deadline,
                trace_end=trace_end,
                pending_content_count=len(pending),
                pending_content_ids=tuple(sorted(pending, key=_stable_id)),
            )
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
            **_action_output_fields(action),
            "release_units": action.total_release_units,
            "stale_pre_action_observations": stale_pre_action_observations,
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
    mutations: Iterable[ExpectedRecoveryMutation] = (),
    trace_end_clean_serial: int | None = None,
) -> dict[str, Any]:
    """Evaluate committed exact actions as paired action-level samples."""

    action_values = tuple(actions)
    observation_values = tuple(observations)
    mutation_values = tuple(mutations)
    if not all(isinstance(action, ShadowAction) for action in action_values):
        raise TypeError("actions must contain ShadowAction values")
    if not all(
        isinstance(observation, AccessObservation) for observation in observation_values
    ):
        raise TypeError("observations must contain AccessObservation values")
    if not all(
        isinstance(mutation, ExpectedRecoveryMutation)
        for mutation in mutation_values
    ):
        raise TypeError("mutations must contain ExpectedRecoveryMutation values")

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
    all_mutations = tuple(_action_mutation(action) for action in action_values) + (
        mutation_values
    )
    mutation_sequences = [mutation.mutation_sequence for mutation in all_mutations]
    if len(mutation_sequences) != len(set(mutation_sequences)):
        raise ValueError("mutation_sequence values must be unique")
    mutation_max_sequence: dict[tuple[str, int, Hashable], int] = {}
    for mutation in all_mutations:
        for content in mutation.applied_content_ids:
            key = (mutation.tier, mutation.clean_serial, content)
            mutation_max_sequence[key] = max(
                mutation.mutation_sequence,
                mutation_max_sequence.get(key, -1),
            )
    observations_by_serial_content_lists: dict[
        tuple[int, Hashable], list[AccessObservation]
    ] = defaultdict(list)
    for observation in observed:
        observations_by_serial_content_lists[
            (observation.clean_serial, observation.content_id)
        ].append(observation)
    observations_by_serial_content = {
        key: tuple(values)
        for key, values in observations_by_serial_content_lists.items()
    }
    serials = (action.clean_serial for action in action_values)
    mutation_serials = (mutation.clean_serial for mutation in mutation_values)
    observed_serials = (item.clean_serial for item in observed)
    known_end = max((0, *serials, *mutation_serials, *observed_serials))
    if trace_end_clean_serial is None:
        trace_end = known_end
    else:
        trace_end = _integer(
            trace_end_clean_serial, "trace_end_clean_serial", minimum=0
        )
        if trace_end < known_end:
            raise ValueError("trace_end_clean_serial precedes supplied clean data")

    reasons = (
        "epoch_mismatch",
        "wrong_tier",
        "missing_source",
        "missing_cost",
        "superseded",
        "tail",
        "capacity",
    )
    censors = dict.fromkeys(reasons, 0)
    paired: list[dict[str, Any]] = []
    censored_actions: list[dict[str, Any]] = []
    for action in committed:
        result, censor = _evaluate_action(
            action,
            mutation_max_sequence,
            observations_by_serial_content,
            trace_end,
        )
        if censor is not None:
            censors[censor["reason"]] += 1
            censored_actions.append(censor)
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
    actions_by_sequence = {
        action.action_sequence: action for action in committed
    }
    online_support_paired = tuple(
        result for result in paired if result.get("online_support") is True
    )
    online_support_units = sum(
        result["release_units"] for result in online_support_paired
    )
    online_support_losses = {
        expert: (
            sum(
                result["loss_by_expert"][expert] * result["release_units"]
                for result in online_support_paired
            )
            / online_support_units
            if online_support_units
            else None
        )
        for expert in _EXPERTS
    }
    online_existing = [online_support_losses[expert] for expert in _EXPERTS[:2]]
    online_erc_loss = online_support_losses[_EXPERTS[2]]
    online_best_existing = (
        min(online_existing)
        if all(value is not None for value in online_existing)
        else None
    )
    online_improvement = (
        (online_best_existing - online_erc_loss) / online_best_existing
        if online_best_existing is not None
        and online_erc_loss is not None
        and online_best_existing > 0.0
        else None
    )
    online_support_strict_new = tuple(
        result
        for result in online_support_paired
        if _distance(actions_by_sequence[result["action_sequence"]]) > 0.0
    )
    online_support_cohort = {
        "paired_action_count": len(online_support_paired),
        "paired_request_count": len(
            {result["request_id"] for result in online_support_paired}
        ),
        "strict_new_count": len(online_support_strict_new),
        "strict_new_request_count": len(
            {result["request_id"] for result in online_support_strict_new}
        ),
        "loss_by_expert": online_support_losses,
        "best_existing_loss": online_best_existing,
        "erc_improvement_vs_best_existing": online_improvement,
    }
    backing_support_paired = tuple(
        result
        for result in paired
        if result.get("clean_online_consistent") is True
        and result.get("selected_delta_safe") is True
    )
    backing_units = sum(result["release_units"] for result in backing_support_paired)
    backing_losses = {
        expert: (
            sum(
                result["loss_by_expert"][expert] * result["release_units"]
                for result in backing_support_paired
            ) / backing_units
            if backing_units else None
        )
        for expert in _EXPERTS
    }
    backing_strict = tuple(
        result for result in backing_support_paired
        if _distance(actions_by_sequence[result["action_sequence"]]) > 0.0
    )
    backing_best = (
        min(backing_losses[expert] for expert in _EXPERTS[:2])
        if backing_units else None
    )
    backing_erc = backing_losses[_EXPERTS[2]]
    backing_improvement = (
        (backing_best - backing_erc) / backing_best
        if backing_best is not None and backing_erc is not None and backing_best > 0
        else None
    )
    delta_support_cohort = {
        "paired_action_count": len(backing_support_paired),
        "paired_request_count": len({x["request_id"] for x in backing_support_paired}),
        "strict_new_count": len(backing_strict),
        "strict_new_request_count": len({x["request_id"] for x in backing_strict}),
        "loss_by_expert": backing_losses,
        "best_existing_loss": backing_best,
        "erc_improvement_vs_best_existing": backing_improvement,
    }
    strict_demand = tuple(
        result
        for result in paired
        if result.get("online_plan_ids") is not None
        and _distance(actions_by_sequence[result["action_sequence"]]) > 0.0
    )
    demand_shadow = {
        "strict_action_count": len(strict_demand),
        "strict_request_count": len({x["request_id"] for x in strict_demand}),
        "added_group_count": sum(
            x.get("selected_added_group_count", 0) for x in strict_demand
        ),
        "added_non_cpu_group_count": sum(
            x.get("selected_added_non_cpu_count", 0) for x in strict_demand
        ),
        "max_added_non_cpu_groups": max(
            (x.get("selected_added_non_cpu_count", 0) for x in strict_demand),
            default=0,
        ),
        "unique_non_cpu_content_count": len(
            {
                content_id
                for result in strict_demand
                for content_id in result.get("selected_added_non_cpu_ids", ())
            }
        ),
        "future_reused_action_count": sum(
            any(
                attribution["content_id"]
                in set(result.get("selected_added_non_cpu_ids", ()))
                and attribution["cost"] > 0.0
                for attribution in result["attributions"]
            )
            for result in strict_demand
        ),
    }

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
        "censored_actions": tuple(censored_actions),
        "coverage": coverage,
        "censor_rate": censor_rate,
        "strict_new_count": strict_new_count,
        "weighted_d_min": weighted_d_min,
        "loss_by_expert": loss_by_expert,
        "best_existing_loss": best_existing,
        "erc_improvement_vs_best_existing": improvement,
        "online_support_cohort": online_support_cohort,
        "selected_delta_support_cohort": delta_support_cohort,
        "demand_shadow": demand_shadow,
        "gate": {
            "passes": all(checks.values()),
            "checks": checks,
            "failures": tuple(name for name, passed in checks.items() if not passed),
        },
    }


_EXTRACTION_ERROR_NAMES = (
    "malformed_stream",
    "invalid_namespace",
    "invalid_event",
    "invalid_sequence",
    "sequence_gap",
    "duplicate_snapshot",
    "missing_snapshot",
    "stale_snapshot",
    "discarded_snapshot",
    "plan_unavailable",
    "invalid_snapshot",
    "missing_terminal",
    "stale_terminal",
    "conflicting_terminal",
    "invalid_terminal",
    "invalid_action",
    "invalid_mutation",
    "invalid_observation",
    "conflicting_access",
)


def _empty_extraction_errors() -> dict[str, int]:
    return dict.fromkeys(_EXTRACTION_ERROR_NAMES, 0)


def _is_int(value: Any, *, minimum: int = 0) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= minimum
    )


def _sequence_errors(
    rows: Iterable[Mapping[str, Any]],
    field: str,
) -> tuple[int, int]:
    values = [row.get(field) for row in rows]
    if not values:
        return 0, 0
    if not all(_is_int(value, minimum=1) for value in values):
        return 1, 0
    integers = [int(value) for value in values]
    duplicate = len(integers) != len(set(integers))
    gap = sorted(set(integers)) != list(range(1, max(integers) + 1))
    return int(duplicate), int(gap)


@dataclass(frozen=True)
class _ParsedSnapshot:
    existing_plans: tuple[ExpectedRecoveryPlan, ...]
    erc_plan: ExpectedRecoveryPlan | None
    baseline_expert: str
    online_erc_plan_content_ids: tuple[Hashable, ...] | None = None
    clean_erc_matches_online_erc: bool | None = None
    online_erc_source_safe: bool | None = None
    online_erc_backing_safe: bool | None = None
    online_erc_fallback_sources: tuple[str, ...] | None = None
    online_erc_delta_source_safe: bool | None = None
    online_erc_selected_delta_safe: bool | None = None

    @property
    def plans(self) -> tuple[ExpectedRecoveryPlan, ...] | None:
        if self.erc_plan is None:
            return None
        return (*self.existing_plans, self.erc_plan)


def _parsed_online_output_fields(snapshot: _ParsedSnapshot) -> dict[str, Any]:
    if snapshot.online_erc_plan_content_ids is None:
        return {}
    return {
        "online_plan_ids": snapshot.online_erc_plan_content_ids,
        "clean_online_consistent": snapshot.clean_erc_matches_online_erc,
        "source_safe": snapshot.online_erc_source_safe,
        "backing_safe": snapshot.online_erc_backing_safe,
        "online_fallback_sources": snapshot.online_erc_fallback_sources,
        "delta_source_safe": snapshot.online_erc_delta_source_safe,
        "selected_delta_safe": snapshot.online_erc_selected_delta_safe,
        "online_support": (
            snapshot.clean_erc_matches_online_erc is True
            and snapshot.online_erc_source_safe is True
        ),
    }


def _parse_candidates(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[CandidateSnapshot, ...]:
    return tuple(
        CandidateSnapshot(
            content_id=_name(candidate["content_id_hex"], "content_id_hex"),
            release_units=candidate["release_units"],
            reuse_count=candidate["reuse_count"],
            clean_seen_count=candidate["clean_seen_count"],
            clean_age=candidate["clean_age"],
            lru_event=candidate["lru_event"],
            token_start=candidate["token_start"],
            epoch=candidate.get("epoch"),
            fallback_source=candidate.get("fallback_source"),
            fallback_cost=candidate.get("cost"),
        )
        for candidate in rows
    )


def _parse_snapshot_plans(
    snapshot: Mapping[str, Any],
) -> _ParsedSnapshot:
    candidates = _parse_candidates(snapshot["candidates"])
    by_content = {candidate.content_id: candidate for candidate in candidates}
    if len(by_content) != len(candidates):
        raise ValueError("snapshot candidates must be unique")
    recorded_plans = tuple(snapshot["current_plans"])
    existing_plans = tuple(
        ExpectedRecoveryPlan(
            _name(plan["expert"], "expert"),
            tuple(
                by_content[_name(content_id, "content_id_hex")]
                for content_id in plan["content_ids_hex"]
            ),
        )
        for plan in recorded_plans
    )
    planner = ExpectedRecoveryPlanner()
    valid_set = planner._valid_set(candidates, snapshot["required_units"])
    if valid_set is None:
        raise ValueError("snapshot candidate set is unavailable")
    required_units, _count = valid_set
    baseline_expert = _name(snapshot["baseline_expert"], "baseline_expert")
    if (
        tuple(plan.expert for plan in existing_plans) != _EXPERTS[:2]
        or len(recorded_plans) != 2
        or baseline_expert not in _EXPERTS[:2]
        or any(
            list(plan.release_units) != list(recorded["release_units"])
            for plan, recorded in zip(existing_plans, recorded_plans)
        )
        or any(plan.total_release_units != required_units for plan in existing_plans)
    ):
        raise ValueError("snapshot plans are unavailable")

    erc_plan = planner.plan(
        "expected_recovery_cost",
        candidates,
        required_units,
    )
    if erc_plan is None and not any(
        candidate.fallback_cost is None for candidate in candidates
    ):
        raise ValueError("snapshot plans are unavailable")

    online_erc_plan_content_ids = None
    clean_erc_matches_online_erc = None
    online_erc_source_safe = None
    online_erc_backing_safe = None
    online_erc_fallback_sources = None
    online_erc_delta_source_safe = None
    online_erc_selected_delta_safe = None
    if (
        "online_candidates" in snapshot
        and _name(snapshot["tier"], "tier").lower() == "gpu"
    ):
        online_candidates = _parse_candidates(snapshot["online_candidates"])
        online_by_content = {
            candidate.content_id: candidate for candidate in online_candidates
        }
        if (
            len(online_by_content) != len(online_candidates)
            or set(online_by_content) != set(by_content)
        ):
            raise ValueError(
                "clean and online candidates must describe the same contents"
            )
        immutable_fields = (
            "release_units",
            "lru_event",
            "token_start",
            "epoch",
            "fallback_source",
            "fallback_cost",
        )
        if any(
            any(
                getattr(candidate, field)
                != getattr(online_by_content[content_id], field)
                for field in immutable_fields
            )
            for content_id, candidate in by_content.items()
        ):
            raise ValueError(
                "clean and online candidates must share immutable fields"
            )
        online_plan = planner.plan(
            "expected_recovery_cost",
            online_candidates,
            required_units,
        )
        if online_plan is not None:
            online_erc_plan_content_ids = online_plan.content_ids
            online_erc_fallback_sources = tuple(
                str(candidate.fallback_source) for candidate in online_plan.candidates
            )
            clean_erc_matches_online_erc = (
                erc_plan is not None
                and erc_plan.content_ids == online_plan.content_ids
            )
            online_erc_source_safe = all(
                candidate.fallback_source == "cpu_primary"
                for candidate in online_plan.candidates
            )
            online_erc_backing_safe = all(
                candidate.fallback_source in {"cpu_primary", "ssd_promotion"}
                for candidate in online_plan.candidates
            )
            sources_by_content = {
                candidate.content_id: candidate.fallback_source
                for candidate in online_plan.candidates
            }
            online_ids = set(online_plan.content_ids)
            online_erc_delta_source_safe = all(
                all(
                    sources_by_content[content_id] == "cpu_primary"
                    for content_id in online_ids - set(existing.content_ids)
                )
                for existing in existing_plans
            )
            selected_baseline = next(
                plan for plan in existing_plans
                if plan.expert == baseline_expert
            )
            online_erc_selected_delta_safe = all(
                sources_by_content[content_id] == "cpu_primary"
                for content_id in online_ids - set(selected_baseline.content_ids)
            )
    return _ParsedSnapshot(
        existing_plans=existing_plans,
        erc_plan=erc_plan,
        baseline_expert=baseline_expert,
        online_erc_plan_content_ids=online_erc_plan_content_ids,
        clean_erc_matches_online_erc=clean_erc_matches_online_erc,
        online_erc_source_safe=online_erc_source_safe,
        online_erc_backing_safe=online_erc_backing_safe,
        online_erc_fallback_sources=online_erc_fallback_sources,
        online_erc_delta_source_safe=online_erc_delta_source_safe,
        online_erc_selected_delta_safe=online_erc_selected_delta_safe,
    )


def _reduce_expected_recovery_stream(
    indexed_rows: tuple[tuple[int, Mapping[str, Any]], ...],
    scored_request_ids: frozenset[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    errors = _empty_extraction_errors()
    rows = tuple(row for _index, row in indexed_rows)
    action_rows = tuple(
        row for row in rows if row.get("event") == "expected_recovery_action"
    )
    scored_action_rows = tuple(
        row
        for row in action_rows
        if _request_is_scored(row.get("request_id"), scored_request_ids)
    )
    mutation_rows = tuple(
        row
        for row in rows
        if row.get("event")
        in {"expected_recovery_action", "expected_recovery_mutation"}
    )
    observation_rows = tuple(
        row
        for row in rows
        if row.get("event")
        in {"expected_recovery_access", "expected_recovery_request_terminal"}
    )
    for selected_rows, field in (
        (action_rows, "action_sequence"),
        (mutation_rows, "mutation_sequence"),
        (observation_rows, "observation_sequence"),
    ):
        if not selected_rows or not any(field in row for row in selected_rows):
            continue
        duplicate, gap = _sequence_errors(selected_rows, field)
        errors["invalid_sequence"] += duplicate
        errors["sequence_gap"] += gap

    request_generation: dict[str, int] = defaultdict(int)
    request_active: dict[str, bool] = defaultdict(bool)
    last_terminal: dict[str, tuple[bool, int] | None] = {}
    row_request_key: dict[int, tuple[str, int]] = {}
    terminals: dict[tuple[str, int], tuple[Mapping[str, Any], bool]] = {}
    terminal_serials: list[int] = []
    for index, row in indexed_rows:
        event = row.get("event")
        if event not in {
            "expected_recovery_snapshot",
            "expected_recovery_action",
            "expected_recovery_access",
            "expected_recovery_request_terminal",
        }:
            continue
        request_id_value = row.get("request_id")
        if not isinstance(request_id_value, str) or not request_id_value:
            if event == "expected_recovery_request_terminal":
                errors["invalid_terminal"] += 1
            continue
        request_id = request_id_value
        generation = request_generation[request_id]
        if event == "expected_recovery_access":
            key = (request_id, generation)
            row_request_key[index] = key
            request_active[request_id] = True
            continue
        if event != "expected_recovery_request_terminal":
            if request_active[request_id] or request_id not in last_terminal:
                key = (request_id, generation)
                request_active[request_id] = True
            else:
                # A deferred physical action can be emitted after its clean
                # request terminal.  Snapshot/action rows alone do not prove a
                # reused request id; keep them on the most recently closed
                # request instance until a new access establishes one.
                key = (request_id, generation - 1)
            row_request_key[index] = key
            continue

        valid = (
            isinstance(row.get("commit_allowed"), bool)
            and _is_int(row.get("clean_serial"))
        )
        if request_active[request_id] or request_id not in last_terminal:
            key = (request_id, generation)
        else:
            key = (request_id, generation - 1)
        row_request_key[index] = key
        repeated_terminal = (
            not request_active[request_id] and request_id in last_terminal
        )
        if repeated_terminal:
            current = (
                (bool(row["commit_allowed"]), int(row["clean_serial"]))
                if valid
                else None
            )
            if current is not None and last_terminal[request_id] == current:
                errors["stale_terminal"] += 1
            else:
                errors["conflicting_terminal"] += 1
        if not valid:
            errors["invalid_terminal"] += 1
        elif not repeated_terminal:
            fact = (bool(row["commit_allowed"]), int(row["clean_serial"]))
            last_terminal[request_id] = fact
            if fact[0]:
                terminal_serials.append(fact[1])
        if not repeated_terminal:
            terminals[key] = (row, valid)
            request_generation[request_id] += 1
            request_active[request_id] = False

    snapshots: dict[int, tuple[int, Mapping[str, Any]]] = {}
    duplicate_snapshot_ids: set[int] = set()
    for index, row in indexed_rows:
        if row.get("event") != "expected_recovery_snapshot":
            continue
        snapshot_id = row.get("snapshot_id")
        if not _is_int(snapshot_id, minimum=1):
            errors["invalid_snapshot"] += 1
            continue
        snapshot_id = int(snapshot_id)
        if snapshot_id in snapshots or snapshot_id in duplicate_snapshot_ids:
            errors["duplicate_snapshot"] += 1
            snapshots.pop(snapshot_id, None)
            duplicate_snapshot_ids.add(snapshot_id)
            continue
        snapshots[snapshot_id] = (index, row)

    discarded: set[int] = set()
    for row in rows:
        if row.get("event") != "expected_recovery_discard":
            continue
        snapshot_ids = row.get("snapshot_ids")
        if not isinstance(snapshot_ids, (list, tuple)):
            errors["invalid_snapshot"] += 1
            continue
        for snapshot_id in snapshot_ids:
            if _is_int(snapshot_id, minimum=1):
                discarded.add(int(snapshot_id))
            else:
                errors["invalid_snapshot"] += 1

    missing_terminal_keys: set[tuple[str, int]] = set()
    access_facts: dict[
        tuple[tuple[str, int], str], tuple[Mapping[str, Any], int]
    ] = {}
    conflicting_accesses: set[tuple[tuple[str, int], str]] = set()
    access_contents: dict[tuple[str, int], set[str]] = defaultdict(set)
    for index, row in indexed_rows:
        if row.get("event") != "expected_recovery_access":
            continue
        request_key = row_request_key.get(index)
        content_id = row.get("content_id_hex")
        if request_key is None or not isinstance(content_id, str) or not content_id:
            errors["invalid_observation"] += 1
            continue
        if request_key not in terminals:
            missing_terminal_keys.add(request_key)
        access_contents[request_key].add(content_id)
        key = (request_key, content_id)
        fact = {
            "source": row.get("source"),
            "cost": row.get("cost"),
            "epoch": row.get("epoch"),
            "access_tier": row.get("access_tier"),
        }
        prior = access_facts.get(key)
        if prior is None:
            access_facts[key] = (fact, index)
        elif prior[0] != fact:
            conflicting_accesses.add(key)
    errors["conflicting_access"] += len(conflicting_accesses)

    for request_key, (terminal, valid) in terminals.items():
        if not valid or "complete_content_ids_hex" not in terminal:
            continue
        complete = terminal.get("complete_content_ids_hex")
        if (
            not isinstance(complete, (list, tuple))
            or not all(isinstance(content, str) for content in complete)
            or set(complete) != access_contents.get(request_key, set())
        ):
            errors["stale_terminal"] += 1

    observations: list[AccessObservation] = []
    for (request_key, content_id), (fact, _index) in access_facts.items():
        terminal_fact = terminals.get(request_key)
        if terminal_fact is None or (request_key, content_id) in conflicting_accesses:
            continue
        terminal, valid = terminal_fact
        try:
            observation = AccessObservation(
                clean_serial=int(terminal["clean_serial"]),
                request_id=request_key[0],
                content_id=content_id,
                source=fact["source"],
                normalized_cost=fact["cost"],
                epoch=fact["epoch"],
                access_tier=fact["access_tier"],
                request_instance=request_key[1],
            )
        except (KeyError, TypeError, ValueError):
            errors["invalid_observation"] += 1
            continue
        if valid and terminal.get("commit_allowed") is True:
            observations.append(observation)

    physical_mutations: dict[int, ExpectedRecoveryMutation] = {}
    mutation_by_row: dict[int, ExpectedRecoveryMutation] = {}
    for index, row in indexed_rows:
        if row.get("event") not in {
            "expected_recovery_action",
            "expected_recovery_mutation",
        }:
            continue
        try:
            applied_content_ids = tuple(row["applied_content_ids_hex"])
            if not all(
                isinstance(content_id, str) and content_id
                for content_id in applied_content_ids
            ):
                raise TypeError("applied content ids must be non-empty strings")
            mutation = ExpectedRecoveryMutation(
                mutation_sequence=row["mutation_sequence"],
                clean_serial=row["clean_serial"],
                request_id=row["request_id"],
                tier=row["tier"],
                path=row["path"],
                applied_content_ids=applied_content_ids,
                applied_release_units=tuple(row["applied_release_units"]),
            )
        except (KeyError, TypeError, ValueError):
            errors["invalid_mutation"] += 1
            continue
        if mutation.mutation_sequence in physical_mutations:
            continue
        physical_mutations[mutation.mutation_sequence] = mutation
        mutation_by_row[index] = mutation

    parsed_snapshots: dict[int, _ParsedSnapshot] = {}
    invalid_parsed_snapshots: set[int] = set()
    actions: list[ShadowAction] = []
    missing_cost_action_count = 0
    missing_cost_censored_actions: list[dict[str, Any]] = []
    extracted_action_count = 0
    committed_action_event_count = 0
    used_action_sequences: set[int] = set()
    for index, row in indexed_rows:
        if row.get("event") != "expected_recovery_action":
            continue
        score_action = _request_is_scored(
            row.get("request_id"), scored_request_ids
        )
        valid_action = index in mutation_by_row
        request_key = row_request_key.get(index)
        terminal_fact = terminals.get(request_key) if request_key is not None else None
        if terminal_fact is None:
            if request_key is not None:
                missing_terminal_keys.add(request_key)
            valid_action = False
        elif not terminal_fact[1]:
            valid_action = False
        elif score_action and terminal_fact[0].get("commit_allowed") is True:
            committed_action_event_count += 1

        snapshot_id = row.get("snapshot_id")
        snapshot_record = (
            snapshots.get(int(snapshot_id))
            if _is_int(snapshot_id, minimum=1)
            else None
        )
        if snapshot_record is None:
            errors["missing_snapshot"] += 1
            valid_action = False
        elif int(snapshot_id) in discarded:
            errors["discarded_snapshot"] += 1
            valid_action = False
        else:
            snapshot_index, snapshot = snapshot_record
            snapshot_request_key = row_request_key.get(snapshot_index)
            if (
                snapshot_index >= index
                or snapshot_request_key != request_key
                or snapshot.get("tier") != row.get("tier")
            ):
                errors["stale_snapshot"] += 1
                valid_action = False
            elif (
                int(snapshot_id) not in parsed_snapshots
                and int(snapshot_id) not in invalid_parsed_snapshots
            ):
                try:
                    parsed_snapshots[int(snapshot_id)] = _parse_snapshot_plans(snapshot)
                except (KeyError, TypeError, ValueError):
                    errors["plan_unavailable"] += 1
                    invalid_parsed_snapshots.add(int(snapshot_id))
            if int(snapshot_id) in invalid_parsed_snapshots:
                valid_action = False

        action_sequence = row.get("action_sequence")
        if (
            not _is_int(action_sequence, minimum=1)
            or int(action_sequence) in used_action_sequences
        ):
            errors["invalid_action"] += 1
            valid_action = False
        else:
            used_action_sequences.add(int(action_sequence))

        if not valid_action:
            continue
        if not score_action:
            continue
        extracted_action_count += 1
        terminal, _terminal_valid = terminal_fact
        if terminal.get("commit_allowed") is not True:
            continue
        parsed_snapshot = parsed_snapshots[int(snapshot_id)]
        mutation = mutation_by_row[index]
        plans = parsed_snapshot.plans
        if plans is None:
            try:
                baseline = next(
                    plan
                    for plan in parsed_snapshot.existing_plans
                    if plan.expert == parsed_snapshot.baseline_expert
                )
                if (
                    parsed_snapshot.baseline_expert not in _EXPERTS[:2]
                    or mutation.applied_content_ids != baseline.content_ids
                    or mutation.applied_release_units != baseline.release_units
                ):
                    raise ValueError("invalid missing-cost action")
            except (StopIteration, TypeError, ValueError):
                errors["invalid_action"] += 1
                extracted_action_count -= 1
            else:
                missing_cost_action_count += 1
                missing_cost_censored_actions.append(
                    {
                        "action_sequence": int(action_sequence),
                        "clean_serial": mutation.clean_serial,
                        "request_id": mutation.request_id,
                        "tier": mutation.tier,
                        "reason": "missing_cost",
                        **_parsed_online_output_fields(parsed_snapshot),
                    }
                )
            continue

        try:
            actions.append(
                ShadowAction(
                    action_sequence=int(action_sequence),
                    clean_serial=mutation.clean_serial,
                    request_id=mutation.request_id,
                    tier=mutation.tier,
                    selected_expert=parsed_snapshot.baseline_expert,
                    plans=plans,
                    applied_content_ids=mutation.applied_content_ids,
                    applied_release_units=mutation.applied_release_units,
                    committed_clean=True,
                    mutation_sequence=mutation.mutation_sequence,
                    request_instance=request_key[1],
                    online_erc_plan_content_ids=(
                        parsed_snapshot.online_erc_plan_content_ids
                    ),
                    clean_erc_matches_online_erc=(
                        parsed_snapshot.clean_erc_matches_online_erc
                    ),
                    online_erc_source_safe=(
                        parsed_snapshot.online_erc_source_safe
                    ),
                    online_erc_backing_safe=(
                        parsed_snapshot.online_erc_backing_safe
                    ),
                    online_erc_fallback_sources=(
                        parsed_snapshot.online_erc_fallback_sources
                    ),
                    online_erc_delta_source_safe=(
                        parsed_snapshot.online_erc_delta_source_safe
                    ),
                    online_erc_selected_delta_safe=(
                        parsed_snapshot.online_erc_selected_delta_safe
                    ),
                )
            )
        except (TypeError, ValueError):
            errors["invalid_action"] += 1
            extracted_action_count -= 1

    errors["missing_terminal"] += len(missing_terminal_keys)
    scoring_mutation_sequences = {
        action.mutation_sequence for action in actions
    }
    extra_mutations = tuple(
        mutation
        for sequence, mutation in sorted(physical_mutations.items())
        if sequence not in scoring_mutation_sequences
    )
    trace_end = max(
        (
            0,
            *terminal_serials,
            *(mutation.clean_serial for mutation in physical_mutations.values()),
            *(observation.clean_serial for observation in observations),
        )
    )
    result = evaluate_expected_recovery(
        actions,
        observations,
        mutations=extra_mutations,
        trace_end_clean_serial=trace_end,
    )
    if missing_cost_action_count:
        result["action_count"] += missing_cost_action_count
        result["censors"]["missing_cost"] += missing_cost_action_count
        result["censored_actions"] = tuple(
            sorted(
                (*result["censored_actions"], *missing_cost_censored_actions),
                key=lambda detail: (
                    detail["clean_serial"],
                    detail["action_sequence"],
                    detail["request_id"],
                    detail["tier"],
                ),
            )
        )
        result["coverage"] = result["paired_count"] / result["action_count"]
        result["censor_rate"] = (
            sum(result["censors"].values()) / result["action_count"]
        )
        checks = _gate_checks(result)
        result["gate"] = {
            "passes": all(checks.values()),
            "checks": checks,
            "failures": tuple(name for name, passed in checks.items() if not passed),
        }
    metadata = {
        "snapshot_count": len(snapshots),
        "discarded_snapshot_count": len(discarded),
        "action_event_count": len(scored_action_rows),
        "total_action_event_count": len(action_rows),
        "committed_action_event_count": committed_action_event_count,
        "extracted_action_count": extracted_action_count,
        "mutation_event_count": len(mutation_rows),
        "extraction_errors": errors,
        "trace_end_clean_serial": trace_end,
    }
    return result, metadata


def _gate_checks(result: Mapping[str, Any]) -> dict[str, bool]:
    return {
        "coverage>=0.95": result["coverage"] is not None
        and result["coverage"] >= 0.95,
        "censor_rate<=0.01": result["censor_rate"] is not None
        and result["censor_rate"] <= 0.01,
        "strict_new_count>=64": result["strict_new_count"] >= 64,
        "weighted_d_min>=0.10": result["weighted_d_min"] is not None
        and result["weighted_d_min"] >= 0.10,
        "improvement>=0.05": result["erc_improvement_vs_best_existing"] is not None
        and result["erc_improvement_vs_best_existing"] >= 0.05,
        "capacity_censor==0": result["censors"]["capacity"] == 0,
    }


def _failed_event_result(
    *, action_event_count: int = 0, error_name: str = "malformed_stream"
) -> dict[str, Any]:
    result = evaluate_expected_recovery((), ())
    errors = _empty_extraction_errors()
    errors[error_name] = 1
    checks = dict(result["gate"]["checks"])
    checks.update(
        {
            "extraction_coverage>=0.95": False,
            "extraction_errors==0": False,
        }
    )
    result.update(
        {
            "schema_version": "saver.expected-recovery-shadow.v1",
            "streams": (),
            "sidecar": {
                "stream_count": 0,
                "reset_count": 0,
                "snapshot_count": 0,
                "discarded_snapshot_count": 0,
                "action_event_count": action_event_count,
                "total_action_event_count": action_event_count,
                "committed_action_event_count": 0,
                "extracted_action_count": 0,
                "mutation_event_count": 0,
                "extraction_coverage": 0.0 if action_event_count else None,
                "extraction_errors": errors,
                "ready": False,
                "trace_end_clean_serial": 0,
            },
            "gate": {
                "passes": False,
                "checks": checks,
                "failures": tuple(
                    name for name, passed in checks.items() if not passed
                ),
            },
        }
    )
    return result


def _evaluate_expected_recovery_events(
    events: Iterable[Mapping[str, Any]],
    *,
    scored_request_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    indexed_rows: list[tuple[int, dict[str, Any]]] = []
    errors = _empty_extraction_errors()
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            errors["invalid_event"] += 1
            continue
        row = dict(event)
        indexed_rows.append((index, row))

    streams: dict[
        tuple[str, int, Hashable, int], list[tuple[int, Mapping[str, Any]]]
    ] = defaultdict(list)
    generations: dict[tuple[str, int, Hashable], int] = defaultdict(int)
    reset_count = 0
    invalid_namespace_actions = 0
    known_events = {
        "expected_recovery_snapshot",
        "expected_recovery_action",
        "expected_recovery_mutation",
        "expected_recovery_access",
        "expected_recovery_request_terminal",
        "expected_recovery_discard",
        "expected_recovery_reset",
    }
    for index, row in indexed_rows:
        event = row.get("event")
        if event not in known_events:
            errors["invalid_event"] += 1
            continue
        role = row.get("role")
        pid = row.get("pid")
        segment_id = row.get("segment_id")
        if not (
            _is_int(segment_id, minimum=0)
            or isinstance(segment_id, str)
            and bool(segment_id)
        ):
            segment_id = None
        if (
            not isinstance(role, str)
            or not role
            or not _is_int(pid)
            or segment_id is None
        ):
            errors["invalid_namespace"] += 1
            if event == "expected_recovery_action" and _request_is_scored(
                row.get("request_id"), scored_request_ids
            ):
                invalid_namespace_actions += 1
            continue
        base = (role, int(pid), segment_id)
        generation = generations[base]
        if event == "expected_recovery_reset":
            reset_count += 1
            generations[base] += 1
            continue
        streams[(*base, generation)].append((index, row))

    stream_results: list[
        tuple[tuple[str, int, Hashable, int], dict[str, Any], dict[str, Any]]
    ] = []
    ordered_stream_keys = sorted(
        streams,
        key=lambda key: (key[0], key[1], _stable_id(key[2]), key[3]),
    )
    for stream_key in ordered_stream_keys:
        stream_rows = streams[stream_key]
        result, metadata = _reduce_expected_recovery_stream(
            tuple(stream_rows), scored_request_ids
        )
        stream_results.append((stream_key, result, metadata))

    censors: dict[str, int] = defaultdict(
        int,
        dict.fromkeys(
            (
                "epoch_mismatch",
                "wrong_tier",
                "missing_source",
                "missing_cost",
                "superseded",
                "tail",
                "capacity",
            ),
            0,
        ),
    )
    paired_actions: list[dict[str, Any]] = []
    censored_actions: list[dict[str, Any]] = []
    total_action_count = 0
    paired_count = 0
    strict_new_count = 0
    paired_units = 0
    distance_numerator = 0.0
    loss_numerators = dict.fromkeys(_EXPERTS, 0.0)
    online_support_count = 0
    online_support_request_count = 0
    online_support_strict_new_count = 0
    online_support_strict_new_request_count = 0
    online_support_units = 0
    online_support_loss_numerators = dict.fromkeys(_EXPERTS, 0.0)
    backing_support_count = 0
    backing_support_request_count = 0
    backing_support_strict_new_count = 0
    backing_support_strict_new_request_count = 0
    backing_support_units = 0
    backing_support_loss_numerators = dict.fromkeys(_EXPERTS, 0.0)
    demand_totals = {
        "strict_action_count": 0,
        "strict_request_count": 0,
        "added_group_count": 0,
        "added_non_cpu_group_count": 0,
        "max_added_non_cpu_groups": 0,
        "unique_non_cpu_content_count": 0,
        "future_reused_action_count": 0,
    }
    sidecar_totals = {
        "snapshot_count": 0,
        "discarded_snapshot_count": 0,
        "action_event_count": invalid_namespace_actions,
        "total_action_event_count": invalid_namespace_actions,
        "committed_action_event_count": 0,
        "extracted_action_count": 0,
        "mutation_event_count": 0,
    }
    stream_summaries: list[dict[str, Any]] = []
    trace_end = 0
    for stream_key, result, metadata in stream_results:
        role, pid, segment_id, generation = stream_key
        namespace = {
            "role": role,
            "pid": pid,
            "segment_id": segment_id,
            "generation": generation,
        }
        total_action_count += result["action_count"]
        paired_count += result["paired_count"]
        strict_new_count += result["strict_new_count"]
        stream_paired_units = sum(
            action["release_units"] for action in result["paired_actions"]
        )
        paired_units += stream_paired_units
        if result["weighted_d_min"] is not None:
            distance_numerator += result["weighted_d_min"] * stream_paired_units
        for expert in _EXPERTS:
            if result["loss_by_expert"][expert] is not None:
                loss_numerators[expert] += (
                    result["loss_by_expert"][expert] * stream_paired_units
                )
        for reason, count in result["censors"].items():
            censors[reason] += count
        paired_actions.extend(
            {**action, "producer": namespace}
            for action in result["paired_actions"]
        )
        censored_actions.extend(
            {**action, "producer": namespace}
            for action in result["censored_actions"]
        )
        online_support_strict_new_count += result["online_support_cohort"][
            "strict_new_count"
        ]
        online_support_request_count += result["online_support_cohort"][
            "paired_request_count"
        ]
        online_support_strict_new_request_count += result[
            "online_support_cohort"
        ]["strict_new_request_count"]
        for action in result["paired_actions"]:
            if action.get("online_support") is not True:
                pass
            else:
                online_support_count += 1
                online_support_units += action["release_units"]
                for expert in _EXPERTS:
                    online_support_loss_numerators[expert] += (
                        action["loss_by_expert"][expert] * action["release_units"]
                    )
            if not (
                action.get("clean_online_consistent") is True
                and action.get("selected_delta_safe") is True
            ):
                continue
            backing_support_count += 1
            backing_support_units += action["release_units"]
            for expert in _EXPERTS:
                backing_support_loss_numerators[expert] += (
                    action["loss_by_expert"][expert] * action["release_units"]
                )
        backing_support_request_count += result["selected_delta_support_cohort"][
            "paired_request_count"
        ]
        backing_support_strict_new_count += result["selected_delta_support_cohort"][
            "strict_new_count"
        ]
        backing_support_strict_new_request_count += result[
            "selected_delta_support_cohort"
        ]["strict_new_request_count"]
        for name, total in demand_totals.items():
            value = result["demand_shadow"][name]
            if name == "max_added_non_cpu_groups":
                demand_totals[name] = max(total, value)
            else:
                demand_totals[name] = total + value
        for name in sidecar_totals:
            sidecar_totals[name] += metadata[name]
        for name, count in metadata["extraction_errors"].items():
            errors[name] += count
        trace_end = max(trace_end, metadata["trace_end_clean_serial"])
        stream_summaries.append(
            {
                **namespace,
                "action_count": result["action_count"],
                "paired_count": result["paired_count"],
                "extraction_errors": metadata["extraction_errors"],
            }
        )

    action_event_count = sidecar_totals["action_event_count"]
    extracted_action_count = sidecar_totals["extracted_action_count"]
    coverage = paired_count / total_action_count if total_action_count else None
    censor_count = sum(censors.values())
    censor_rate = censor_count / total_action_count if total_action_count else None
    loss_by_expert = {
        expert: loss_numerators[expert] / paired_units if paired_units else None
        for expert in _EXPERTS
    }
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
    online_support_losses = {
        expert: (
            online_support_loss_numerators[expert] / online_support_units
            if online_support_units
            else None
        )
        for expert in _EXPERTS
    }
    online_existing = [online_support_losses[expert] for expert in _EXPERTS[:2]]
    online_erc_loss = online_support_losses[_EXPERTS[2]]
    online_best_existing = (
        min(online_existing)
        if all(value is not None for value in online_existing)
        else None
    )
    online_improvement = (
        (online_best_existing - online_erc_loss) / online_best_existing
        if online_best_existing is not None
        and online_erc_loss is not None
        and online_best_existing > 0.0
        else None
    )
    backing_losses = {
        expert: (
            backing_support_loss_numerators[expert] / backing_support_units
            if backing_support_units else None
        )
        for expert in _EXPERTS
    }
    backing_best = (
        min(backing_losses[expert] for expert in _EXPERTS[:2])
        if backing_support_units else None
    )
    backing_erc = backing_losses[_EXPERTS[2]]
    backing_improvement = (
        (backing_best - backing_erc) / backing_best
        if backing_best is not None and backing_erc is not None and backing_best > 0
        else None
    )
    result = {
        "experts": _EXPERTS,
        "action_count": total_action_count,
        "paired_count": paired_count,
        "paired_actions": tuple(paired_actions),
        "censors": dict(censors),
        "censored_actions": tuple(censored_actions),
        "coverage": coverage,
        "censor_rate": censor_rate,
        "strict_new_count": strict_new_count,
        "weighted_d_min": distance_numerator / paired_units if paired_units else None,
        "loss_by_expert": loss_by_expert,
        "best_existing_loss": best_existing,
        "erc_improvement_vs_best_existing": improvement,
        "online_support_cohort": {
            "paired_action_count": online_support_count,
            "paired_request_count": online_support_request_count,
            "strict_new_count": online_support_strict_new_count,
            "strict_new_request_count": online_support_strict_new_request_count,
            "loss_by_expert": online_support_losses,
            "best_existing_loss": online_best_existing,
            "erc_improvement_vs_best_existing": online_improvement,
        },
        "selected_delta_support_cohort": {
            "paired_action_count": backing_support_count,
            "paired_request_count": backing_support_request_count,
            "strict_new_count": backing_support_strict_new_count,
            "strict_new_request_count": backing_support_strict_new_request_count,
            "loss_by_expert": backing_losses,
            "best_existing_loss": backing_best,
            "erc_improvement_vs_best_existing": backing_improvement,
        },
        "demand_shadow": demand_totals,
    }
    checks = _gate_checks(result)
    extraction_coverage = (
        extracted_action_count / action_event_count if action_event_count else None
    )
    extraction_clean = not any(errors.values())
    checks["extraction_coverage>=0.95"] = (
        extraction_coverage is not None and extraction_coverage >= 0.95
    )
    checks["extraction_errors==0"] = extraction_clean
    result.update(
        {
            "schema_version": "saver.expected-recovery-shadow.v1",
            "streams": tuple(stream_summaries),
            "sidecar": {
                "stream_count": len(stream_results),
                "reset_count": reset_count,
                **sidecar_totals,
                "extraction_coverage": extraction_coverage,
                "extraction_errors": errors,
                "ready": checks["extraction_coverage>=0.95"] and extraction_clean,
                "trace_end_clean_serial": trace_end,
            },
            "gate": {
                "passes": all(checks.values()),
                "checks": checks,
                "failures": tuple(
                    name for name, passed in checks.items() if not passed
                ),
            },
        }
    )
    return result


def evaluate_expected_recovery_events(
    events: Iterable[Mapping[str, Any]],
    *,
    scored_request_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed reduction of producer- and segment-scoped sidecar events."""

    try:
        scored = (
            None
            if scored_request_ids is None
            else frozenset(
                _name(value, "scored_request_id")
                for value in scored_request_ids
            )
        )
        return _evaluate_expected_recovery_events(
            events, scored_request_ids=scored
        )
    except Exception:  # noqa: BLE001 - the native reducer must never escape
        return _failed_event_result()


__all__ = [
    "AccessObservation",
    "CandidateSnapshot",
    "ExpectedRecoveryMutation",
    "ExpectedRecoveryPlan",
    "ExpectedRecoveryPlanner",
    "ShadowAction",
    "evaluate_expected_recovery",
    "evaluate_expected_recovery_events",
]
