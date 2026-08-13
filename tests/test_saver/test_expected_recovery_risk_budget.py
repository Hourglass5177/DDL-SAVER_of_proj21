from __future__ import annotations

from itertools import combinations

import pytest

from src.saver.engine.expected_recovery import (
    RISK_BUDGET_MAX_CANDIDATES,
    CandidateSnapshot,
    ExpectedRecoveryPlan,
    ExpectedRecoveryPlanner,
)


def _candidate(
    content_id: str,
    *,
    units: int = 1,
    reuse: int = 0,
    seen: int = 0,
    age: int = 0,
    cost: float | None = 1.0,
) -> CandidateSnapshot:
    return CandidateSnapshot(
        content_id,
        units,
        reuse_count=reuse,
        clean_seen_count=seen,
        clean_age=age,
        fallback_source="recompute",
        fallback_cost=cost,
    )


def _baselines(
    candidates: tuple[CandidateSnapshot, ...], count: int
) -> tuple[ExpectedRecoveryPlan, ExpectedRecoveryPlan]:
    return (
        ExpectedRecoveryPlan("lru", candidates[:count]),
        ExpectedRecoveryPlan("reuse_prefix", candidates[-count:]),
    )


@pytest.mark.parametrize("epsilon", (0.0, 0.05, 0.1, 0.25))
def test_risk_budget_dp_matches_small_bruteforce(epsilon: float) -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(content_id, seen=seen, age=age, cost=cost)
        for content_id, seen, age, cost in (
            ("a", 0, 64, 0.9),
            ("b", 1, 32, 0.1),
            ("c", 3, 0, 0.2),
            ("d", 2, 48, 0.7),
            ("e", 0, 16, 0.05),
            ("f", 4, 8, 0.4),
        )
    )
    lru, reuse = _baselines(candidates, 2)
    diagnostics: dict[str, object] = {}

    actual = planner.plan_risk_budget(
        reversed(candidates),
        2,
        lru,
        reuse,
        epsilon,
        diagnostics=diagnostics,
    )

    budget = min(planner.risk(lru.candidates), planner.risk(reuse.candidates)) + (
        epsilon * 2
    )
    feasible = [
        choice
        for choice in combinations(candidates, 2)
        if planner.risk(choice) <= budget
    ]
    if not feasible:
        assert actual is None
        assert diagnostics["fail_reason"] == "budget_infeasible"
        return
    expected = min(
        feasible,
        key=lambda choice: (
            planner.loss(choice),
            planner.risk(choice),
            tuple(
                (type(item.content_id).__name__, repr(item.content_id))
                for item in choice
            ),
        ),
    )
    assert actual is not None
    assert actual.content_ids == tuple(item.content_id for item in expected)
    assert planner.risk(actual.candidates) <= budget
    assert diagnostics["risk"] <= diagnostics["budget"]  # type: ignore[operator]


def test_risk_budget_plan_is_stable_across_input_order() -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(content_id, age=32, cost=0.5) for content_id in ("c", "a", "b")
    )
    baseline = ExpectedRecoveryPlan("lru", (candidates[0],))
    reuse = ExpectedRecoveryPlan("reuse_prefix", (candidates[1],))

    forward = planner.plan_risk_budget(candidates, 1, baseline, reuse, 0.0)
    reverse = planner.plan_risk_budget(reversed(candidates), 1, baseline, reuse, 0.0)

    assert forward is not None
    assert reverse is not None
    assert forward.content_ids == reverse.content_ids == ("a",)


def test_risk_budget_fails_closed_for_missing_cost_and_heterogeneous_units() -> None:
    planner = ExpectedRecoveryPlanner()
    missing = (
        _candidate("a", cost=None),
        _candidate("b", cost=None),
        _candidate("c", cost=0.1),
    )
    lru, reuse = _baselines(missing, 2)
    diagnostics: dict[str, object] = {}

    assert (
        planner.plan_risk_budget(missing, 2, lru, reuse, 0.25, diagnostics=diagnostics)
        is None
    )
    assert diagnostics["fail_reason"] == "insufficient_costed_candidates"

    heterogeneous = (_candidate("a", units=1), _candidate("b", units=2))
    assert (
        planner.plan_risk_budget(
            heterogeneous,
            2,
            ExpectedRecoveryPlan("lru", (heterogeneous[1],)),
            ExpectedRecoveryPlan("reuse_prefix", (heterogeneous[1],)),
            0.1,
        )
        is None
    )


def test_risk_budget_candidate_and_state_limits_fail_closed() -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(f"candidate-{index}", age=index % 64, cost=0.5)
        for index in range(RISK_BUDGET_MAX_CANDIDATES + 1)
    )
    lru, reuse = _baselines(candidates, 1)
    diagnostics: dict[str, object] = {}

    assert (
        planner.plan_risk_budget(
            candidates, 1, lru, reuse, 0.25, diagnostics=diagnostics
        )
        is None
    )
    assert diagnostics["fail_reason"] == "candidate_limit"

    bounded = candidates[:4]
    lru, reuse = _baselines(bounded, 1)
    assert (
        planner.plan_risk_budget(
            bounded,
            1,
            lru,
            reuse,
            0.25,
            max_states=1,
            diagnostics=diagnostics,
        )
        is None
    )
    assert diagnostics["fail_reason"] == "state_limit"
