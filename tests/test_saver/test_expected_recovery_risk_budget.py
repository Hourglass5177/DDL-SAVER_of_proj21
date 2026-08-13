from __future__ import annotations

from itertools import combinations, product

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


def test_greedy_risk_budget_is_deterministic_and_never_exceeds_budget() -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(content_id, reuse=reuse, seen=seen, age=age, cost=cost)
        for content_id, reuse, seen, age, cost in (
            ("a", 0, 2, 0, 0.8),
            ("b", 1, 3, 16, 0.2),
            ("c", 0, 0, 48, 0.1),
            ("d", 2, 5, 8, 0.6),
            ("e", 0, 1, 32, 0.3),
        )
    )

    for lru_members, reuse_members in product(
        combinations(candidates, 2), repeat=2
    ):
        lru = ExpectedRecoveryPlan("lru", lru_members)
        reuse = ExpectedRecoveryPlan("reuse_prefix", reuse_members)
        for epsilon in (0.0, 0.05, 0.25):
            forward_diagnostics: dict[str, object] = {}
            reverse_diagnostics: dict[str, object] = {}
            forward = planner.plan_risk_budget_greedy(
                candidates,
                2,
                lru,
                reuse,
                epsilon,
                diagnostics=forward_diagnostics,
            )
            reverse = planner.plan_risk_budget_greedy(
                reversed(candidates),
                2,
                lru,
                reuse,
                epsilon,
                diagnostics=reverse_diagnostics,
            )

            assert forward is not None
            assert reverse is not None
            assert forward.content_ids == reverse.content_ids
            assert forward_diagnostics == reverse_diagnostics
            budget = min(
                planner.risk(lru.candidates),
                planner.risk(reuse.candidates),
            ) + epsilon * 2
            assert forward.total_release_units == 2
            assert planner.risk(forward.candidates) <= budget
            assert forward_diagnostics["planner"] == "greedy_swap"


def test_greedy_risk_budget_returns_seed_when_no_swap_improves_loss() -> None:
    planner = ExpectedRecoveryPlanner()
    seed = _candidate("seed", seen=2, cost=0.1)
    worse = _candidate("worse", seen=2, cost=0.2)
    too_risky = _candidate("too-risky", cost=0.01)
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        (too_risky, worse, seed),
        1,
        ExpectedRecoveryPlan("lru", (seed,)),
        ExpectedRecoveryPlan("reuse_prefix", (worse,)),
        0.0,
        diagnostics=diagnostics,
    )

    assert result is not None
    assert result.content_ids == ("seed",)
    assert diagnostics["swaps"] == 0
    assert diagnostics["evaluated_pairs"] == 2


def test_greedy_risk_budget_swap_finds_simple_optimum() -> None:
    planner = ExpectedRecoveryPlanner()
    seed = _candidate("seed", seen=2, cost=1.0)
    baseline = _candidate("baseline", cost=1.0)
    optimum = _candidate("optimum", cost=0.1)
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        (baseline, optimum, seed),
        1,
        ExpectedRecoveryPlan("lru", (seed,)),
        ExpectedRecoveryPlan("reuse_prefix", (baseline,)),
        0.25,
        diagnostics=diagnostics,
    )

    feasible = tuple(
        candidate
        for candidate in (baseline, optimum, seed)
        if planner.risk((candidate,)) <= diagnostics["budget"]  # type: ignore[operator]
    )
    assert result is not None
    assert result.content_ids == (
        min(feasible, key=lambda candidate: planner.loss((candidate,))).content_id,
    ) == ("optimum",)
    assert diagnostics["swaps"] == 1
    assert diagnostics["loss"] < diagnostics["lru_loss"]  # type: ignore[operator]


@pytest.mark.parametrize("failure", ("missing_cost", "outside_frontier"))
def test_greedy_risk_budget_seed_evidence_fails_closed(failure: str) -> None:
    planner = ExpectedRecoveryPlanner()
    seed = _candidate(
        "seed",
        seen=2,
        cost=None if failure == "missing_cost" else 0.2,
    )
    reuse_candidate = _candidate("reuse", cost=0.5)
    frontier = (
        (seed, reuse_candidate)
        if failure == "missing_cost"
        else (reuse_candidate, _candidate("other", cost=0.1))
    )
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        frontier,
        1,
        ExpectedRecoveryPlan("lru", (seed,)),
        ExpectedRecoveryPlan("reuse_prefix", (reuse_candidate,)),
        0.25,
        diagnostics=diagnostics,
    )

    assert result is None
    assert diagnostics["swaps"] == 0
    assert diagnostics["evaluated_pairs"] == 0
    assert diagnostics["fail_reason"] == (
        "seed_missing_cost"
        if failure == "missing_cost"
        else "seed_not_in_frontier"
    )
