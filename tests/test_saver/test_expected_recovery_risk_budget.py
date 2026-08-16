from __future__ import annotations

import random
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
        ExpectedRecoveryPlan("reuse_recency", candidates[-count:]),
    )


def _reference_greedy_plan(
    candidates: tuple[CandidateSnapshot, ...],
    required_units: int,
    lru: ExpectedRecoveryPlan,
    reuse: ExpectedRecoveryPlan,
    epsilon: float,
) -> tuple[ExpectedRecoveryPlan, dict[str, float | int]]:
    """Retain the original full-recomputation loop as a test oracle."""

    planner = ExpectedRecoveryPlanner()

    def stable_id(candidate: CandidateSnapshot) -> tuple[str, str]:
        return type(candidate.content_id).__name__, repr(candidate.content_id)

    lru_risk = planner.risk(lru.candidates)
    reuse_risk = planner.risk(reuse.candidates)
    budget = min(lru_risk, reuse_risk) + epsilon * required_units
    seed = lru if lru_risk <= reuse_risk else reuse
    by_id = {candidate.content_id: candidate for candidate in candidates}
    selected = tuple(
        sorted(
            (by_id[candidate.content_id] for candidate in seed.candidates),
            key=stable_id,
        )
    )
    eligible = tuple(
        sorted(
            (
                candidate
                for candidate in candidates
                if candidate.fallback_cost is not None
            ),
            key=stable_id,
        )
    )
    current_risk = planner.risk(selected)
    current_loss = planner.loss(selected)
    assert current_loss is not None
    swaps = 0
    evaluated_pairs = 0
    for _round in range(len(candidates)):
        selected_ids = {candidate.content_id for candidate in selected}
        unselected = tuple(
            candidate
            for candidate in eligible
            if candidate.content_id not in selected_ids
        )
        best = None
        for victim in selected:
            for candidate in unselected:
                evaluated_pairs += 1
                proposed = tuple(
                    sorted(
                        (
                            candidate,
                            *(
                                item
                                for item in selected
                                if item.content_id != victim.content_id
                            ),
                        ),
                        key=stable_id,
                    )
                )
                new_risk = planner.risk(proposed)
                if new_risk > budget:
                    continue
                new_loss = planner.loss(proposed)
                assert new_loss is not None
                if not new_loss < current_loss:
                    continue
                rank = (
                    -(current_loss - new_loss),
                    new_risk,
                    stable_id(candidate),
                    stable_id(victim),
                )
                if best is None or rank < best[0]:
                    best = rank, proposed, new_risk, new_loss
        if best is None:
            break
        _rank, selected, current_risk, current_loss = best
        swaps += 1
    return ExpectedRecoveryPlan("expected_recovery_cost", selected), {
        "swaps": swaps,
        "evaluated_pairs": evaluated_pairs,
        "risk": planner.risk(selected),
        "loss": planner.loss(selected),
    }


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
    reuse = ExpectedRecoveryPlan("reuse_recency", (candidates[1],))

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
            ExpectedRecoveryPlan("reuse_recency", (heterogeneous[1],)),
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
        reuse = ExpectedRecoveryPlan("reuse_recency", reuse_members)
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


def test_greedy_risk_budget_matches_full_recomputation_reference() -> None:
    planner = ExpectedRecoveryPlanner()
    rng = random.Random(0x5A7E)

    for case in range(300):
        candidate_count = rng.randint(3, 10)
        select_count = rng.randint(1, min(4, candidate_count - 1))
        candidates = []
        for ordinal in range(candidate_count):
            seen = rng.randint(0, 8)
            candidates.append(
                _candidate(
                    f"case-{case}-candidate-{ordinal}",
                    reuse=rng.randint(0, seen),
                    seen=seen,
                    age=rng.choice((0, 1, 8, 16, 32, 64, 96, 128)),
                    cost=rng.choice((0.0, 0.125, 0.25, 0.5, 0.75, 1.0)),
                )
            )
        rng.shuffle(candidates)
        values = tuple(candidates)
        lru = ExpectedRecoveryPlan(
            "lru", tuple(rng.sample(values, select_count))
        )
        reuse = ExpectedRecoveryPlan(
            "reuse_recency", tuple(rng.sample(values, select_count))
        )
        epsilon = rng.choice((0.0, 0.05, 0.1, 0.25))
        diagnostics: dict[str, object] = {}

        actual = planner.plan_risk_budget_greedy(
            values,
            select_count,
            lru,
            reuse,
            epsilon,
            diagnostics=diagnostics,
        )
        expected, reference = _reference_greedy_plan(
            values, select_count, lru, reuse, epsilon
        )

        assert actual is not None
        assert actual.content_ids == expected.content_ids
        assert diagnostics["swaps"] == reference["swaps"]
        assert diagnostics["evaluated_pairs"] == reference["evaluated_pairs"]
        assert diagnostics["risk"] == reference["risk"]
        assert diagnostics["loss"] == reference["loss"]


def test_greedy_pair_loop_does_not_recompute_full_plan_per_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(
            f"candidate-{ordinal}",
            seen=8 if ordinal < 4 else 7,
            age=0 if ordinal < 4 else 8,
            cost=1.0 if ordinal < 4 else 0.1,
        )
        for ordinal in range(8)
    )
    lru = ExpectedRecoveryPlan("lru", candidates[:4])
    reuse = ExpectedRecoveryPlan("reuse_recency", candidates[:4])
    risk_calls = 0
    loss_calls = 0
    original_risk = planner.risk
    original_loss = planner.loss

    def counted_risk(values):
        nonlocal risk_calls
        risk_calls += 1
        return original_risk(values)

    def counted_loss(values):
        nonlocal loss_calls
        loss_calls += 1
        return original_loss(values)

    monkeypatch.setattr(planner, "risk", counted_risk)
    monkeypatch.setattr(planner, "loss", counted_loss)
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        candidates, 4, lru, reuse, 0.25, diagnostics=diagnostics
    )

    assert result is not None
    assert diagnostics["evaluated_pairs"] > 0  # type: ignore[operator]
    expected_full_sums = 4 + diagnostics["swaps"]  # type: ignore[operator]
    assert risk_calls == expected_full_sums
    assert loss_calls == expected_full_sums
    assert diagnostics["evaluated_pairs"] > risk_calls  # type: ignore[operator]


def test_greedy_incremental_pair_ranking_preserves_stable_ties() -> None:
    planner = ExpectedRecoveryPlanner()
    victim_a = _candidate("victim-a", seen=8, cost=1.0)
    victim_b = _candidate("victim-b", seen=8, cost=1.0)
    candidate_a = _candidate("candidate-a", seen=6, cost=0.1)
    candidate_b = _candidate("candidate-b", seen=6, cost=0.1)
    candidates = (candidate_b, victim_b, candidate_a, victim_a)
    baseline = ExpectedRecoveryPlan("lru", (victim_b, victim_a))
    reuse = ExpectedRecoveryPlan("reuse_recency", (victim_a, victim_b))
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        candidates,
        2,
        baseline,
        reuse,
        0.0125,
        diagnostics=diagnostics,
    )

    assert result is not None
    # Only one higher-risk candidate fits.  Equal objective deltas choose the
    # stable incoming ID first, then the stable victim ID, exactly as before.
    assert result.content_ids == ("candidate-a", "victim-b")
    assert diagnostics["swaps"] == 1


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
        ExpectedRecoveryPlan("reuse_recency", (worse,)),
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
        ExpectedRecoveryPlan("reuse_recency", (baseline,)),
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
        ExpectedRecoveryPlan("reuse_recency", (reuse_candidate,)),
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


def test_greedy_accepts_large_baseline_union_within_planner_limit() -> None:
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        _candidate(
            f"large-{ordinal}",
            reuse=ordinal % 3,
            seen=4,
            age=ordinal,
            cost=0.1 + (ordinal % 5) * 0.1,
        )
        for ordinal in range(96)
    )
    lru = ExpectedRecoveryPlan("lru", candidates[:40])
    reuse = ExpectedRecoveryPlan("reuse_recency", candidates[40:80])
    diagnostics: dict[str, object] = {}

    result = planner.plan_risk_budget_greedy(
        candidates,
        40,
        lru,
        reuse,
        0.05,
        diagnostics=diagnostics,
    )

    assert result is not None
    assert result.total_release_units == 40
    assert diagnostics["candidate_count"] == 96
    assert diagnostics["risk"] <= diagnostics["budget"]  # type: ignore[operator]
