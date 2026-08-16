from __future__ import annotations

import copy
import inspect
import time

import pytest

from src.saver.engine import expected_recovery
from src.saver.engine.expected_recovery import (
    AccessObservation,
    CandidateSnapshot,
    ExpectedRecoveryMutation,
    ExpectedRecoveryPlan,
    ExpectedRecoveryPlanner,
    ShadowAction,
    evaluate_expected_recovery,
    evaluate_expected_recovery_events,
)

EXPERTS = ("lru", "reuse_recency", "expected_recovery_cost")


def _candidate(
    content: str,
    *,
    units: int = 1,
    reuse: int = 0,
    seen: int | None = None,
    age: int = 0,
    lru: int = 0,
    token: int = 0,
    epoch: int | None = 1,
    source: str | None = "cpu_primary",
    cost: float | None = 0.5,
) -> CandidateSnapshot:
    return CandidateSnapshot(
        content_id=content,
        release_units=units,
        reuse_count=reuse,
        clean_seen_count=reuse if seen is None else seen,
        clean_age=age,
        lru_event=lru,
        token_start=token,
        epoch=epoch,
        fallback_source=source,
        fallback_cost=cost,
    )


def _plans(
    lru: tuple[CandidateSnapshot, ...],
    reuse: tuple[CandidateSnapshot, ...],
    erc: tuple[CandidateSnapshot, ...],
) -> tuple[ExpectedRecoveryPlan, ...]:
    return (
        ExpectedRecoveryPlan("lru", lru),
        ExpectedRecoveryPlan("reuse_recency", reuse),
        ExpectedRecoveryPlan("expected_recovery_cost", erc),
    )


def _action(
    sequence: int,
    serial: int,
    plans: tuple[ExpectedRecoveryPlan, ...],
    *,
    request: str | None = None,
    tier: str = "gpu",
    selected: str = "lru",
    committed: bool = True,
    mutation_sequence: int | None = None,
) -> ShadowAction:
    baseline = next(plan for plan in plans if plan.expert == selected)
    return ShadowAction(
        action_sequence=sequence,
        clean_serial=serial,
        request_id=request or f"action-{sequence}",
        tier=tier,
        selected_expert=selected,
        plans=plans,
        applied_content_ids=baseline.content_ids,
        applied_release_units=baseline.release_units,
        committed_clean=committed,
        mutation_sequence=mutation_sequence,
    )


def _access(
    serial: int,
    content: str,
    *,
    request: str | None = None,
    source: str | None = "cpu_primary",
    cost: float | None = 0.5,
    epoch: int | None = 1,
    tier: str | None = "gpu",
) -> AccessObservation:
    return AccessObservation(
        clean_serial=serial,
        request_id=request or f"request-{serial}-{content}",
        content_id=content,
        source=source,
        normalized_cost=cost,
        epoch=epoch,
        access_tier=tier,
    )


def test_cost_expert_prioritizes_hit_probability_before_recovery_cost() -> None:
    planner = ExpectedRecoveryPlanner()
    hot = _candidate("hot", units=2, reuse=10, seen=10, source="cpu", cost=0.1)
    cold = _candidate("cold", units=2, reuse=0, seen=0, source="recompute", cost=1.0)

    plans = planner.plans((cold, hot), required_units=2)

    assert plans is not None
    assert tuple(plan.expert for plan in plans) == EXPERTS
    assert all(plan.total_release_units == 2 for plan in plans)
    assert plans[2].content_ids == ("cold",)
    assert planner.q(hot) == pytest.approx(11 / 12)
    assert planner.p(hot) == pytest.approx(11 / 12)
    assert planner.erc(hot) == pytest.approx(11 / 120)
    assert planner.p(cold) < planner.p(hot)
    assert planner.erc(cold) > planner.erc(hot)

    cheap = _candidate("cheap", reuse=2, seen=3, age=1, cost=0.1)
    expensive = _candidate("expensive", reuse=2, seen=3, age=1, cost=0.9)
    recent = _candidate(
        "recent", reuse=2, seen=3, age=0, cost=0.1
    )
    tied = planner.plan(
        "expected_recovery_cost", (expensive, cheap, recent), 1
    )

    assert tied is not None
    assert tied.content_ids == ("cheap",)

    fresh_cheap = _candidate(
        "fresh-cheap", reuse=2, seen=3, age=0, cost=0.4
    )
    stale_costly = _candidate(
        "stale-costly", reuse=2, seen=3, age=32, cost=0.5
    )
    product_ranked = planner.plan(
        "expected_recovery_cost", (fresh_cheap, stale_costly), 1
    )

    assert product_ranked is not None
    assert product_ranked.content_ids == ("stale-costly",)


def test_candidate_validation_and_planner_fail_closed() -> None:
    with pytest.raises(ValueError, match="reuse_count"):
        CandidateSnapshot("bad-count", 1, reuse_count=2, clean_seen_count=1)
    for cost in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            _candidate("bad-cost", cost=cost)
    with pytest.raises(TypeError, match="numeric"):
        _candidate("bool-cost", cost=True)

    planner = ExpectedRecoveryPlanner()
    heterogeneous = (_candidate("one", units=1), _candidate("two", units=2))
    assert planner.plans(heterogeneous, required_units=2) is None
    missing = (_candidate("known"), _candidate("missing", cost=None))
    assert planner.plan("expected_recovery_cost", missing, 1) is None
    assert planner.plans(missing, 1) is None


def test_erc_priority_is_frozen_and_input_order_independent() -> None:
    planner = ExpectedRecoveryPlanner()
    low_token = _candidate("low-token", lru=4, token=1, cost=0.4)
    high_token = _candidate("high-token", lru=4, token=8, cost=0.4)
    later_lru = _candidate("later-lru", lru=9, token=99, cost=0.4)

    forward = planner.plan(
        "expected_recovery_cost", (low_token, later_lru, high_token), 1
    )
    reverse = planner.plan(
        "expected_recovery_cost", (high_token, later_lru, low_token), 1
    )

    assert forward is not None and reverse is not None
    assert forward.content_ids == reverse.content_ids == ("high-token",)
    assert planner.priority("expected_recovery_cost", high_token) < planner.priority(
        "expected_recovery_cost", low_token
    )


def test_shadow_action_rejects_apply_and_shared_snapshot_mismatch() -> None:
    shared = _candidate("shared", cost=0.3)
    plans = _plans((shared,), (shared,), (_candidate("erc", cost=0.1),))
    with pytest.raises(ValueError, match="exactly match"):
        ShadowAction(
            1,
            1,
            "action",
            "gpu",
            "lru",
            plans,
            ("wrong",),
            (1,),
            True,
        )

    changed_epoch = _candidate("shared", epoch=2, cost=0.3)
    inconsistent = _plans((shared,), (changed_epoch,), (_candidate("erc", cost=0.1),))
    with pytest.raises(ValueError, match="inconsistent snapshot"):
        _action(2, 2, inconsistent)

    with pytest.raises(ValueError, match="must be lru or reuse_recency"):
        _action(3, 3, plans, selected="expected_recovery_cost")


def test_factual_counterfactual_overlap_and_same_request_isolation() -> None:
    shared = _candidate("shared", cost=0.9)
    factual = _candidate("factual", cost=0.7)
    counter = _candidate("counter", source="recompute", cost=0.8)
    erc_one = _candidate("erc-one", source="recompute", cost=0.1)
    erc_two = _candidate("erc-two", source="ssd", cost=0.2)
    action = _action(
        1,
        10,
        _plans(
            (shared, factual),
            (shared, counter),
            (erc_one, erc_two),
        ),
        request="action-request",
    )
    observations = (
        _access(11, "shared", request="action-request", cost=0.0),
        _access(12, "shared", cost=0.2),
        _access(12, "factual", cost=0.4),
        _access(12, "counter", cost=0.01),
        _access(13, "erc-one", cost=0.99, tier="gpu"),
        _access(13, "erc-two", cost=0.99, tier="gpu"),
    )

    summary = evaluate_expected_recovery((action,), observations)

    assert summary["paired_count"] == 1
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 0.3, "reuse_recency": 0.5, "expected_recovery_cost": 0.15}
    )
    modes = {
        item["content_id"]: item["mode"]
        for item in summary["paired_actions"][0]["attributions"]
    }
    assert modes == {
        "counter": "counterfactual",
        "erc-one": "counterfactual",
        "erc-two": "counterfactual",
        "factual": "factual",
        "shared": "overlap",
    }


def test_64_clean_request_maturity_is_zero_but_short_tail_is_censored() -> None:
    shared = _candidate("never", cost=0.2)
    action = _action(1, 5, _plans((shared,), (shared,), (shared,)))

    mature = evaluate_expected_recovery((action,), (), trace_end_clean_serial=69)
    tail = evaluate_expected_recovery((action,), (), trace_end_clean_serial=68)

    assert mature["paired_count"] == 1
    assert mature["paired_actions"][0]["loss_vector"] == (0.0, 0.0, 0.0)
    assert mature["paired_actions"][0]["attributions"][0]["mode"] == "matured_zero"
    assert tail["paired_count"] == 0
    assert tail["censors"]["tail"] == 1
    assert all(value is None for value in tail["loss_by_expert"].values())
    assert tail["censored_actions"] == (
        {
            "action_sequence": 1,
            "clean_serial": 5,
            "request_id": "action-1",
            "tier": "gpu",
            "reason": "tail",
            "deadline": 69,
            "trace_end": 68,
            "pending_content_count": 1,
            "pending_content_ids": ("never",),
        },
    )


@pytest.mark.parametrize(
    ("plans", "observation", "reason"),
    (
        (
            _plans(
                (_candidate("a"),),
                (_candidate("a"),),
                (_candidate("a"),),
            ),
            _access(2, "a", epoch=2),
            "epoch_mismatch",
        ),
        (
            _plans(
                (_candidate("a"),),
                (_candidate("a"),),
                (_candidate("a"),),
            ),
            _access(2, "a", source=None),
            "missing_source",
        ),
        (
            _plans(
                (_candidate("a"),),
                (_candidate("a"),),
                (_candidate("a"),),
            ),
            _access(2, "a", cost=None),
            "missing_cost",
        ),
        (
            _plans(
                (_candidate("base"),),
                (_candidate("counter", source=None),),
                (_candidate("erc", cost=0.1),),
            ),
            _access(2, "counter", tier="gpu"),
            "missing_source",
        ),
    ),
)
def test_epoch_or_necessary_missing_data_censors_whole_action(
    plans: tuple[ExpectedRecoveryPlan, ...],
    observation: AccessObservation,
    reason: str,
) -> None:
    summary = evaluate_expected_recovery((_action(1, 1, plans),), (observation,))

    assert summary["paired_count"] == 0
    assert summary["censors"][reason] == 1
    assert sum(summary["censors"].values()) == 1
    assert all(value is None for value in summary["loss_by_expert"].values())
    detail = summary["censored_actions"][0]
    assert {
        key: detail[key]
        for key in ("action_sequence", "clean_serial", "request_id", "tier", "reason")
    } == {
        "action_sequence": 1,
        "clean_serial": 1,
        "request_id": "action-1",
        "tier": "gpu",
        "reason": reason,
    }
    if reason == "epoch_mismatch":
        assert detail == {
            "action_sequence": 1,
            "clean_serial": 1,
            "request_id": "action-1",
            "tier": "gpu",
            "reason": "epoch_mismatch",
            "content_id": "a",
            "candidate_epoch": 1,
            "observed_epoch": 2,
            "baseline_member": True,
            "source": "cpu_primary",
            "access_tier": "gpu",
        }


def test_baseline_cross_tier_observation_uses_factual_cost() -> None:
    factual = _candidate("factual")
    reuse = _candidate("reuse")
    erc = _candidate("erc", cost=0.1)
    action = _action(1, 1, _plans((factual,), (reuse,), (erc,)))

    summary = evaluate_expected_recovery(
        (action,),
        (_access(2, "factual", source="cpu_primary", cost=0.4, tier="cpu"),),
        trace_end_clean_serial=65,
    )

    assert summary["paired_count"] == 1
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 0.4, "reuse_recency": 0.0, "expected_recovery_cost": 0.0}
    )
    factual_attribution = next(
        item
        for item in summary["paired_actions"][0]["attributions"]
        if item["content_id"] == "factual"
    )
    assert factual_attribution == {
        "content_id": "factual",
        "mode": "factual",
        "cost": 0.4,
    }


def test_baseline_recompute_accepts_proven_advanced_epoch() -> None:
    factual = _candidate("factual", epoch=7)
    reuse = _candidate("reuse", epoch=7)
    erc = _candidate("erc", epoch=7, cost=0.1)
    action = _action(1, 1, _plans((factual,), (reuse,), (erc,)))

    summary = evaluate_expected_recovery(
        (action,),
        (
            _access(
                2,
                "factual",
                source="recompute",
                cost=1.0,
                epoch=8,
                tier="gpu",
            ),
        ),
        trace_end_clean_serial=65,
    )

    assert summary["paired_count"] == 1
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 1.0, "reuse_recency": 0.0, "expected_recovery_cost": 0.0}
    )
    attribution = next(
        item
        for item in summary["paired_actions"][0]["attributions"]
        if item["content_id"] == "factual"
    )
    assert attribution == {
        "content_id": "factual",
        "mode": "factual_recompute",
        "cost": 1.0,
    }


def test_pre_action_older_epoch_is_skipped_until_causal_feedback() -> None:
    factual = _candidate("factual", epoch=7)
    reuse = _candidate("reuse", epoch=7)
    erc = _candidate("erc", epoch=7, cost=0.1)
    action = _action(1, 1, _plans((factual,), (reuse,), (erc,)))

    summary = evaluate_expected_recovery(
        (action,),
        (
            _access(
                2,
                "factual",
                source="ssd_promotion",
                cost=0.7,
                epoch=6,
                tier="ssd",
            ),
            _access(
                3,
                "factual",
                source="cpu_primary",
                cost=0.4,
                epoch=7,
                tier="cpu",
            ),
        ),
        trace_end_clean_serial=65,
    )

    assert summary["paired_count"] == 1
    assert summary["censors"]["epoch_mismatch"] == 0
    assert summary["paired_actions"][0]["stale_pre_action_observations"] == 1
    assert summary["loss_by_expert"]["lru"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "observation",
    (
        _access(2, "factual", source="recompute", cost=0.9, epoch=8),
        _access(2, "factual", source="recompute", cost=1.0, epoch=6),
        _access(
            2,
            "factual",
            source="cpu_primary",
            cost=1.0,
            epoch=8,
            tier="cpu",
        ),
    ),
)
def test_baseline_epoch_exception_requires_proven_full_recompute(
    observation: AccessObservation,
) -> None:
    factual = _candidate("factual", epoch=7)
    action = _action(1, 1, _plans((factual,), (factual,), (factual,)))

    summary = evaluate_expected_recovery(
        (action,), (observation,), trace_end_clean_serial=65
    )

    assert summary["paired_count"] == 0
    assert summary["censors"]["epoch_mismatch"] == 1


def test_nonbaseline_cross_tier_observation_censors_wrong_tier() -> None:
    baseline = _candidate("baseline")
    wrong_tier = _candidate("wrong-tier")
    erc = _candidate("erc", cost=0.1)
    action = _action(1, 1, _plans((baseline,), (wrong_tier,), (erc,)))

    summary = evaluate_expected_recovery(
        (action,),
        (_access(2, "wrong-tier", tier="cpu"),),
        trace_end_clean_serial=65,
    )

    assert summary["paired_count"] == 0
    assert summary["censors"]["wrong_tier"] == 1


def test_censored_action_does_not_contribute_independence_evidence() -> None:
    plans = _plans(
        (_candidate("lru", epoch=1),),
        (_candidate("reuse", epoch=1),),
        (_candidate("erc", epoch=1),),
    )

    summary = evaluate_expected_recovery(
        (_action(1, 1, plans),),
        (_access(2, "lru", epoch=2),),
        trace_end_clean_serial=65,
    )

    assert summary["paired_count"] == 0
    assert summary["strict_new_count"] == 0
    assert summary["weighted_d_min"] is None


def test_later_action_mutation_converges_one_content_without_losing_pair() -> None:
    old = _action(
        1,
        1,
        _plans(
            (_candidate("old-factual"),),
            (_candidate("shared", cost=0.8),),
            (_candidate("old-erc", cost=0.2),),
        ),
    )
    new = _action(
        2,
        3,
        _plans(
            (_candidate("shared", cost=0.8),),
            (_candidate("new-reuse", cost=0.6),),
            (_candidate("new-erc", cost=0.1),),
        ),
    )
    observations = (
        _access(2, "old-factual", cost=1.0),
        _access(4, "old-erc", cost=0.9),
        _access(4, "shared", cost=0.7),
        _access(4, "new-reuse", cost=0.9),
        _access(4, "new-erc", cost=0.9),
    )

    summary = evaluate_expected_recovery((old, new), observations)

    assert summary["action_count"] == 2
    assert summary["paired_count"] == 2
    assert summary["censors"]["superseded"] == 0
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 0.85, "reuse_recency": 0.3, "expected_recovery_cost": 0.15}
    )
    old_result = summary["paired_actions"][0]
    assert old_result["action_sequence"] == 1
    assert next(
        item
        for item in old_result["attributions"]
        if item["content_id"] == "shared"
    ) == {"content_id": "shared", "mode": "converged_zero", "cost": 0.0}


def test_aborted_action_mutation_converges_old_sample() -> None:
    candidate = _candidate("shared")
    plans = _plans((candidate,), (candidate,), (candidate,))
    old = _action(1, 1, plans)
    aborted = _action(2, 2, plans, committed=False)

    summary = evaluate_expected_recovery(
        (old, aborted), (), trace_end_clean_serial=65
    )

    assert summary["action_count"] == 1
    assert summary["paired_count"] == 1
    assert summary["censors"]["superseded"] == 0
    assert summary["paired_actions"][0]["attributions"] == (
        {"content_id": "shared", "mode": "converged_zero", "cost": 0.0},
    )


def test_generic_mutation_converges_old_sample() -> None:
    candidate = _candidate("shared")
    action = _action(1, 1, _plans((candidate,), (candidate,), (candidate,)))
    mutation = ExpectedRecoveryMutation(
        mutation_sequence=2,
        clean_serial=2,
        request_id="physical",
        tier="gpu",
        path="native",
        applied_content_ids=("shared",),
        applied_release_units=(1,),
    )

    summary = evaluate_expected_recovery(
        (action,), (), mutations=(mutation,), trace_end_clean_serial=65
    )

    assert summary["paired_count"] == 1
    assert summary["censors"]["superseded"] == 0
    assert summary["paired_actions"][0]["attributions"] == (
        {"content_id": "shared", "mode": "converged_zero", "cost": 0.0},
    )


def test_reuse_before_mutation_keeps_factual_attribution() -> None:
    candidate = _candidate("shared")
    action = _action(1, 1, _plans((candidate,), (candidate,), (candidate,)))
    mutation = ExpectedRecoveryMutation(
        mutation_sequence=2,
        clean_serial=3,
        request_id="physical",
        tier="gpu",
        path="native",
        applied_content_ids=("shared",),
        applied_release_units=(1,),
    )

    summary = evaluate_expected_recovery(
        (action,), (_access(2, "shared", cost=0.4),), mutations=(mutation,)
    )

    assert summary["paired_actions"][0]["attributions"] == (
        {"content_id": "shared", "mode": "overlap", "cost": 0.4},
    )


def test_same_serial_mutation_converges_only_when_sequence_is_later() -> None:
    candidate = _candidate("shared")
    action = _action(
        10,
        1,
        _plans((candidate,), (candidate,), (candidate,)),
        mutation_sequence=20,
    )

    def mutation(sequence: int) -> ExpectedRecoveryMutation:
        return ExpectedRecoveryMutation(
            mutation_sequence=sequence,
            clean_serial=1,
            request_id=f"mutation-{sequence}",
            tier="gpu",
            path="native",
            applied_content_ids=("shared",),
            applied_release_units=(1,),
        )

    before = evaluate_expected_recovery(
        (action,), (), mutations=(mutation(19),), trace_end_clean_serial=65
    )
    after = evaluate_expected_recovery(
        (action,), (), mutations=(mutation(21),), trace_end_clean_serial=65
    )

    assert before["paired_actions"][0]["attributions"][0]["mode"] == "matured_zero"
    assert after["paired_actions"][0]["attributions"][0]["mode"] == "converged_zero"


def test_actions_are_statistical_samples_and_losses_are_unit_weighted() -> None:
    one = _candidate("one", units=1)
    three = _candidate("three", units=3)
    first = _action(1, 1, _plans((one,), (one,), (one,)))
    second = _action(2, 3, _plans((three,), (three,), (three,)))

    summary = evaluate_expected_recovery(
        (first, second),
        (_access(2, "one", cost=1.0), _access(4, "three", cost=0.0)),
    )

    assert summary["paired_count"] == 2
    assert len(summary["paired_actions"]) == 2
    assert summary["loss_by_expert"] == pytest.approx(dict.fromkeys(EXPERTS, 0.25))
    assert summary["strict_new_count"] == 0


def test_new_expert_distance_uses_release_unit_overlap() -> None:
    shared = _candidate("shared")
    incumbent = _candidate("incumbent")
    novel = _candidate("novel", cost=0.2)
    action = _action(
        1,
        1,
        _plans((shared, incumbent), (shared, incumbent), (shared, novel)),
    )

    summary = evaluate_expected_recovery(
        (action,), (), trace_end_clean_serial=65
    )

    assert summary["strict_new_count"] == 1
    assert summary["weighted_d_min"] == pytest.approx(0.5)


def test_gate_requires_complete_readiness_and_can_pass() -> None:
    actions = []
    observations = []
    for index in range(64):
        serial = index * 2 + 1
        lru = _candidate(f"lru-{index}", cost=1.0)
        reuse = _candidate(f"reuse-{index}", cost=0.8)
        erc = _candidate(f"erc-{index}", cost=0.1)
        actions.append(_action(index, serial, _plans((lru,), (reuse,), (erc,))))
        observations.extend(
            (
                _access(serial + 1, lru.content_id, cost=1.0),
                _access(serial + 1, reuse.content_id, cost=0.0),
                _access(serial + 1, erc.content_id, cost=0.0),
            )
        )

    ready = evaluate_expected_recovery(reversed(actions), reversed(observations))
    insufficient = evaluate_expected_recovery((), ())

    assert ready["strict_new_count"] == 64
    assert ready["coverage"] == 1.0
    assert ready["censor_rate"] == 0.0
    assert ready["censors"]["capacity"] == 0
    assert ready["weighted_d_min"] == 1.0
    assert ready["erc_improvement_vs_best_existing"] == pytest.approx(0.875)
    assert ready["gate"]["passes"] is True
    assert ready["gate"]["failures"] == ()
    assert insufficient["gate"]["passes"] is False
    assert "strict_new_count>=64" in insufficient["gate"]["failures"]


def test_evaluation_is_deterministic_under_input_permutation() -> None:
    actions = (
        _action(
            2,
            3,
            _plans(
                (_candidate("d"),),
                (_candidate("e", cost=0.4),),
                (_candidate("f", cost=0.2),),
            ),
        ),
        _action(
            1,
            1,
            _plans(
                (_candidate("a"),),
                (_candidate("b", cost=0.4),),
                (_candidate("c", cost=0.2),),
            ),
        ),
    )
    observations = (
        _access(4, "f"),
        _access(2, "b"),
        _access(4, "d"),
        _access(2, "a"),
        _access(4, "e"),
        _access(2, "c"),
    )

    forward = evaluate_expected_recovery(actions, observations)
    reverse = evaluate_expected_recovery(reversed(actions), reversed(observations))

    assert forward == reverse
    assert tuple(result["action_sequence"] for result in forward["paired_actions"]) == (
        1,
        2,
    )


def test_10k_overlapping_actions_do_not_regress_to_quadratic_runtime() -> None:
    candidate = _candidate("shared")
    plans = _plans((candidate,), (candidate,), (candidate,))
    actions = tuple(
        _action(index, 1, plans, request=f"request-{index}")
        for index in range(1, 10_001)
    )

    started = time.perf_counter()
    summary = evaluate_expected_recovery(
        actions, (), trace_end_clean_serial=65
    )
    elapsed = time.perf_counter() - started

    assert summary["censors"]["superseded"] == 0
    assert summary["paired_count"] == 10_000
    assert summary["paired_actions"][0]["attributions"][0]["mode"] == (
        "converged_zero"
    )
    assert summary["paired_actions"][-1]["attributions"][0]["mode"] == (
        "matured_zero"
    )
    assert elapsed < 8.0


def test_public_surface_and_source_have_no_runtime_selector_dependencies() -> None:
    source = inspect.getsource(expected_recovery).lower()

    assert expected_recovery.__all__ == [
        "AccessObservation",
        "CandidateSnapshot",
        "ExpectedRecoveryMutation",
        "ExpectedRecoveryPlan",
        "ExpectedRecoveryPlanner",
        "ShadowAction",
        "evaluate_expected_recovery",
        "evaluate_expected_recovery_events",
    ]
    assert "regret2" not in source
    assert "vllm" not in source
    assert "torch" not in source


def _sidecar_fixture() -> list[dict[str, object]]:
    candidates = [
        {
            "content_id_hex": content,
            "release_units": 1,
            "reuse_count": reuse,
            "clean_seen_count": seen,
            "clean_age": 0,
            "lru_event": lru,
            "token_start": 0,
            "epoch": 1,
            "fallback_source": source,
            "cost": cost,
        }
        for content, reuse, seen, lru, source, cost in (
            ("aa", 1, 1, 1, "cpu_primary", 0.8),
            ("bb", 0, 1, 2, "ssd_promotion", 0.6),
            ("cc", 0, 1, 3, "cpu_primary", 0.1),
        )
    ]
    rows: list[dict[str, object]] = [
        {
            "event": "expected_recovery_snapshot",
            "snapshot_id": 1,
            "request_id": "action",
            "tier": "gpu",
            "required_units": 1,
            "baseline_expert": "lru",
            "candidates": candidates,
            "current_plans": [
                {
                    "expert": "lru",
                    "content_ids_hex": ["aa"],
                    "release_units": [1],
                },
                {
                    "expert": "reuse_recency",
                    "content_ids_hex": ["bb"],
                    "release_units": [1],
                },
            ],
        },
        {
            "event": "expected_recovery_action",
            "snapshot_id": 1,
            "action_sequence": 1,
            "mutation_sequence": 1,
            "clean_serial": 1,
            "request_id": "action",
            "tier": "gpu",
            "path": "gpu_native",
            "applied_content_ids_hex": ["aa"],
            "applied_release_units": [1],
        },
        {
            "event": "expected_recovery_request_terminal",
            "request_id": "action",
            "commit_allowed": True,
            "clean_serial": 1,
        },
    ]
    for content, source, cost in (
        ("aa", "cpu_primary", 0.8),
        ("bb", "gpu_primary", 0.0),
        ("cc", "gpu_primary", 0.0),
    ):
        rows.append(
            {
                "event": "expected_recovery_access",
                "request_id": "feedback",
                "content_id_hex": content,
                "source": source,
                "cost": cost,
                "epoch": 1,
                "access_tier": "gpu",
            }
        )
    rows.extend(
        (
            {
                "event": "expected_recovery_request_terminal",
                "request_id": "feedback",
                "commit_allowed": True,
                "clean_serial": 2,
            },
            {
                "event": "expected_recovery_request_terminal",
                "request_id": "end",
                "commit_allowed": True,
                "clean_serial": 65,
            },
        )
    )
    observation_sequence = 0
    for row in rows:
        row.update(role="scheduler", pid=101, segment_id="segment-a")
        if row["event"] in {
            "expected_recovery_access",
            "expected_recovery_request_terminal",
        }:
            observation_sequence += 1
            row["observation_sequence"] = observation_sequence
    return rows


def test_native_sidecar_events_build_one_strict_paired_action() -> None:
    result = evaluate_expected_recovery_events(_sidecar_fixture())

    assert result["sidecar"]["ready"] is True
    assert result["sidecar"]["extraction_coverage"] == 1.0
    assert result["paired_count"] == 1
    assert result["strict_new_count"] == 1
    assert result["loss_by_expert"] == pytest.approx(
        {"lru": 0.8, "reuse_recency": 0.6, "expected_recovery_cost": 0.1}
    )
    assert result["online_support_cohort"] == {
        "paired_action_count": 0,
        "paired_request_count": 0,
        "strict_new_count": 0,
        "strict_new_request_count": 0,
        "loss_by_expert": dict.fromkeys(EXPERTS),
        "best_existing_loss": None,
        "erc_improvement_vs_best_existing": None,
    }
    assert "online_plan_ids" not in result["paired_actions"][0]


def test_online_equivalent_plan_and_online_support_cohort_are_fail_closed() -> None:
    streams = []
    for offset, mode in enumerate(("supported", "unsafe", "different", "censored")):
        rows = _sidecar_fixture()
        for row in rows:
            row["pid"] = 200 + offset
        snapshot = next(
            row for row in rows if row["event"] == "expected_recovery_snapshot"
        )
        online_candidates = copy.deepcopy(snapshot["candidates"])
        if mode == "unsafe":
            online_candidates[1]["clean_age"] = 256
        elif mode == "different":
            online_candidates[0]["clean_age"] = 512
        snapshot["online_candidates"] = online_candidates
        if mode == "censored":
            factual = next(
                row
                for row in rows
                if row.get("event") == "expected_recovery_access"
                and row.get("content_id_hex") == "aa"
            )
            factual["epoch"] = 2
        streams.extend(rows)

    result = evaluate_expected_recovery_events(streams)

    assert result["action_count"] == 4
    assert result["paired_count"] == 3
    assert result["censors"]["epoch_mismatch"] == 1
    by_pid = {
        action["producer"]["pid"]: action for action in result["paired_actions"]
    }
    assert by_pid[200]["online_plan_ids"] == ("cc",)
    assert by_pid[200]["clean_online_consistent"] is True
    assert by_pid[200]["source_safe"] is True
    assert by_pid[200]["backing_safe"] is True
    assert by_pid[200]["delta_source_safe"] is True
    assert by_pid[200]["selected_delta_safe"] is True
    assert by_pid[200]["online_support"] is True
    assert by_pid[201]["source_safe"] is False
    assert by_pid[201]["backing_safe"] is True
    assert by_pid[201]["delta_source_safe"] is False
    assert by_pid[201]["selected_delta_safe"] is False
    assert by_pid[201]["online_support"] is False
    assert by_pid[202]["online_plan_ids"] == ("aa",)
    assert by_pid[202]["clean_online_consistent"] is False
    assert by_pid[202]["online_support"] is False

    censored = result["censored_actions"][0]
    assert censored["producer"]["pid"] == 203
    assert censored["online_support"] is True
    assert censored["reason"] == "epoch_mismatch"
    cohort = result["online_support_cohort"]
    assert cohort["paired_action_count"] == 1
    assert cohort["paired_request_count"] == 1
    assert cohort["strict_new_count"] == 1
    assert cohort["strict_new_request_count"] == 1
    assert cohort["loss_by_expert"] == pytest.approx(
        {"lru": 0.8, "reuse_recency": 0.6, "expected_recovery_cost": 0.1}
    )
    assert cohort["best_existing_loss"] == pytest.approx(0.6)
    assert cohort["erc_improvement_vs_best_existing"] == pytest.approx(5 / 6)


def test_online_candidates_must_share_the_clean_immutable_snapshot() -> None:
    rows = _sidecar_fixture()
    snapshot = next(
        row for row in rows if row["event"] == "expected_recovery_snapshot"
    )
    online_candidates = copy.deepcopy(snapshot["candidates"])
    online_candidates[-1]["content_id_hex"] = "dd"
    snapshot["online_candidates"] = online_candidates

    result = evaluate_expected_recovery_events(rows)

    assert result["paired_count"] == 0
    assert result["sidecar"]["extraction_errors"]["plan_unavailable"] == 1
    assert result["gate"]["passes"] is False


def test_native_sidecar_scores_only_manifest_request_ids() -> None:
    rows = _sidecar_fixture()
    for row in rows:
        if row.get("request_id") == "action":
            row["request_id"] = "cmpl-canonical-action-0-deadbeef"

    scored = evaluate_expected_recovery_events(
        rows, scored_request_ids={"canonical-action"}
    )
    warmup_only = evaluate_expected_recovery_events(
        rows, scored_request_ids={"different-action"}
    )
    no_scored_windows = evaluate_expected_recovery_events(
        rows, scored_request_ids=set()
    )

    assert scored["action_count"] == 1
    assert scored["sidecar"]["action_event_count"] == 1
    assert scored["sidecar"]["total_action_event_count"] == 1
    assert warmup_only["action_count"] == 0
    assert warmup_only["sidecar"]["action_event_count"] == 0
    assert warmup_only["sidecar"]["total_action_event_count"] == 1
    assert no_scored_windows["action_count"] == 0


def test_native_sidecar_conflicting_access_fails_closed() -> None:
    rows = _sidecar_fixture()
    conflict = next(
        dict(row)
        for row in rows
        if row.get("event") == "expected_recovery_access"
        and row.get("content_id_hex") == "aa"
    )
    conflict["cost"] = 0.2
    terminal_index = next(
        index
        for index, row in enumerate(rows)
        if row.get("event") == "expected_recovery_request_terminal"
        and row.get("request_id") == "feedback"
    )
    rows.insert(terminal_index, conflict)
    observation_sequence = 0
    for row in rows:
        if row["event"] in {
            "expected_recovery_access",
            "expected_recovery_request_terminal",
        }:
            observation_sequence += 1
            row["observation_sequence"] = observation_sequence

    result = evaluate_expected_recovery_events(rows)

    assert result["sidecar"]["ready"] is False
    assert result["sidecar"]["extraction_errors"]["conflicting_access"] == 1
    assert result["gate"]["passes"] is False


def test_action_keeps_physical_serial_when_terminal_is_delayed() -> None:
    rows = _sidecar_fixture()
    action = next(row for row in rows if row["event"] == "expected_recovery_action")
    action["clean_serial"] = 5
    feedback_terminal = next(
        row
        for row in rows
        if row["event"] == "expected_recovery_request_terminal"
        and row["request_id"] == "feedback"
    )
    feedback_terminal["clean_serial"] = 6
    rows[-1]["clean_serial"] = 69

    result = evaluate_expected_recovery_events(rows)

    assert result["paired_count"] == 1
    assert result["paired_actions"][0]["clean_serial"] == 5


def test_missing_action_terminal_is_an_explicit_extraction_error() -> None:
    rows = [
        row
        for row in _sidecar_fixture()
        if not (
            row["event"] == "expected_recovery_request_terminal"
            and row["request_id"] == "action"
        )
    ]

    result = evaluate_expected_recovery_events(rows)

    assert result["sidecar"]["action_event_count"] == 1
    assert result["sidecar"]["extracted_action_count"] == 0
    assert result["sidecar"]["extraction_coverage"] == 0.0
    assert result["sidecar"]["extraction_errors"]["missing_terminal"] == 1
    assert result["gate"]["passes"] is False


def test_generic_mutation_event_converges_affected_content() -> None:
    rows = _sidecar_fixture()
    action_index = next(
        index
        for index, row in enumerate(rows)
        if row["event"] == "expected_recovery_action"
    )
    rows.insert(
        action_index + 1,
        {
            "event": "expected_recovery_mutation",
            "role": "scheduler",
            "pid": 101,
            "segment_id": "segment-a",
            "mutation_sequence": 2,
            "clean_serial": 2,
            "request_id": "native-mutation",
            "tier": "gpu",
            "path": "native",
            "applied_content_ids_hex": ["aa"],
            "applied_release_units": [1],
        },
    )

    result = evaluate_expected_recovery_events(rows)

    assert result["paired_count"] == 1
    assert result["censors"]["superseded"] == 0
    assert result["loss_by_expert"] == pytest.approx(
        {"lru": 0.0, "reuse_recency": 0.6, "expected_recovery_cost": 0.1}
    )
    assert next(
        item
        for item in result["paired_actions"][0]["attributions"]
        if item["content_id"] == "aa"
    ) == {"content_id": "aa", "mode": "converged_zero", "cost": 0.0}


def test_missing_candidate_cost_is_scoring_censor_not_extraction_error() -> None:
    rows = _sidecar_fixture()
    snapshot = next(
        row for row in rows if row["event"] == "expected_recovery_snapshot"
    )
    snapshot["candidates"][1]["cost"] = None

    result = evaluate_expected_recovery_events(rows)

    assert result["action_count"] == 1
    assert result["paired_count"] == 0
    assert result["censors"]["missing_cost"] == 1
    assert result["censored_actions"][0]["reason"] == "missing_cost"
    assert result["censored_actions"][0]["action_sequence"] == 1
    assert result["sidecar"]["extracted_action_count"] == 1
    assert result["sidecar"]["extraction_coverage"] == 1.0
    assert result["sidecar"]["extraction_errors"]["plan_unavailable"] == 0
    assert result["sidecar"]["ready"] is True
    assert result["gate"]["checks"]["censor_rate<=0.01"] is False


def test_missing_cost_warmup_actions_remain_within_original_gate() -> None:
    rows = []
    for index in range(548):
        stream = _sidecar_fixture()
        for row in stream:
            row["pid"] = 1_000 + index
        if index < 2:
            snapshot = next(
                row
                for row in stream
                if row["event"] == "expected_recovery_snapshot"
            )
            snapshot["candidates"][1]["cost"] = None
        rows.extend(stream)

    result = evaluate_expected_recovery_events(rows)

    assert result["action_count"] == 548
    assert result["paired_count"] == 546
    assert result["censors"]["missing_cost"] == 2
    assert len(result["censored_actions"]) == 2
    assert result["coverage"] == pytest.approx(546 / 548)
    assert result["censor_rate"] == pytest.approx(2 / 548)
    assert not any(result["sidecar"]["extraction_errors"].values())
    assert result["gate"]["checks"]["censor_rate<=0.01"] is True
    assert result["gate"]["passes"] is True


def test_structurally_unavailable_plan_remains_extraction_error() -> None:
    rows = _sidecar_fixture()
    snapshot = next(
        row for row in rows if row["event"] == "expected_recovery_snapshot"
    )
    snapshot["current_plans"][0]["release_units"] = [2]

    result = evaluate_expected_recovery_events(rows)

    assert result["action_count"] == 0
    assert result["sidecar"]["extracted_action_count"] == 0
    assert result["sidecar"]["extraction_errors"]["plan_unavailable"] == 1


def test_post_terminal_deferred_action_reuses_closed_request_instance() -> None:
    rows = _sidecar_fixture()
    snapshot = next(
        row for row in rows if row["event"] == "expected_recovery_snapshot"
    )
    action = next(row for row in rows if row["event"] == "expected_recovery_action")
    rows.remove(snapshot)
    rows.remove(action)
    terminal_index = next(
        index
        for index, row in enumerate(rows)
        if row["event"] == "expected_recovery_request_terminal"
        and row["request_id"] == "action"
    )
    snapshot["clean_serial"] = 5
    snapshot["path"] = "ssd_reservation"
    action["clean_serial"] = 5
    action["path"] = "ssd_reservation"
    rows[terminal_index + 1 : terminal_index + 1] = [snapshot, action]
    rows[-1]["clean_serial"] = 69

    result = evaluate_expected_recovery_events(rows)

    assert result["action_count"] == 1
    assert result["paired_count"] == 1
    assert result["paired_actions"][0]["clean_serial"] == 5
    assert result["sidecar"]["extraction_errors"]["missing_terminal"] == 0


def test_same_local_ids_are_isolated_across_producers() -> None:
    first = _sidecar_fixture()
    second = _sidecar_fixture()
    for row in second:
        row["role"] = "worker"
        row["pid"] = 202
    snapshot = next(
        row for row in second if row["event"] == "expected_recovery_snapshot"
    )
    snapshot["required_units"] = 3
    for candidate in snapshot["candidates"]:
        candidate["release_units"] = 3
    for plan in snapshot["current_plans"]:
        plan["release_units"] = [3]
    action = next(row for row in second if row["event"] == "expected_recovery_action")
    action["applied_release_units"] = [3]
    factual = next(
        row
        for row in second
        if row["event"] == "expected_recovery_access"
        and row["content_id_hex"] == "aa"
    )
    factual["cost"] = 0.2

    result = evaluate_expected_recovery_events((*first, *second))

    assert result["sidecar"]["stream_count"] == 2
    assert result["action_count"] == 2
    assert result["paired_count"] == 2
    assert {action["producer"]["pid"] for action in result["paired_actions"]} == {
        101,
        202,
    }
    assert result["loss_by_expert"] == pytest.approx(
        {"lru": 0.35, "reuse_recency": 0.6, "expected_recovery_cost": 0.1}
    )


def test_reset_ends_segment_before_local_ids_are_reused() -> None:
    first = _sidecar_fixture()
    second = _sidecar_fixture()
    reset = {
        "event": "expected_recovery_reset",
        "role": "scheduler",
        "pid": 101,
        "segment_id": "segment-a",
    }

    result = evaluate_expected_recovery_events((*first, reset, *second))

    assert result["sidecar"]["reset_count"] == 1
    assert result["sidecar"]["stream_count"] == 2
    assert result["paired_count"] == 2
    assert {stream["generation"] for stream in result["streams"]} == {0, 1}


def test_reused_request_id_isolated_by_terminal_occurrence() -> None:
    rows = _sidecar_fixture()
    for row in rows:
        if row.get("request_id") in {"action", "feedback"}:
            row["request_id"] = "repeat"

    result = evaluate_expected_recovery_events(rows)

    assert result["paired_count"] == 1
    assert result["sidecar"]["extraction_errors"]["missing_terminal"] == 0


@pytest.mark.parametrize(
    ("replacement", "error_name"),
    (({}, "stale_terminal"), ({"commit_allowed": False}, "conflicting_terminal")),
)
def test_repeated_terminal_is_explicitly_rejected(
    replacement: dict[str, object], error_name: str
) -> None:
    rows = _sidecar_fixture()
    terminal_index = next(
        index
        for index, row in enumerate(rows)
        if row["event"] == "expected_recovery_request_terminal"
        and row["request_id"] == "action"
    )
    duplicate = dict(rows[terminal_index])
    duplicate.update(replacement)
    rows.insert(terminal_index + 1, duplicate)
    for sequence, row in enumerate(
        (
            row
            for row in rows
            if row["event"]
            in {
                "expected_recovery_access",
                "expected_recovery_request_terminal",
            }
        ),
        1,
    ):
        row["observation_sequence"] = sequence

    result = evaluate_expected_recovery_events(rows)

    assert result["sidecar"]["extraction_errors"][error_name] == 1
    assert result["gate"]["passes"] is False


def test_sequence_gap_and_malformed_rows_fail_closed_without_raising() -> None:
    rows = _sidecar_fixture()
    action = next(row for row in rows if row["event"] == "expected_recovery_action")
    action["mutation_sequence"] = 2
    rows.append({"event": "expected_recovery_action"})
    rows.append(object())  # type: ignore[arg-type]

    result = evaluate_expected_recovery_events(rows)  # type: ignore[arg-type]

    assert result["sidecar"]["extraction_errors"]["sequence_gap"] == 1
    assert result["sidecar"]["extraction_errors"]["invalid_namespace"] == 1
    assert result["sidecar"]["extraction_errors"]["invalid_event"] == 1
    assert result["gate"]["passes"] is False
