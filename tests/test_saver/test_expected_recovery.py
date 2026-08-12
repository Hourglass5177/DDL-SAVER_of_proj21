from __future__ import annotations

import inspect

import pytest

from src.saver.engine import expected_recovery
from src.saver.engine.expected_recovery import (
    AccessObservation,
    CandidateSnapshot,
    ExpectedRecoveryPlan,
    ExpectedRecoveryPlanner,
    ShadowAction,
    evaluate_expected_recovery,
)

EXPERTS = ("lru", "reuse_prefix", "expected_recovery_cost")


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
        ExpectedRecoveryPlan("reuse_prefix", reuse),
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


def test_cheap_hot_beats_recompute_cold_with_exact_units() -> None:
    planner = ExpectedRecoveryPlanner()
    hot = _candidate("hot", units=2, reuse=10, seen=10, source="cpu", cost=0.1)
    cold = _candidate("cold", units=2, reuse=0, seen=0, source="recompute", cost=1.0)

    plans = planner.plans((cold, hot), required_units=2)

    assert plans is not None
    assert tuple(plan.expert for plan in plans) == EXPERTS
    assert all(plan.total_release_units == 2 for plan in plans)
    assert plans[2].content_ids == ("hot",)
    assert planner.q(hot) == pytest.approx(11 / 12)
    assert planner.p(hot) == pytest.approx(11 / 12)
    assert planner.erc(hot) == pytest.approx(11 / 120)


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

    with pytest.raises(ValueError, match="must be lru or reuse_prefix"):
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
        _access(12, "erc-one", cost=0.99, tier="cpu"),
        _access(13, "erc-one", cost=0.99, tier="gpu"),
        _access(13, "erc-two", cost=0.99, tier="gpu"),
    )

    summary = evaluate_expected_recovery((action,), observations)

    assert summary["paired_count"] == 1
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 0.3, "reuse_prefix": 0.5, "expected_recovery_cost": 0.15}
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


def test_supersession_censors_whole_old_action_without_double_charge() -> None:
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
        _access(4, "shared", cost=0.7),
        _access(4, "new-reuse", cost=0.9),
        _access(4, "new-erc", cost=0.9),
    )

    summary = evaluate_expected_recovery((old, new), observations)

    assert summary["action_count"] == 2
    assert summary["paired_count"] == 1
    assert summary["censors"]["superseded"] == 1
    assert summary["loss_by_expert"] == pytest.approx(
        {"lru": 0.7, "reuse_prefix": 0.6, "expected_recovery_cost": 0.1}
    )
    assert summary["paired_actions"][0]["action_sequence"] == 2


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


def test_public_surface_and_source_have_no_runtime_selector_dependencies() -> None:
    source = inspect.getsource(expected_recovery).lower()

    assert expected_recovery.__all__ == [
        "AccessObservation",
        "CandidateSnapshot",
        "ExpectedRecoveryPlan",
        "ExpectedRecoveryPlanner",
        "ShadowAction",
        "evaluate_expected_recovery",
    ]
    assert "regret2" not in source
    assert "vllm" not in source
    assert "torch" not in source
