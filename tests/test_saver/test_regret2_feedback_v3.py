from __future__ import annotations

import pytest

from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan

_THREE_EXPERTS = (
    "lru",
    "reuse_recency",
    "expected_recovery_cost",
)
_BASE_V2 = "base_v2_reuse_over_lru"
_THIRD_ACTIVE_LRU = "third_active_over_lru"
_THIRD_ACTIVE_REUSE = "third_active_over_reuse"


def _plan(
    expert: str,
    *entries: tuple[bytes, int, int, str | None, float | None],
) -> Regret2Plan:
    return Regret2Plan(
        expert=expert,
        logical_content_ids=tuple(entry[0] for entry in entries),
        release_units=tuple(entry[1] for entry in entries),
        residency_epochs=tuple(entry[2] for entry in entries),
        fallback_sources=tuple(entry[3] for entry in entries),
        fallback_costs=tuple(entry[4] for entry in entries),
    )


def _select_and_commit(
    engine: Regret2Engine,
    plans: tuple[Regret2Plan, ...],
    *,
    request_id: str = "action",
) -> None:
    decision = engine.select("gpu", request_id, plans)
    assert decision is not None
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    assert engine.finish_request(
        request_id, commit_allowed=True
    ).published_decisions == 1


def _v3_engine(*, experts: tuple[str, ...] = ("lru", "reuse_recency")):
    return Regret2Engine(
        loss_semantics="physical_hit_cost_v3",
        experts=experts,
    )


@pytest.mark.parametrize(
    ("source", "cost", "expected_physical", "expected_recovery"),
    (
        ("recompute", None, 1.0, 0.0),
        ("gpu_primary", 0.4, 0.0, 0.02),
        ("cpu_primary", 0.4, 0.0, 0.02),
        ("ssd_promotion", 0.4, 0.0, 0.02),
    ),
)
def test_v3_factual_formula_for_four_sources(
    source: str,
    cost: float | None,
    expected_physical: float,
    expected_recovery: float,
) -> None:
    engine = _v3_engine()
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, plans)

    assert engine.observe_access(
        "feedback",
        b"chosen",
        source=source,
        cost=cost,
        epoch=1,
    ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1

    summary = engine.state_summary()
    expected_loss = expected_physical + expected_recovery
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx(
        (-expected_loss, 0.0)
    )
    assert summary["physical_miss_loss"] == pytest.approx(expected_physical)
    assert summary["recovery_cost_loss"] == pytest.approx(expected_recovery)


def test_v3_action_lambda_is_not_double_normalized_for_large_actions() -> None:
    engine = _v3_engine()
    plans = (
        _plan("lru", (b"chosen", 20, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 20, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, plans)

    engine.observe_access(
        "feedback",
        b"chosen",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    )
    engine.finish_request("feedback", commit_allowed=True)

    assert engine.state_summary()["tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.02, 0.0)
    )


def test_base_budget_timing_matches_two_and_three_expert_actions() -> None:
    two = Regret2Engine()
    three = _v3_engine(experts=_THREE_EXPERTS)
    selected: list[tuple[str, str]] = []

    for index, cost in enumerate((0.6, 0.6, 0.6)):
        plans = (
            _plan(
                "lru",
                (f"lru-{index}".encode(), 1, 10 + index, "cpu_primary", 0.2),
            ),
            _plan(
                "reuse_recency",
                (f"reuse-{index}".encode(), 1, 20 + index, "recompute", 0.8),
            ),
        )
        triple = plans + (
            _plan(
                "expected_recovery_cost",
                (f"erc-{index}".encode(), 1, 30 + index, "cpu_primary", 0.1),
            ),
        )
        round_selected = []
        for name, engine, action_plans in (
            ("two", two, plans),
            ("three", three, triple),
        ):
            decision = engine.select(
                "gpu", f"{name}-action-{index}", action_plans
            )
            assert decision is not None
            round_selected.append(decision.expert)
            assert engine.close_applied(
                decision.token,
                decision.plan.logical_content_ids,
                decision.plan.release_units,
            )
            engine.finish_request(
                f"{name}-action-{index}", commit_allowed=True
            )
            assert engine.observe_access(
                f"{name}-feedback-{index}",
                decision.plan.logical_content_ids[0],
                source="cpu_primary",
                cost=cost,
                epoch=decision.plan.residency_epochs[0],
            ) == 1
            engine.finish_request(
                f"{name}-feedback-{index}", commit_allowed=True
            )
        selected.append(tuple(round_selected))
        two_budget = two.state_summary()["tiers"]["gpu"][
            "paired_advantage_budget"
        ][_BASE_V2]
        three_budget = three.state_summary()["tiers"]["gpu"][
            "paired_advantage_budget"
        ][_BASE_V2]
        assert three_budget == pytest.approx(two_budget)

    assert selected == [("lru", "lru"), ("lru", "lru"), ("reuse_recency",) * 2]


def test_erc_shadow_keeps_two_expert_live_state_field_equivalent() -> None:
    two = Regret2Engine()
    three = _v3_engine(experts=_THREE_EXPERTS)
    base = (
        _plan("lru", (b"lru", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)),
    )
    shadow = base + (
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 3, "cpu_primary", 0.1),
        ),
    )

    two_decision = two.select("gpu", "two-action", base)
    three_decision = three.select(
        "gpu",
        "three-action",
        base,
        erc_shadow_plans=shadow,
    )
    assert two_decision is not None
    assert three_decision is not None
    assert three_decision.expert == two_decision.expert
    for engine, request_id, decision in (
        (two, "two-action", two_decision),
        (three, "three-action", three_decision),
    ):
        assert engine.close_applied(
            decision.token,
            decision.plan.logical_content_ids,
            decision.plan.release_units,
        )
        engine.finish_request(request_id, commit_allowed=True)

    assert set(three._candidate_index) == set(two._candidate_index)
    assert three.state_summary()["candidate_refs"] == two.state_summary()[
        "candidate_refs"
    ]
    assert three.state_summary()["erc_shadow_candidate_refs"] == 3

    assert two.observe_access(
        "two-feedback",
        b"lru",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 1
    assert three.observe_access(
        "three-feedback",
        b"lru",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 2
    two.finish_request("two-feedback", commit_allowed=True)
    three.finish_request("three-feedback", commit_allowed=True)

    two_tier = two.state_summary()["tiers"]["gpu"]
    three_tier = three.state_summary()["tiers"]["gpu"]
    for field in ("scores", "clean_feedback_counts", "selections"):
        assert three_tier[field][:2] == pytest.approx(two_tier[field])
    assert three_tier["paired_advantage_budget"][_BASE_V2] == (
        pytest.approx(two_tier["paired_advantage_budget"][_BASE_V2])
    )
    assert set(three._candidate_index) == set(two._candidate_index)


def test_erc_shadow_only_updates_erc_pairs_and_shadow_statistics() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    base = (
        _plan("lru", (b"lru", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)),
    )
    shadow = base + (
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 3, "cpu_primary", 0.1),
        ),
    )
    decision = engine.select(
        "gpu", "action", base, erc_shadow_plans=shadow
    )
    assert decision is not None
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    engine.finish_request("action", commit_allowed=True)

    assert engine.observe_access(
        "feedback",
        b"erc",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 0

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["scores"] == (0.0, 0.0, 0.0)
    assert tier["clean_feedback_counts"] == (0, 0, 0)
    assert tier["feedback_updates"] == 0
    assert tier["paired_advantage_budget"][_BASE_V2] == 0.0
    assert tier["paired_advantage_budget"][_THIRD_ACTIVE_LRU] == (
        pytest.approx(-0.005)
    )
    assert tier["paired_advantage_budget"][_THIRD_ACTIVE_REUSE] == (
        pytest.approx(-0.005)
    )
    assert summary["attribution_events"] == 0
    assert summary["applied_loss_semantic_counts"] == {
        "recovery_cost_v2": 0,
        "physical_hit_cost_v3": 0,
    }
    assert summary["feedback_pending"] == 0
    assert summary["erc_shadow_feedback_pending"] == 0


def test_erc_shadow_abort_reset_and_feedback_rearm_clear_both_lanes() -> None:
    def plans():
        base = (
            _plan("lru", (b"lru", 1, 1, "cpu_primary", 0.2)),
            _plan(
                "reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)
            ),
        )
        return base, base + (
            _plan(
                "expected_recovery_cost",
                (b"erc", 1, 3, "cpu_primary", 0.1),
            ),
        )

    rearmed = _v3_engine(experts=_THREE_EXPERTS)
    base, shadow = plans()
    decision = rearmed.select(
        "gpu", "rearm-action", base, erc_shadow_plans=shadow
    )
    assert decision is not None
    assert rearmed.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    rearmed.finish_request("rearm-action", commit_allowed=True)
    assert rearmed.observe_access(
        "aborted-feedback",
        b"erc",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    rearmed.finish_request("aborted-feedback", commit_allowed=False)
    assert rearmed.state_summary()[
        "erc_shadow_feedback_aborts_rearmed"
    ] == 1
    assert rearmed.observe_access(
        "clean-feedback",
        b"erc",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    rearmed.finish_request("clean-feedback", commit_allowed=True)
    assert rearmed.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ][_THIRD_ACTIVE_LRU] == 1

    aborted = _v3_engine(experts=_THREE_EXPERTS)
    base, shadow = plans()
    decision = aborted.select(
        "gpu", "aborted-action", base, erc_shadow_plans=shadow
    )
    assert decision is not None
    assert aborted.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    aborted.finish_request("aborted-action", commit_allowed=False)
    aborted_summary = aborted.state_summary()
    assert aborted_summary["open_decisions"] == 0
    assert aborted_summary["erc_shadow_open_decisions"] == 0
    assert aborted_summary["candidate_refs"] == 0
    assert aborted_summary["erc_shadow_candidate_refs"] == 0

    reset = _v3_engine(experts=_THREE_EXPERTS)
    base, shadow = plans()
    decision = reset.select(
        "gpu", "reset-action", base, erc_shadow_plans=shadow
    )
    assert decision is not None
    assert reset.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    reset.reset()
    reset_summary = reset.state_summary()
    assert reset_summary["open_decisions"] == 0
    assert reset_summary["erc_shadow_open_decisions"] == 0
    assert reset_summary["candidate_refs"] == 0
    assert reset_summary["erc_shadow_candidate_refs"] == 0


def test_base_experts_agree_still_returns_closable_shadow_token() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    base = (
        _plan("lru", (b"base", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"base", 1, 1, "cpu_primary", 0.2)),
    )
    shadow = base + (
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 2, "cpu_primary", 0.1),
        ),
    )

    decision = engine.select(
        "gpu", "agree", base, erc_shadow_plans=shadow
    )

    assert decision is not None
    assert decision.expert == "lru"
    assert decision.plan.logical_content_ids == (b"base",)
    assert decision.disagreement is False
    assert engine.state_summary()["arbitrations"] == 0
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    assert engine.finish_request(
        "agree", commit_allowed=True
    ).published_decisions == 0
    summary = engine.state_summary()
    assert summary["applied"] == 0
    assert summary["erc_shadow_applied"] == 1
    assert summary["candidate_refs"] == 0
    assert summary["erc_shadow_candidate_refs"] == 2


def test_provisional_shadow_does_not_block_clean_live_feedback() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    live = (
        _plan("lru", (b"live", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, live, request_id="live-action")
    base = (
        _plan("lru", (b"shadow-base", 1, 3, "cpu_primary", 0.2)),
        _plan(
            "reuse_recency",
            (b"shadow-base", 1, 3, "cpu_primary", 0.2),
        ),
    )
    shadow = base + (
        _plan(
            "expected_recovery_cost",
            (b"shadow-erc", 1, 4, "recompute", 1.0),
        ),
    )
    shadow_decision = engine.select(
        "gpu", "shadow-action", base, erc_shadow_plans=shadow
    )
    assert shadow_decision is not None
    assert engine.close_applied(
        shadow_decision.token,
        shadow_decision.plan.logical_content_ids,
        shadow_decision.plan.release_units,
    )

    assert engine.observe_access(
        "feedback", b"live", source="cpu_primary", cost=2.0, epoch=1
    ) == 1
    assert engine.observe_access(
        "feedback",
        b"shadow-base",
        source="cpu_primary",
        cost=1.0,
        epoch=3,
    ) == 1
    assert engine.finish_request(
        "feedback", commit_allowed=True
    ).feedback_updates == 1
    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["paired_advantage_budget"][
        _BASE_V2
    ] == pytest.approx(2.0)
    assert summary["erc_shadow_feedback_pending"] == 1

    assert engine.finish_request(
        "shadow-action", commit_allowed=True
    ).published_decisions == 0
    summary = engine.state_summary()
    assert summary["erc_shadow_feedback_pending"] == 0
    assert summary["tiers"]["gpu"]["paired_advantage_updates"][
        _THIRD_ACTIVE_LRU
    ] == 1


def test_shadow_capacity_never_evicts_or_blocks_live_lane() -> None:
    engine = Regret2Engine(
        pending_capacity=1,
        loss_semantics="physical_hit_cost_v3",
        experts=_THREE_EXPERTS,
    )
    live = (
        _plan("lru", (b"live", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, live, request_id="live-action")
    assert engine.tracks(b"live")

    base = (
        _plan("lru", (b"base", 1, 3, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"base", 1, 3, "cpu_primary", 0.2)),
    )
    shadow = base + (
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 4, "recompute", 1.0),
        ),
    )
    decision = engine.select(
        "gpu", "shadow-one", base, erc_shadow_plans=shadow
    )
    assert decision is not None
    assert engine.tracks(b"live")
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )

    assert engine.select(
        "gpu", "shadow-two", base, erc_shadow_plans=shadow
    ) is None
    summary = engine.state_summary()
    assert summary["erc_shadow_capacity_censors"] == 1
    assert summary["candidate_refs"] == 2
    assert engine.tracks(b"live")


def test_erc_shadow_requires_exact_live_base_plans() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    base = (
        _plan("lru", (b"lru", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 1.0)),
    )
    mismatched_shadow = (
        _plan("lru", (b"different", 1, 1, "cpu_primary", 0.2)),
        base[1],
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 3, "cpu_primary", 0.1),
        ),
    )

    assert engine.select(
        "gpu",
        "mismatched-shadow",
        base,
        erc_shadow_plans=mismatched_shadow,
    ) is None


def test_formal_v3_active_cost_and_v2_shadow_train_separate_budgets() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 3, "cpu_primary", 0.1),
        ),
    )
    _select_and_commit(engine, plans)
    assert engine.observe_access(
        "feedback",
        b"chosen",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    tier = summary["tiers"]["gpu"]
    assert tier["scores_by_expert"] == pytest.approx(
        {"lru": -0.02, "reuse_recency": 0.0, "expected_recovery_cost": 0.0}
    )
    assert tier["paired_advantage_budget"] == pytest.approx(
        {_BASE_V2: 0.4, _THIRD_ACTIVE_LRU: 0.02, _THIRD_ACTIVE_REUSE: 0.0}
    )
    assert tier["paired_advantage_updates"] == {
        _BASE_V2: 1,
        _THIRD_ACTIVE_LRU: 1,
        _THIRD_ACTIVE_REUSE: 0,
    }
    assert summary["normalized_cost_emas"] == pytest.approx(
        {"cpu_primary": 0.02}
    )


def test_pair_relevance_uses_candidate_experts_not_action_roster() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    plans = (
        _plan("lru", (b"lru", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"erc-only", 1, 3, "cpu_primary", 0.4),
        ),
    )
    _select_and_commit(engine, plans)
    assert engine.observe_access(
        "feedback",
        b"erc-only",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    tier = engine.state_summary()["tiers"]["gpu"]
    assert tier["paired_advantage_budget"] == pytest.approx(
        {_BASE_V2: 0.0, _THIRD_ACTIVE_LRU: -0.02, _THIRD_ACTIVE_REUSE: -0.02}
    )
    assert tier["paired_advantage_updates"] == {
        _BASE_V2: 0,
        _THIRD_ACTIVE_LRU: 1,
        _THIRD_ACTIVE_REUSE: 1,
    }


def test_sparse_subsets_update_only_pairs_with_both_plans() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    lru_erc = (
        _plan("lru", (b"lru-only", 1, 1, "recompute", 1.0)),
        _plan(
            "expected_recovery_cost",
            (b"erc-a", 1, 2, "cpu_primary", 0.2),
        ),
    )
    _select_and_commit(engine, lru_erc, request_id="lru-erc-action")
    assert engine.observe_access(
        "lru-erc-feedback",
        b"lru-only",
        source="recompute",
        cost=1.0,
        epoch=1,
    ) == 1
    engine.finish_request("lru-erc-feedback", commit_allowed=True)

    reuse_erc = (
        _plan(
            "reuse_recency",
            (b"reuse-only", 1, 3, "recompute", 1.0),
        ),
        _plan(
            "expected_recovery_cost",
            (b"erc-b", 1, 4, "cpu_primary", 0.2),
        ),
    )
    _select_and_commit(engine, reuse_erc, request_id="reuse-erc-action")
    assert engine.observe_access(
        "reuse-erc-feedback",
        b"reuse-only",
        source="recompute",
        cost=1.0,
        epoch=3,
    ) == 1
    engine.finish_request("reuse-erc-feedback", commit_allowed=True)

    updates = engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_updates"
    ]
    assert updates == {
        _BASE_V2: 0,
        _THIRD_ACTIVE_LRU: 1,
        _THIRD_ACTIVE_REUSE: 1,
    }


def test_two_v3_learns_base_from_v2_shadow() -> None:
    engine = _v3_engine()
    plans = (
        _plan("lru", (b"lru", 1, 1, "recompute", 1.0)),
        _plan("reuse_recency", (b"reuse", 1, 2, "cpu_primary", 0.1)),
    )
    for index in range(2):
        _select_and_commit(engine, plans, request_id=f"action-{index}")
        assert engine.observe_access(
            f"feedback-{index}",
            b"lru",
            source="recompute",
            cost=1.0,
            epoch=1,
        ) == 1
        engine.finish_request(f"feedback-{index}", commit_allowed=True)

    decision = engine.select("gpu", "takeover", plans)
    assert decision is not None and decision.expert == "reuse_recency"


def test_three_v2_learns_erc_against_current_base() -> None:
    engine = Regret2Engine(experts=_THREE_EXPERTS)
    plans = (
        _plan(
            "lru",
            (b"shared", 1, 1, "recompute", 1.0),
            (b"lru", 1, 2, "recompute", 1.0),
        ),
        _plan(
            "reuse_recency",
            (b"shared", 1, 1, "recompute", 1.0),
            (b"reuse", 1, 3, "recompute", 1.0),
        ),
        _plan(
            "expected_recovery_cost",
            (b"erc-a", 1, 4, "cpu_primary", 0.1),
            (b"erc-b", 1, 5, "cpu_primary", 0.1),
        ),
    )
    for index in range(3):
        _select_and_commit(engine, plans, request_id=f"action-{index}")
        assert engine.observe_access(
            f"feedback-{index}",
            b"shared",
            source="recompute",
            cost=1.0,
            epoch=1,
        ) == 1
        engine.finish_request(f"feedback-{index}", commit_allowed=True)

    decision = engine.select("gpu", "takeover", plans)
    assert decision is not None
    assert decision.expert == "expected_recovery_cost"


def test_v3_counterfactual_uses_each_experts_own_fallback() -> None:
    engine = _v3_engine(experts=_THREE_EXPERTS)
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"retained", 1, 2, "recompute", None)),
        _plan(
            "expected_recovery_cost",
            (b"retained", 1, 2, "cpu_primary", 0.4),
        ),
    )
    _select_and_commit(engine, plans)

    assert engine.observe_access(
        "feedback",
        b"retained",
        source="gpu_primary",
        cost=0.0,
        epoch=2,
        access_tier="gpu",
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores_by_expert"] == pytest.approx(
        {
            "lru": 0.0,
            "reuse_recency": -1.0,
            "expected_recovery_cost": -0.02,
        }
    )
    assert summary["attribution_sources"] == {
        "mixed:recompute,cpu_primary": 1
    }
    assert summary["physical_miss_loss"] == pytest.approx(1.0)
    assert summary["recovery_cost_loss"] == pytest.approx(0.02)


def test_v3_overlap_uses_factual_source_for_each_expert() -> None:
    engine = _v3_engine()
    plans = (
        _plan(
            "lru",
            (b"overlap", 1, 1, "cpu_primary", 0.1),
            (b"chosen", 1, 2, "cpu_primary", 0.1),
        ),
        _plan(
            "reuse_recency",
            (b"overlap", 1, 1, "ssd_promotion", 0.9),
            (b"other", 1, 3, "recompute", 1.0),
        ),
    )
    _select_and_commit(engine, plans)

    assert engine.observe_access(
        "feedback",
        b"overlap",
        source="recompute",
        cost=None,
        epoch=1,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.5, -0.5))
    assert summary["physical_miss_loss"] == pytest.approx(1.0)
    assert summary["recovery_cost_loss"] == 0.0
    assert summary["attribution_modes"]["overlap"] == 1


def test_v3_missing_cost_rules_and_missing_source_censor() -> None:
    engine = _v3_engine()
    plans = (
        _plan(
            "lru",
            (b"physical", 1, 1, "cpu_primary", 0.2),
            (b"recompute", 1, 2, "recompute", None),
            (b"unknown", 1, 3, "cpu_primary", 0.2),
        ),
        _plan(
            "reuse_recency",
            (b"other-1", 1, 4, "recompute", 1.0),
            (b"other-2", 1, 5, "recompute", 1.0),
            (b"other-3", 1, 6, "recompute", 1.0),
        ),
    )
    _select_and_commit(engine, plans)

    assert engine.observe_access(
        "feedback",
        b"physical",
        source="cpu_primary",
        cost=None,
        epoch=1,
    ) == 1
    assert engine.observe_access(
        "feedback",
        b"recompute",
        source="recompute",
        cost=None,
        epoch=2,
    ) == 1
    assert engine.observe_access(
        "unknown",
        b"unknown",
        source="unknown",
        cost=0.1,
        epoch=3,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)
    engine.finish_request("unknown", commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-1 / 3, 0.0))
    assert summary["physical_miss_loss"] == pytest.approx(1 / 3)
    assert summary["recovery_cost_loss"] == 0.0
    assert summary["censors"]["missing_cost"] == 0
    assert summary["censors"]["missing_source"] == 1
    assert summary["tiers"]["gpu"]["paired_advantage_updates"][
        _BASE_V2
    ] == 1


def test_formal_v3_active_and_shadow_censors_are_independent() -> None:
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"reuse", 1, 2, "recompute", 0.8)),
        _plan(
            "expected_recovery_cost",
            (b"erc", 1, 3, "cpu_primary", 0.1),
        ),
    )

    active_only = _v3_engine(experts=_THREE_EXPERTS)
    _select_and_commit(active_only, plans)
    assert active_only.observe_access(
        "active-only",
        b"chosen",
        source="cpu_primary",
        cost=None,
        epoch=1,
    ) == 1
    active_only.finish_request("active-only", commit_allowed=True)
    active_summary = active_only.state_summary()
    assert active_summary["attribution_events"] == 1
    assert active_summary["censors"]["missing_cost"] == 0
    assert active_summary["baseline_v2_censors"]["missing_cost"] == 1
    assert active_summary["tiers"]["gpu"][
        "paired_advantage_updates"
    ][_BASE_V2] == 0

    shadow_only = _v3_engine(experts=_THREE_EXPERTS)
    _select_and_commit(shadow_only, plans)
    assert shadow_only.observe_access(
        "shadow-only",
        b"chosen",
        source="unknown",
        cost=0.4,
        epoch=1,
    ) == 1
    result = shadow_only.finish_request("shadow-only", commit_allowed=True)
    shadow_summary = shadow_only.state_summary()
    assert result.feedback_updates == 0
    assert shadow_summary["attribution_events"] == 0
    assert shadow_summary["applied_loss_semantic_counts"] == {
        "recovery_cost_v2": 0,
        "physical_hit_cost_v3": 0,
    }
    assert shadow_summary["attribution_sources"] == {}
    assert shadow_summary["normalized_cost_emas"] == {}
    assert shadow_summary["censors"]["missing_source"] == 1
    assert shadow_summary["baseline_v2_censors"] == {
        "missing_cost": 0,
        "missing_source": 0,
        "epoch_mismatch": 0,
    }
    assert shadow_summary["tiers"]["gpu"][
        "paired_advantage_budget"
    ][_BASE_V2] == pytest.approx(0.4)

    shadow_only.reset()
    reset_summary = shadow_only.state_summary()
    assert reset_summary["tiers"]["gpu"][
        "paired_advantage_budget"
    ] == {_BASE_V2: 0.0, _THIRD_ACTIVE_LRU: 0.0, _THIRD_ACTIVE_REUSE: 0.0}
    assert reset_summary["baseline_v2_censors"] == {
        "missing_cost": 0,
        "missing_source": 0,
        "epoch_mismatch": 0,
    }


def test_v3_unaccessed_candidates_do_not_receive_maturity_loss() -> None:
    engine = _v3_engine()
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, plans)

    for request_id in ("later-1", "later-2", "later-3"):
        engine.finish_request(request_id, commit_allowed=True)

    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == (0.0, 0.0)
    assert summary["attribution_events"] == 0
    assert summary["candidate_refs"] == 2


def test_v3_feedback_abort_rearms_without_training() -> None:
    engine = _v3_engine()
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, plans)

    assert engine.observe_access(
        "aborted",
        b"chosen",
        source="recompute",
        cost=None,
        epoch=1,
    ) == 1
    engine.finish_request("aborted", commit_allowed=False)
    assert engine.state_summary()["tiers"]["gpu"]["scores"] == (0.0, 0.0)

    assert engine.observe_access(
        "clean",
        b"chosen",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 1
    engine.finish_request("clean", commit_allowed=True)
    summary = engine.state_summary()
    assert summary["tiers"]["gpu"]["scores"] == pytest.approx((-0.02, 0.0))
    assert summary["feedback_aborts_rearmed"] == 1


@pytest.mark.parametrize(
    ("experts", "plans", "expected"),
    (
        (
            _THREE_EXPERTS,
            (
                _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
                _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
            ),
            {"lru": 0.0, "reuse_recency": 0.0, "expected_recovery_cost": 0.0},
        ),
        (
            _THREE_EXPERTS,
            (
                _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
                _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
                _plan(
                    "expected_recovery_cost",
                    (b"third", 1, 3, "cpu_primary", 0.2),
                ),
            ),
            {"lru": -1.0, "reuse_recency": 0.0, "expected_recovery_cost": 0.0},
        ),
    ),
)
def test_v3_two_and_three_expert_subsets_only_update_participants(
    experts: tuple[str, ...],
    plans: tuple[Regret2Plan, ...],
    expected: dict[str, float],
) -> None:
    engine = _v3_engine(experts=experts)
    _select_and_commit(engine, plans)
    engine.observe_access(
        "feedback",
        b"chosen",
        source="recompute",
        cost=None,
        epoch=1,
    )
    engine.finish_request("feedback", commit_allowed=True)

    assert engine.state_summary()["tiers"]["gpu"][
        "scores_by_expert"
    ] == pytest.approx(expected)


def test_three_expert_fallback_preserves_two_expert_feedback_semantics() -> None:
    two = Regret2Engine(loss_semantics="recovery_cost_v2")
    three = _v3_engine(experts=_THREE_EXPERTS)
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    for engine in (two, three):
        _select_and_commit(engine, plans)
        assert engine.observe_access(
            "feedback",
            b"chosen",
            source="cpu_primary",
            cost=0.4,
            epoch=1,
        ) == 1
        engine.finish_request("feedback", commit_allowed=True)

    two_scores = two.state_summary()["tiers"]["gpu"]["scores_by_expert"]
    three_scores = three.state_summary()["tiers"]["gpu"]["scores_by_expert"]
    assert {
        expert: three_scores[expert] for expert in ("lru", "reuse_recency")
    } == pytest.approx(two_scores)
    assert three_scores["expected_recovery_cost"] == 0.0

    two_next = two.select("gpu", "next-two", plans)
    three_next = three.select("gpu", "next-three", plans)
    assert two_next is not None
    assert three_next is not None
    assert three_next.expert == two_next.expert


def test_custom_three_expert_subset_keeps_configured_v3_semantics() -> None:
    engine = _v3_engine(experts=("first", "second", "third"))
    plans = (
        _plan("first", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("second", (b"other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, plans)
    assert engine.observe_access(
        "feedback",
        b"chosen",
        source="cpu_primary",
        cost=0.4,
        epoch=1,
    ) == 1
    engine.finish_request("feedback", commit_allowed=True)

    assert engine.state_summary()["tiers"]["gpu"]["scores"] == pytest.approx(
        (-0.02, 0.0, 0.0)
    )


def test_default_v2_matches_explicit_v2_field_for_field() -> None:
    default = Regret2Engine()
    explicit = Regret2Engine(loss_semantics="recovery_cost_v2")
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    for engine in (default, explicit):
        _select_and_commit(engine, plans)
        engine.observe_access(
            "feedback",
            b"chosen",
            source="cpu_primary",
            cost=0.4,
            epoch=1,
        )
        engine.finish_request("feedback", commit_allowed=True)

    assert default.state_summary() == explicit.state_summary()
    assert default.state_summary()["loss_semantics"] == "recovery_cost_v2"


def test_default_v2_clean_feedback_event_fields_are_unchanged() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def record(self, event: str, **fields: object) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        metrics=metrics,
    )
    coordinator.stage_hits("request", ())
    coordinator.finish_request("request")
    event = next(
        fields
        for name, fields in metrics.events
        if name == "regret2_clean_feedback"
    )

    assert set(event) == {
        "success",
        "request_id",
        "commit_allowed",
        "published_decisions",
        "feedback_updates",
    }


def test_v3_requires_v2_selection_semantics() -> None:
    with pytest.raises(ValueError, match="require v2 selection"):
        Regret2Engine(
            selection_semantics="legacy_v1",
            loss_semantics="physical_hit_cost_v3",
        )


def test_v3_feedback_events_and_summary_report_components() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def record(self, event: str, **fields: object) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_loss_semantics="physical_hit_cost_v3",
        metrics=metrics,
    )
    assert coordinator.regret2_engine is not None
    plans = (
        _plan("lru", (b"chosen", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(coordinator.regret2_engine, plans)
    coordinator.stage_hits("feedback", ())
    coordinator.regret2_engine.observe_access(
        "feedback",
        b"chosen",
        source="recompute",
        cost=None,
        epoch=1,
    )
    coordinator.finish_request("feedback")
    coordinator.emit_feature_summary()

    clean = next(
        fields
        for name, fields in metrics.events
        if name == "regret2_clean_feedback"
    )
    summary = next(
        fields
        for name, fields in metrics.events
        if name == "regret2_policy_summary"
    )
    assert clean["loss_semantics"] == "physical_hit_cost_v3"
    assert clean["configured_loss_semantics"] == "physical_hit_cost_v3"
    assert clean["applied_loss_semantic_counts"] == {
        "recovery_cost_v2": 0,
        "physical_hit_cost_v3": 1,
    }
    assert clean["physical_miss_loss"] == pytest.approx(1.0)
    assert clean["recovery_cost_loss"] == 0.0
    assert summary["loss_semantics"] == "physical_hit_cost_v3"
    assert summary["physical_miss_loss"] == pytest.approx(1.0)
    assert summary["recovery_cost_loss"] == 0.0


def test_formal_three_expert_feedback_reports_fallback_and_mixed_semantics() -> None:
    class Metrics:
        def __init__(self) -> None:
            self.events: list[tuple[str, dict[str, object]]] = []

        def record(self, event: str, **fields: object) -> None:
            self.events.append((event, fields))

    metrics = Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_loss_semantics="physical_hit_cost_v3",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    engine = coordinator.regret2_engine
    assert engine is not None
    base_plans = (
        _plan("lru", (b"base", 1, 1, "cpu_primary", 0.2)),
        _plan("reuse_recency", (b"base-other", 1, 2, "recompute", 1.0)),
    )
    _select_and_commit(engine, base_plans, request_id="base-action")

    triple_plans = (
        _plan("lru", (b"triple-lru", 1, 3, "cpu_primary", 0.2)),
        _plan(
            "reuse_recency",
            (b"triple-reuse", 1, 4, "recompute", 1.0),
        ),
        _plan(
            "expected_recovery_cost",
            (b"triple-erc", 1, 5, "cpu_primary", 0.1),
        ),
    )
    triple = engine.select("gpu", "triple-action", triple_plans)
    assert triple is not None
    assert engine.close_applied(
        triple.token,
        triple.plan.logical_content_ids,
        triple.plan.release_units,
    )
    engine.finish_request("triple-action", commit_allowed=True)

    coordinator.stage_hits("feedback", ())
    assert engine.observe_access(
        "feedback", b"base", source="cpu_primary", cost=0.4, epoch=1
    ) == 1
    triple_content = triple.plan.logical_content_ids[0]
    triple_epoch = triple.plan.residency_epochs[0]
    assert engine.observe_access(
        "feedback",
        triple_content,
        source="cpu_primary",
        cost=0.4,
        epoch=triple_epoch,
    ) == 1
    coordinator.finish_request("feedback")

    clean = next(
        fields
        for name, fields in metrics.events
        if name == "regret2_clean_feedback"
        and fields["request_id"] == "feedback"
    )
    assert clean["loss_semantics"] == "mixed"
    assert clean["configured_loss_semantics"] == "physical_hit_cost_v3"
    assert clean["applied_loss_semantic_counts"] == {
        "recovery_cost_v2": 1,
        "physical_hit_cost_v3": 1,
    }
