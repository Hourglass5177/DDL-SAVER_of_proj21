from __future__ import annotations

import pytest

from src.saver.engine.regret2 import (
    REGRET2_EXPERTS,
    Regret2Engine,
    Regret2Plan,
)


def _plans() -> tuple[Regret2Plan, Regret2Plan]:
    return (
        Regret2Plan(
            "lru",
            (b"lru-victim",),
            (1,),
            (1,),
            ("recompute",),
            (1.0,),
        ),
        Regret2Plan(
            "reuse_prefix",
            (b"reuse-victim",),
            (1,),
            (1,),
            ("cpu_primary",),
            (0.2,),
        ),
    )


def _apply(engine: Regret2Engine, request_id: str = "evict") -> int:
    decision = engine.select("gpu", request_id, _plans())
    assert decision is not None
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    assert engine.finish_request(request_id, commit_allowed=True).clean
    return decision.token


def test_roster_and_tier_state_are_exactly_two_experts() -> None:
    summary = Regret2Engine().state_summary()
    assert summary["experts"] == REGRET2_EXPERTS
    assert summary["selection_semantics"] == "smooth_wrr"
    assert summary["loss_semantics"] == "continuous_prefix_v1"
    assert set(summary["tiers"]) == {"gpu", "cpu", "ssd"}


def test_rejects_incomplete_or_unequal_plans() -> None:
    engine = Regret2Engine()
    incomplete = Regret2Plan("lru", (b"a",), ())
    assert engine.select("gpu", "r", (incomplete, _plans()[1])) is None
    unequal = Regret2Plan("reuse_prefix", (b"b",), (2,))
    assert engine.select("gpu", "r", (_plans()[0], unequal)) is None


def test_one_sided_prefix_cut_updates_primary_advantage() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    assert engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=1,
    ) == 1
    commit = engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=5
    )
    assert commit.feedback_updates == 1
    budget = engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_budget"
    ]["base_v2_reuse_over_lru"]
    assert budget["normalized_prefix"] == pytest.approx(0.05)
    assert budget["normalized_recovery_cost"] > 0


def test_aborted_recall_does_not_leak_feedback_and_restores_tracking() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    assert engine.observe_access(
        "aborted",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        logical_position=0,
    ) == 1
    assert not engine.tracks(b"lru-victim")
    commit = engine.finish_request("aborted", commit_allowed=False)
    assert not commit.clean
    assert engine.tracks(b"lru-victim")
    budget = engine.state_summary()["tiers"]["gpu"][
        "paired_advantage_budget"
    ]["base_v2_reuse_over_lru"]
    assert budget == {
        "normalized_prefix": 0.0,
        "normalized_recovery_cost": 0.0,
    }


def test_feedback_adapts_without_saturating_on_one_prefix_cut() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=7,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=8
    )

    weights = engine.state_summary()["tiers"]["gpu"][
        "weights_by_expert"
    ]
    assert weights["reuse_prefix"] > weights["lru"]
    assert weights["reuse_prefix"] / weights["lru"] < 1.1


def test_recovery_cost_remains_secondary_when_prefix_feedback_exists() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=0.0,
        epoch=1,
        access_tier="gpu",
        logical_position=4,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=8
    )
    first = engine.state_summary()["tiers"]["gpu"]["weights_by_expert"]

    _apply(engine, "evict-2")
    engine.observe_access(
        "recall-2",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=4,
    )
    engine.finish_request(
        "recall-2", commit_allowed=True, prefix_scope_blocks=8
    )
    second = engine.state_summary()["tiers"]["gpu"]["weights_by_expert"]
    assert second["reuse_prefix"] > first["reuse_prefix"]


def test_requests_without_tier_feedback_do_not_erase_learning() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        access_tier="gpu",
        logical_position=0,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=8
    )
    learned = engine.state_summary()["tiers"]["gpu"]

    for index in range(64):
        engine.finish_request(f"unrelated-{index}", commit_allowed=True)

    unchanged = engine.state_summary()["tiers"]["gpu"]
    assert unchanged["paired_advantage_budget"] == learned[
        "paired_advantage_budget"
    ]
    assert unchanged["weights"] == learned["weights"]
    assert unchanged["clean_feedback_count"] == 1


def test_prefix_feedback_direction_can_restore_lru_weight() -> None:
    engine = Regret2Engine(block_tokens=16)
    plans = (
        Regret2Plan(
            "lru",
            (b"lru-victim",),
            (1,),
            (1,),
            ("cpu_primary",),
            (0.2,),
        ),
        Regret2Plan(
            "reuse_prefix",
            (b"reuse-victim",),
            (1,),
            (1,),
            ("recompute",),
            (1.0,),
        ),
    )
    decision = engine.select("gpu", "evict", plans)
    assert decision is not None and decision.expert == "lru"
    assert engine.close_applied(
        decision.token,
        decision.plan.logical_content_ids,
        decision.plan.release_units,
    )
    engine.finish_request("evict", commit_allowed=True)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="cpu_primary",
        cost=0.2,
        epoch=1,
        access_tier="cpu",
        logical_position=0,
    )
    engine.observe_access(
        "recall",
        b"reuse-victim",
        source="gpu_primary",
        cost=0.0,
        epoch=1,
        access_tier="gpu",
        logical_position=1,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=8
    )

    weights = engine.state_summary()["tiers"]["gpu"][
        "weights_by_expert"
    ]
    assert weights["lru"] > weights["reuse_prefix"]


def test_smooth_wrr_never_turns_positive_advantage_into_full_takeover() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        logical_position=0,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=8
    )

    for index in range(40):
        decision = engine.select("gpu", f"probe-{index}", _plans())
        assert decision is not None
        engine.discard(decision.token)
    selections = engine.state_summary()["tiers"]["gpu"]["selections"]
    assert selections[1] > selections[0]
    assert selections[0] > 0


def test_tier_learning_is_independent() -> None:
    engine = Regret2Engine(block_tokens=16)
    _apply(engine)
    engine.observe_access(
        "recall",
        b"lru-victim",
        source="recompute",
        cost=1.0,
        epoch=1,
        logical_position=0,
    )
    engine.finish_request(
        "recall", commit_allowed=True, prefix_scope_blocks=4
    )
    summary = engine.state_summary()["tiers"]
    assert summary["gpu"]["paired_advantage_budget"] != summary["cpu"][
        "paired_advantage_budget"
    ]


def test_reset_preserves_token_monotonicity_and_clears_learning() -> None:
    engine = Regret2Engine()
    first = engine.select("gpu", "first", _plans())
    assert first is not None
    engine.discard(first.token)
    engine.reset()
    second = engine.select("gpu", "second", _plans())
    assert second is not None
    assert second.token > first.token
    assert engine.state_summary()["clean_commits"] == 0
