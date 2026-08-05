from __future__ import annotations

import pytest

from src.saver.scoring.prefix_survival import (
    PrefixSurvivalRanker,
    SURVIVAL_FEATURES,
    SurvivalCandidate,
)


def _candidate(index: int, *, accesses: int = 1) -> SurvivalCandidate:
    return SurvivalCandidate(
        content_id=f"k{index}",
        logical_bytes=16,
        last_access_event_seq=index,
        access_count=accesses,
    )


def test_survival_low_pressure_and_warmup_are_exact_lru():
    ranker = PrefixSurvivalRanker(warmup_feedback=1)
    candidates = [_candidate(index) for index in range(4)]
    low = ranker.rank(
        candidates,
        required_free_bytes=16,
        event_seq=10,
        pressure=0.20,
    )
    assert low.selected_ids == ("k0",)
    assert low.reason == "low_pressure_lru"
    ranker.commit_decision(low, applied_ids=(), success=False)
    high = ranker.rank(
        candidates,
        required_free_bytes=16,
        event_seq=10,
        pressure=1.0,
    )
    assert high.selected_ids == ("k0",)
    assert high.reason == "feedback_warmup_lru"


def test_survival_terminal_commit_is_transactional():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    plan = ranker.rank(
        [_candidate(0), _candidate(1)],
        required_free_bytes=16,
        event_seq=3,
        pressure=1.0,
    )
    before = ranker.snapshot()
    ranker.commit_decision(plan, applied_ids=plan.selected_ids, success=False)
    assert ranker.snapshot()["ghost_count"] == before["ghost_count"]
    with pytest.raises(ValueError, match="already consumed"):
        ranker.commit_decision(plan, applied_ids=plan.selected_ids, success=True)
    committed = ranker.rank(
        [_candidate(0), _candidate(1)],
        required_free_bytes=16,
        event_seq=3,
        pressure=1.0,
    )
    ranker.commit_decision(
        committed,
        applied_ids=committed.selected_ids,
        success=True,
    )
    assert ranker.snapshot()["ghost_count"] == 1


def test_survival_terminal_commit_rejects_partial_and_out_of_order_application():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    plan = ranker.rank(
        [_candidate(index) for index in range(3)],
        required_free_bytes=32,
        event_seq=5,
        pressure=1.0,
    )
    with pytest.raises(ValueError, match="exact plan"):
        ranker.commit_decision(
            plan,
            applied_ids=plan.selected_ids[:1],
            success=True,
        )
    assert ranker.snapshot()["ghost_count"] == 0
    with pytest.raises(ValueError, match="already consumed"):
        ranker.commit_decision(
            plan,
            applied_ids=tuple(reversed(plan.selected_ids)),
            success=True,
        )


def test_survival_eviction_clears_stale_retained_prediction():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    candidates = [_candidate(0), _candidate(1)]
    retained = ranker.rank(
        candidates,
        required_free_bytes=16,
        event_seq=3,
        pressure=1.0,
    )
    ranker.commit_decision(retained, applied_ids=("k0",), success=True)
    evicted_later = ranker.rank(
        [candidates[1]],
        required_free_bytes=16,
        event_seq=4,
        pressure=1.0,
    )
    assert evicted_later.selected_ids == ("k1",)
    ranker.commit_decision(
        evicted_later,
        applied_ids=evicted_later.selected_ids,
        success=True,
    )
    ranker.observe_completed_access(
        "k1",
        event_seq=5,
        access_role="unknown",
        prefix_break_recall="true",
    )
    assert ranker.snapshot()["feedback_updates"] == 1
    assert ranker.snapshot()["dense_feedback_updates"] == 0
    assert ranker.snapshot()["ghost_feedback_updates"] == 1


def test_survival_dense_feedback_and_first_break_update_weights():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    candidates = [_candidate(0), _candidate(1, accesses=4)]
    plan = ranker.rank(
        candidates,
        required_free_bytes=16,
        event_seq=10,
        pressure=1.0,
    )
    ranker.commit_decision(plan, applied_ids=("k0",), success=True)
    ranker.observe_completed_access(
        "k1",
        event_seq=11,
        access_role="prefix_hit",
        prefix_break_recall="unknown",
    )
    after_dense = ranker.snapshot()
    assert after_dense["feedback_updates"] == 1
    assert after_dense["dense_feedback_updates"] == 1
    assert after_dense["ghost_feedback_updates"] == 0
    assert after_dense["prefix_observations"] == 1
    ranker.observe_completed_access(
        "k0",
        event_seq=12,
        access_role="unknown",
        prefix_break_recall="true",
    )
    after_ghost = ranker.snapshot()
    assert after_ghost["feedback_updates"] == 2
    assert after_ghost["dense_feedback_updates"] == 1
    assert after_ghost["ghost_feedback_updates"] == 1
    assert after_ghost["ghost_count"] == 0


def test_survival_scatter_is_not_prefix_reward_and_unknown_is_censored():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    plan = ranker.rank(
        [_candidate(0), _candidate(1)],
        required_free_bytes=16,
        event_seq=4,
        pressure=1.0,
    )
    ranker.commit_decision(plan, applied_ids=("k0",), success=True)
    ranker.observe_completed_access(
        "k1",
        event_seq=5,
        access_role="scatter_hit",
        prefix_break_recall="unknown",
    )
    ranker.observe_completed_access(
        "k0",
        event_seq=6,
        access_role="unknown",
        prefix_break_recall="unknown",
    )
    snapshot = ranker.snapshot()
    assert snapshot["prefix_observations"] == 0
    assert snapshot["scatter_observations"] == 1
    assert snapshot["censored_ghosts"] == 1


def test_survival_rejects_ghost_recall_from_before_eviction():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    plan = ranker.rank(
        [_candidate(0), _candidate(1)],
        required_free_bytes=16,
        event_seq=10,
        pressure=1.0,
    )
    ranker.commit_decision(plan, applied_ids=plan.selected_ids, success=True)
    with pytest.raises(ValueError, match="before eviction"):
        ranker.observe_completed_access(
            plan.selected_ids[0],
            event_seq=5,
            access_role="unknown",
            prefix_break_recall="true",
        )
    assert ranker.snapshot()["feedback_updates"] == 0


def test_survival_state_digest_binds_content_config_and_pending_plan():
    left = PrefixSurvivalRanker(warmup_feedback=0)
    right = PrefixSurvivalRanker(warmup_feedback=0)
    left.observe_completed_access(
        "left",
        event_seq=0,
        access_role="unknown",
        prefix_break_recall="unknown",
    )
    right.observe_completed_access(
        "right",
        event_seq=0,
        access_role="unknown",
        prefix_break_recall="unknown",
    )
    assert left.snapshot()["state_digest"] != right.snapshot()["state_digest"]
    before = left.snapshot()["state_digest"]
    left.rank(
        [_candidate(0)],
        required_free_bytes=16,
        event_seq=1,
        pressure=1.0,
    )
    assert left.snapshot()["state_digest"] != before
    assert left.snapshot()["pending_plan_id"] is not None


def test_survival_state_caps_and_window_are_hard():
    ranker = PrefixSurvivalRanker(content_cap=2, ghost_cap=1, warmup_feedback=0)
    for index in range(3):
        ranker.observe_completed_access(
            f"k{index}",
            event_seq=index,
            access_role="unknown",
            prefix_break_recall="unknown",
        )
    assert ranker.snapshot()["content_count"] == 2
    with pytest.raises(ValueError, match="64-block"):
        ranker.rank(
            [_candidate(index) for index in range(65)],
            required_free_bytes=16,
            event_seq=100,
            pressure=1.0,
        )
    with pytest.raises(ValueError, match="unique"):
        ranker.rank(
            [_candidate(0), _candidate(0)],
            required_free_bytes=16,
            event_seq=100,
            pressure=1.0,
        )
    with pytest.raises(ValueError, match="candidate is invalid"):
        ranker.rank(
            [_candidate(5)],
            required_free_bytes=16,
            event_seq=4,
            pressure=1.0,
        )


def test_survival_multi_victim_is_deterministic_and_fixed_dimension():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    plan = ranker.rank(
        [_candidate(index) for index in range(8)],
        required_free_bytes=48,
        event_seq=20,
        pressure=1.0,
    )
    assert len(plan.selected_ids) == 3
    assert len(plan.features) == 8
    assert all(len(row) == len(SURVIVAL_FEATURES) == 6 for row in plan.features)
