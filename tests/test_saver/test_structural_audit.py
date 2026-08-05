from __future__ import annotations

import pytest

from experiments.policy_replay.contracts import ACCESS_STREAM_SCHEMA_VERSION
from experiments.policy_replay.replay import (
    CandidateWindowContract,
    EvictionContext,
    PolicyAccessEvent,
    PressureSnapshot,
    ReplayConfig,
    ReplayError,
    ReplayFeedback,
    ResidentCandidate,
    replay_access_stream,
)
from experiments.policy_replay.structural_audit import CausalSurvivalAuditPolicy
from src.saver.scoring.prefix_survival import (
    PrefixSurvivalRanker,
    SurvivalCandidate,
)


def _event(sequence: int, content_id: str, generation: int) -> PolicyAccessEvent:
    return PolicyAccessEvent(
        event_seq=sequence,
        arrival_offset_us=sequence,
        logical_content_id=content_id,
        token_start=0,
        token_count=16,
        expected_group_indices=(0,),
        logical_bytes=16,
        chain_generation=generation,
    )


def _feedback(
    sequence: int,
    content_id: str,
    *,
    role: str = "prefix_hit",
    prefix_break: str = "unknown",
) -> ReplayFeedback:
    return ReplayFeedback(
        event_seq=sequence,
        action="hit",
        success=True,
        logical_content_ids=(content_id,),
        access_role=role,
        prefix_break_recall=prefix_break,
    )


def _context(
    candidate_count: int,
    *,
    required_free_bytes: int = 16,
    event_seq: int = 100,
) -> EvictionContext:
    candidates = tuple(
        ResidentCandidate(
            logical_content_id=f"k{index}",
            logical_bytes=16,
            token_count=16,
            expected_group_indices=(0,),
            last_access_event_seq=index,
            access_count=1,
        )
        for index in range(candidate_count)
    )
    return EvictionContext(
        decision_seq=0,
        event_seq=event_seq,
        required_free_bytes=required_free_bytes,
        capacity_bytes=16 * candidate_count,
        replay_mode="logical_production_bounded",
        resident_set_hash="0" * 64,
        candidates=candidates,
        candidate_window_truncated=candidate_count > 64,
        pressure_snapshot=PressureSnapshot(
            cpu_pressure=1.0,
            ssd_pressure=None,
            pending_ssd_jobs=None,
            pending_ssd_read_jobs=None,
            pending_ssd_write_jobs=None,
            pending_ssd_write_bytes=None,
            max_pending_ssd_write_jobs=None,
            max_pending_ssd_write_bytes=None,
            resident_bytes=16 * candidate_count,
            capacity_bytes=16 * candidate_count,
            source="logical_resident_bytes_over_capacity_bytes",
            scope="decision_pre_insert_logical_resident",
        ),
        candidate_window_contract=CandidateWindowContract(
            candidate_window_unit="physical_key",
            physical_candidate_limit=max(
                64,
                4 * ((required_free_bytes + 15) // 16),
            ),
            logical_candidate_limit=max(
                64,
                4 * ((required_free_bytes + 15) // 16),
            ),
            kv_group_count=1,
            requested_physical_victims=(required_free_bytes + 15) // 16,
            selection_rule="max(64,4*n)_physical_then_complete_logical_groups",
        ),
    )


def _row(sequence: int, request_id: str, content_id: str) -> dict[str, object]:
    return {
        "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
        "event_seq": sequence,
        "request_id": request_id,
        "arrival_offset_us": sequence,
        "logical_content_id": content_id,
        "token_start": 0,
        "token_count": 16,
        "expected_group_indices": [0],
        "logical_bytes": 16,
        "access_kind": "request_logical_block",
        "metadata": {
            "phase": "must-remain-analysis-only",
            "scenario": "must-remain-analysis-only",
        },
    }


def test_structural_audit_feedback_commits_only_at_chain_finish():
    policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    policy.on_access(_event(0, "a", 1))
    policy.on_feedback(_feedback(0, "a"))
    assert policy.snapshot()["ranker"]["prefix_observations"] == 0
    policy.finish_chain(1, event_seq=0, commit_allowed=False)
    assert policy.snapshot()["ranker"]["prefix_observations"] == 0

    policy.on_access(_event(1, "a", 2))
    policy.on_feedback(_feedback(1, "a"))
    policy.finish_chain(2, event_seq=1, commit_allowed=True)
    snapshot = policy.snapshot()
    assert snapshot["pending_observations"] == 0
    assert snapshot["ranker"]["prefix_observations"] == 1
    assert snapshot["pressure"]["updates"] == 1
    assert snapshot["pressure"]["fast_miss_ewma"] == 0.0


def test_structural_audit_bounds_selection_to_oldest_64_candidates():
    policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    decision = policy.select_victims(
        _context(65, required_free_bytes=17 * 16)
    )
    assert decision.logical_content_ids[0] == "k0"
    assert len(decision.logical_content_ids) == 17
    assert len(decision.candidate_scores) == 64
    assert "k64" not in decision.candidate_scores
    policy.on_feedback(
        ReplayFeedback(
            event_seq=100,
            action="evict",
            success=True,
            logical_content_ids=decision.logical_content_ids,
        )
    )
    assert policy.snapshot()["ranker"]["ghost_count"] == 17


def test_structural_audit_fails_closed_on_inexact_eviction_terminal():
    policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    policy.select_victims(_context(2))
    before = policy.snapshot()["ranker"]
    with pytest.raises(ReplayError, match="terminal closure"):
        policy.on_feedback(
            ReplayFeedback(
                event_seq=100,
                action="evict",
                success=True,
                logical_content_ids=("k1",),
            )
        )
    after = policy.snapshot()["ranker"]
    assert after["ghost_count"] == before["ghost_count"] == 0
    assert after["feedback_updates"] == before["feedback_updates"] == 0
    assert after["pending_plan_id"] is None


def test_structural_audit_chain_close_is_atomic_and_monotonic():
    ranker = PrefixSurvivalRanker(warmup_feedback=0)
    future = ranker.rank(
        (
            SurvivalCandidate(
                content_id="b",
                logical_bytes=16,
                last_access_event_seq=0,
                access_count=1,
            ),
        ),
        required_free_bytes=16,
        event_seq=20,
        pressure=1.0,
    )
    ranker.commit_decision(
        future,
        applied_ids=future.selected_ids,
        success=True,
    )
    policy = CausalSurvivalAuditPolicy(ranker=ranker)
    policy.on_access(_event(15, "a", 1))
    policy.on_feedback(_feedback(15, "a"))
    policy.on_access(_event(16, "b", 1))
    policy.on_feedback(_feedback(16, "b", prefix_break="true"))
    before = policy.snapshot()
    with pytest.raises(ReplayError, match="staged feedback"):
        policy.finish_chain(1, event_seq=16, commit_allowed=True)
    after = policy.snapshot()
    assert after["ranker"] == before["ranker"]
    assert after["pressure"] == before["pressure"]
    assert after["pending_observations"] == 2
    with pytest.raises(ReplayError, match="precedes"):
        policy.finish_chain(1, event_seq=15, commit_allowed=False)
    policy.finish_chain(1, event_seq=16, commit_allowed=False)
    with pytest.raises(ReplayError, match="unknown or duplicated"):
        policy.finish_chain(1, event_seq=16, commit_allowed=False)


def test_structural_audit_rejects_noncanonical_pressure_context():
    policy = CausalSurvivalAuditPolicy()
    context = _context(2)
    invalid = EvictionContext(
        **{
            **context.__dict__,
            "pressure_snapshot": PressureSnapshot(
                **{
                    **context.pressure_snapshot.__dict__,
                    "source": "future_or_oracle",
                }
            ),
        }
    )
    with pytest.raises(ReplayError, match="pressure authority"):
        policy.select_victims(invalid)


def test_structural_audit_runs_closed_loop_without_oracle_labels():
    policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    result = replay_access_stream(
        [
            _row(0, "r0", "a"),
            _row(1, "r1", "b"),
            _row(2, "r2", "c"),
            _row(3, "r3", "a"),
        ],
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=32,
            mode="logical_production_bounded",
        ),
    )
    assert result.summary["decision_count"] == 2
    assert all(row["fallback_reason"] is None for row in result.decision_rows)
    assert policy.snapshot()["ranker"]["feedback_updates"] >= 1


def test_structural_audit_pending_state_is_hard_bounded():
    policy = CausalSurvivalAuditPolicy(pending_cap=1)
    policy.on_access(_event(0, "a", 1))
    with pytest.raises(ReplayError, match="pending feedback cap"):
        policy.on_access(_event(1, "b", 1))


def test_structural_audit_pressure_uses_only_committed_past_misses():
    policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    first = policy.select_victims(_context(2, event_seq=100))
    assert first.reason == "low_pressure_lru"
    policy.on_feedback(
        ReplayFeedback(100, "evict", True, first.logical_content_ids)
    )
    for offset in range(4):
        sequence = 101 + offset
        generation = offset + 1
        policy.on_access(_event(sequence, f"miss-{sequence}", generation))
        policy.on_feedback(
            ReplayFeedback(
                sequence,
                "miss_insert",
                True,
                (f"miss-{sequence}",),
                access_role="unknown",
                prefix_break_recall="true",
            )
        )
        if offset < 3:
            assert policy.snapshot()["pressure"]["updates"] == offset
        policy.finish_chain(
            generation,
            event_seq=sequence,
            commit_allowed=True,
        )
    second = policy.select_victims(_context(2, event_seq=200))
    assert second.reason == "adaptive_prefix_survival_lowest_value"
