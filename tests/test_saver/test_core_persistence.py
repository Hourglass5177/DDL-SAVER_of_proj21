"""Fail-closed persistence evidence contracts (no runner subprocesses)."""

from __future__ import annotations

import pytest

from experiments.run_persistence_gate import (
    _assert_no_load_rejections,
    _physical_ssd_to_gpu_chain,
    _reconcile_persistence_events,
    _validate_corruption_recovery,
    _validate_restart_reuse,
)


def _result(tokens=16, blocks=1):
    return {"config": {"run_id": "r2", "metrics_run_id": "r2", "metrics_git_commit": "abc", "metrics_git_dirty": False}, "phase": {"num_errors": 0}, "validation": {"exact_match": True}, "system": {"ssd_read_bytes": 96}, "saver": {"external_hit_tokens": tokens, "ssd_gpu_load_completed_blocks": blocks}}


def _events(*, key="k", include_gpu=True):
    rows = [
        {"event": "ssd_load_complete", "success": True, "run_id": "r2", "timestamp_ns": 1, "completed_blocks": 1, "completed_bytes": 96, "completed_key_ids": [key]},
    ]
    if include_gpu:
        rows.append({"event": "promotion_gpu_load_completed", "success": True, "run_id": "r2", "timestamp_ns": 2, "blocks": 1, "tokens": 16, "completed_blocks": 1, "completed_key_ids": [key]})
    return rows


@pytest.mark.parametrize("stage", ["run1", "run2"])
def test_each_clean_stage_rejects_any_load_rejection(stage):
    with pytest.raises(AssertionError, match=stage):
        _assert_no_load_rejections([{"event": "ssd_load_rejected", "key_id": "later-removed"}], stage)


def test_restart_requires_per_key_ssd_to_gpu_causal_chain_not_aggregate_hit():
    with pytest.raises(AssertionError, match="external hit tokens"):
        _validate_restart_reuse(_result(tokens=0), _events(), {"k"})
    with pytest.raises(AssertionError, match="restore a run1 key"):
        _validate_restart_reuse(_result(), _events(include_gpu=False), {"k"})


def test_restart_gate_accepts_a_clean_prepublication_physical_restore():
    proof = _validate_restart_reuse(_result(), _events(), {"k"})
    assert proof["reused_key_count"] == 1 and proof["external_hit_tokens"] == 16


def test_causal_chain_ignores_unowned_gpu_completion_and_counts_only_matching_key():
    events = _events(key="good") + [{"event": "promotion_gpu_load_completed", "success": True, "timestamp_ns": 3, "blocks": 1, "tokens": 999, "completed_blocks": 1, "completed_key_ids": ["bad"]}]
    chain = _physical_ssd_to_gpu_chain(events, {"good"}, require_store_before_load=False, require_load_before_first_store=True)
    assert chain["completed_keys"] == {"good"}
    assert chain["completed_tokens"] == 16


def test_event_reconciliation_rejects_file_index_and_publication_mismatch():
    with pytest.raises(AssertionError, match="publication"):
        _reconcile_persistence_events(set(), [{"event": "ssd_store_complete", "success": True, "completed_blocks": 1, "completed_key_ids": ["k"], "skipped_existing_key_ids": []}], {"k"}, 1)
    with pytest.raises(AssertionError, match="file/index"):
        _reconcile_persistence_events({"k"}, [], {"k"}, 0)


def test_corruption_gate_rejects_positive_aggregate_without_unaffected_key_causal_tokens():
    events = [
        {"event": "ssd_load_rejected", "run_id": "r2", "timestamp_ns": 1, "key_id": "bad", "failure_code": "checksum_mismatch", "quarantined": True},
        {"event": "ssd_load_complete", "run_id": "r2", "timestamp_ns": 2, "success": True, "completed_blocks": 1, "completed_bytes": 96, "completed_key_ids": ["good"]},
        {"event": "promotion_gpu_load_completed", "run_id": "r2", "timestamp_ns": 3, "success": True, "completed_blocks": 1, "blocks": 1, "tokens": 16, "completed_key_ids": ["other"]},
    ]
    with pytest.raises(AssertionError, match="unaffected persisted key"):
        _validate_corruption_recovery(_result(tokens=16), events, {"bad", "good"}, "bad")


def test_corruption_gate_accepts_rejected_bad_key_and_unaffected_causal_restore():
    events = [
        {"event": "ssd_load_rejected", "run_id": "r2", "timestamp_ns": 1, "key_id": "bad", "failure_code": "checksum_mismatch", "quarantined": True},
        {"event": "ssd_load_complete", "run_id": "r2", "timestamp_ns": 2, "success": True, "completed_blocks": 1, "completed_bytes": 96, "completed_key_ids": ["good"]},
        {"event": "promotion_gpu_load_completed", "run_id": "r2", "timestamp_ns": 3, "success": True, "completed_blocks": 1, "blocks": 1, "tokens": 16, "completed_key_ids": ["good"]},
    ]
    proof = _validate_corruption_recovery(_result(tokens=16), events, {"bad", "good"}, "bad")
    assert proof["unaffected_reused_key_count"] == 1


def test_event_index_file_reconciliation_has_a_real_positive_case():
    events = [
        {"event": "ssd_store_published", "success": True, "key_id": "k"},
        {"event": "ssd_store_complete", "success": True, "completed_blocks": 1, "completed_key_ids": ["k"], "skipped_existing_key_ids": []},
    ]
    assert _reconcile_persistence_events(set(), events, {"k"}, 1)["completed_store_count"] == 1
