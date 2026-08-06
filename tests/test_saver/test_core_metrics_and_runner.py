"""Run-scoped telemetry and benchmark identity contracts."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import experiments.replay_adaptive_trace as replay_adaptive_trace
import experiments.run_competition_metrics as competition_metrics
from experiments.policy_replay.artifacts import (
    normalize_native_gpu_events,
    reconcile_physical_sources,
)
from experiments.policy_replay.contracts import ACCESS_STREAM_SCHEMA_VERSION
from experiments.run_competition_metrics import _exact_trace_replay_evidence
import src.runtime.saver_bench as saver_bench
from src.integration.vllm.offloading.metrics import OffloadMetrics, aggregate_metrics
from src.runtime.adaptive_metrics import _policy_events_by_phase


def _record_completion_poll(
    metrics,
    *,
    event="ssd_completion_poll_snapshot",
    source_id="tier-a",
    snapshot_seq=1,
    started_ns=1_000_000,
    snapshot_ns=2_000_000,
    calls=1,
    jobs_examined=1,
    completed_jobs=0,
    poll_cpu_us=3.0,
    observation_elapsed_us=None,
    final=False,
    timestamp_ns=1,
    success=True,
):
    metrics.record(
        event,
        success=success,
        source_id=source_id,
        snapshot_seq=snapshot_seq,
        observation_started_monotonic_ns=started_ns,
        snapshot_monotonic_ns=snapshot_ns,
        calls=calls,
        jobs_examined=jobs_examined,
        completed_jobs=completed_jobs,
        poll_cpu_us=poll_cpu_us,
        observation_elapsed_us=(
            (snapshot_ns - started_ns) / 1_000.0
            if observation_elapsed_us is None
            else observation_elapsed_us
        ),
        final=final,
        timestamp_ns=timestamp_ns,
    )


def test_metrics_keep_external_lookup_separate_from_physical_gpu_completion(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    metrics.record("external_lookup", ready=True, blocks=1, tokens=16)
    metrics.record("promotion_gpu_load_completed", success=True, completed_blocks=1, blocks=1, tokens=16, completed_key_ids=["k"])
    metrics.flush()
    result = aggregate_metrics(tmp_path, "run")
    assert result["external_ready_tokens"] == 16
    assert result["external_hit_tokens"] == 0
    assert result["ssd_gpu_load_completed_blocks"] == 1


def test_metrics_count_only_successful_cpu_to_gpu_and_report_resource_skip_separately(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "worker")
    metrics.record("cpu_to_gpu_complete", success=False, blocks=1, tokens=16, resource_skipped_key_ids=["k"])
    metrics.record("cpu_to_gpu_complete", success=True, blocks=1, tokens=16)
    metrics.flush()
    result = aggregate_metrics(tmp_path, "run")
    assert result["external_hit_tokens"] == 16
    assert result["resource_skipped_key_counts"]["cpu_to_gpu_complete"] == 1


def test_metrics_expand_batched_policy_decision_and_feedback_counts(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    metrics.record(
        "policy_decision",
        action="load",
        accepted=True,
        reason="accepted",
        backing_tier="none",
        decision_count=4,
    )
    metrics.record(
        "policy_feedback",
        feedback="reuse",
        success=True,
        event_count=3,
    )
    metrics.record(
        "policy_feedback",
        policy_mode="pace",
        feedback="eviction",
        success=True,
        learner_committed=True,
        ghost_feedback_scope="logical_content",
    )
    metrics.record(
        "policy_feedback",
        policy_mode="pace",
        feedback="eviction",
        success=True,
        learner_committed=False,
        ghost_feedback_scope="logical_content",
    )
    metrics.record(
        "policy_feedback_transaction_closed",
        policy_mode="pace",
        feedback="eviction",
        success=True,
        learner_commit_count=2,
        resident_shadow_count=1,
    )
    metrics.record("policy_weight_update", policy_mode="pace")
    metrics.record("policy_weight_update", policy_mode="saver")
    metrics.flush()
    result = aggregate_metrics(tmp_path, "run")
    assert result["policy_decisions"]["load"]["accepted"] == 4
    assert result["policy_feedback"]["reuse"] == 3
    assert result["policy_feedback"]["eviction"] == 2
    assert result["eviction_count"] == 2
    assert result["policy_eviction_learner_commits"] == 3
    assert result["pace_logical_eviction_commits"] == 3
    assert result["policy_weight_updates"] == 2
    assert result["pace_weight_updates"] == 1
    assert result["ftrl_updates"] == 1


def test_chain_eviction_funnel_distinguishes_lru_fallback(tmp_path):
    summary = OffloadMetrics(
        str(tmp_path / "summary"), "run", "scheduler", mode="summary"
    )
    summary.flush()
    unavailable = aggregate_metrics(tmp_path / "summary", "run")[
        "chain_eviction_funnel"
    ]
    assert unavailable["available"] is False
    assert unavailable["decision_count"] is None
    assert unavailable["takeover_applied_decision_count"] is None

    metrics = OffloadMetrics(str(tmp_path / "fallback"), "run", "scheduler")
    metrics.record(
        "policy_eviction_decision",
        policy_mode="chain",
        decision_id="eviction-1",
        requested_victim_keys=2,
        candidate_key_ids=["a", "b", "c"],
        proposed_key_ids=[],
        selected_key_ids=["a", "b"],
        fallback_applied=True,
        fallback_reason="chain_survival_evidence_insufficient",
    )
    metrics.record(
        "policy_eviction_decision_closed",
        policy_mode="chain",
        decision_id="eviction-1",
        selected_key_ids=["a", "b"],
        applied_key_ids=["a", "b"],
        success=True,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path / "fallback", "run")[
        "chain_eviction_funnel"
    ]
    assert funnel == {
        "available": True,
        "decision_count": 1,
        "fallback_count": 1,
        "fallback_reasons": {"chain_survival_evidence_insufficient": 1},
        "chain_proposal_count": 0,
        "non_lru_proposal_count": 0,
        "terminal_success_count": 1,
        "takeover_applied_decision_count": 0,
        "takeover_applied_physical_key_count": 0,
    }


def test_chain_eviction_funnel_counts_exact_non_lru_takeover(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    metrics.record(
        "policy_eviction_decision",
        policy_mode="chain",
        decision_id="eviction-2",
        requested_victim_keys=2,
        candidate_key_ids=["a", "b", "c"],
        proposed_key_ids=["b", "c"],
        selected_key_ids=["b", "c"],
        fallback_applied=False,
        fallback_reason=None,
    )
    metrics.record(
        "policy_eviction_decision_closed",
        policy_mode="chain",
        decision_id="eviction-2",
        selected_key_ids=["b", "c"],
        applied_key_ids=["b", "c"],
        success=True,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["chain_eviction_funnel"]
    assert funnel == {
        "available": True,
        "decision_count": 1,
        "fallback_count": 0,
        "fallback_reasons": {},
        "chain_proposal_count": 1,
        "non_lru_proposal_count": 1,
        "terminal_success_count": 1,
        "takeover_applied_decision_count": 1,
        "takeover_applied_physical_key_count": 2,
    }


def test_tier_joint_store_funnel_closes_exact_non_lru_physical_groups(tmp_path):
    summary = OffloadMetrics(
        str(tmp_path / "summary"), "run", "scheduler", mode="summary"
    )
    summary.flush()
    unavailable = aggregate_metrics(tmp_path / "summary", "run")[
        "tier_joint_store_funnel"
    ]
    assert unavailable["available"] is False
    assert unavailable["callback_count"] is None
    assert unavailable["applied_victim_physical_group_count"] is None

    metrics = OffloadMetrics(str(tmp_path / "applied"), "run", "scheduler")
    metrics.record(
        "tier_joint_store_plan",
        candidate_identity="tier-joint-chain-survival.v1",
        plan_id="store-1",
        request_id="request-1",
        fallback=False,
        reason="tier_joint_selected",
        expected_kv_groups=2,
        incoming_blocks=6,
        incoming_group_count=3,
        baseline_accepted_blocks=6,
        baseline_victim_blocks=4,
        accepted_blocks=4,
        accepted_group_count=2,
        rejected_blocks=2,
        rejected_group_count=1,
        admitted_group_count=2,
        dropped_group_count=1,
        candidate_victim_blocks=2,
        candidate_window_limit=64,
        candidate_window_entries=4,
        candidate_window_truncated=False,
        incoming_key_ids=["i0", "i1", "i2", "i3", "i4", "i5"],
        incoming_groups=[
            {"token_start": 0, "complete": True, "key_ids": ["i0", "i1"]},
            {"token_start": 16, "complete": True, "key_ids": ["i2", "i3"]},
            {"token_start": 32, "complete": True, "key_ids": ["i4", "i5"]},
        ],
        baseline_accepted_key_ids=["i0", "i1", "i2", "i3", "i4", "i5"],
        baseline_victim_key_ids=["old0", "old1", "old2", "old3"],
        accepted_key_ids=["i0", "i1", "i2", "i3"],
        rejected_key_ids=["i4", "i5"],
        candidate_victim_key_ids=["cold0", "cold1"],
    )
    metrics.record(
        "tier_joint_store_plan_closed",
        candidate_identity="tier-joint-chain-survival.v1",
        plan_id="store-1",
        request_id="request-1",
        fallback=False,
        reason="tier_joint_selected",
        success=True,
        accepted_blocks=4,
        rejected_blocks=2,
        admitted_group_count=2,
        dropped_group_count=1,
        selected_blocks=2,
        applied_blocks=2,
        stored_blocks=4,
        selected_key_ids=["cold0", "cold1"],
        applied_key_ids=["cold0", "cold1"],
        stored_key_ids=["i0", "i1", "i2", "i3"],
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path / "applied", "run")[
        "tier_joint_store_funnel"
    ]
    assert funnel == {
        "available": True,
        "callback_count": 1,
        "fallback_count": 0,
        "fallback_reasons": {},
        "incoming_physical_group_count": 3,
        "admitted_physical_group_count": 2,
        "dropped_physical_group_count": 1,
        "baseline_victim_physical_group_count": 2,
        "candidate_victim_physical_group_count": 1,
        "victim_difference_callback_count": 1,
        "non_lru_tier_action_count": 1,
        "applied_non_lru_tier_action_count": 1,
        "terminal_success_count": 1,
        "applied_callback_count": 1,
        "applied_victim_physical_group_count": 1,
        "malformed_callback_count": 0,
        "duplicate_plan_id_count": 0,
        "orphan_closure_count": 0,
    }


def test_tier_joint_store_funnel_counts_fallback_without_non_lru_action(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler", mode="summary")
    metrics.record(
        "tier_joint_store_plan",
        candidate_identity="tier-joint-chain-survival.v1",
        plan_id="store-fallback",
        request_id="request-fallback",
        fallback=True,
        reason="tier_joint_plan_unavailable",
        expected_kv_groups=2,
        incoming_blocks=4,
        incoming_group_count=2,
        baseline_accepted_blocks=4,
        baseline_victim_blocks=2,
        accepted_blocks=4,
        accepted_group_count=2,
        rejected_blocks=0,
        rejected_group_count=0,
        admitted_group_count=2,
        dropped_group_count=0,
        candidate_victim_blocks=0,
        candidate_window_limit=64,
        candidate_window_entries=2,
        candidate_window_truncated=False,
    )
    metrics.record(
        "tier_joint_store_plan_closed",
        candidate_identity="tier-joint-chain-survival.v1",
        plan_id="store-fallback",
        request_id="request-fallback",
        fallback=True,
        reason="tier_joint_plan_unavailable",
        success=True,
        accepted_blocks=4,
        rejected_blocks=0,
        admitted_group_count=2,
        dropped_group_count=0,
        selected_blocks=2,
        applied_blocks=2,
        stored_blocks=4,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["tier_joint_store_funnel"]
    assert funnel["fallback_count"] == 1
    assert funnel["fallback_reasons"] == {"tier_joint_plan_unavailable": 1}
    assert funnel["victim_difference_callback_count"] == 1
    assert funnel["non_lru_tier_action_count"] == 0
    assert funnel["applied_non_lru_tier_action_count"] == 0
    assert funnel["terminal_success_count"] == 1
    assert funnel["applied_callback_count"] == 1
    assert funnel["applied_victim_physical_group_count"] == 1


def test_tier_joint_store_funnel_rejects_duplicate_and_mismatched_plans(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler", mode="summary")

    def record_plan(plan_id):
        metrics.record(
            "tier_joint_store_plan",
            candidate_identity="tier-joint-chain-survival.v1",
            plan_id=plan_id,
            request_id=f"request-{plan_id}",
            fallback=False,
            reason="tier_joint_selected",
            expected_kv_groups=1,
            incoming_blocks=2,
            incoming_group_count=2,
            baseline_accepted_blocks=2,
            baseline_victim_blocks=1,
            accepted_blocks=1,
            accepted_group_count=1,
            rejected_blocks=1,
            rejected_group_count=1,
            admitted_group_count=1,
            dropped_group_count=1,
            candidate_victim_blocks=1,
            candidate_window_limit=64,
            candidate_window_entries=1,
            candidate_window_truncated=False,
        )

    record_plan("duplicate")
    record_plan("duplicate")
    record_plan("mismatch")
    for plan_id, accepted_blocks in (("duplicate", 1), ("mismatch", 2)):
        metrics.record(
            "tier_joint_store_plan_closed",
            candidate_identity="tier-joint-chain-survival.v1",
            plan_id=plan_id,
            request_id=f"request-{plan_id}",
            fallback=False,
            reason="tier_joint_selected",
            success=True,
            accepted_blocks=accepted_blocks,
            rejected_blocks=1,
            admitted_group_count=1,
            dropped_group_count=1,
            selected_blocks=1,
            applied_blocks=1,
            stored_blocks=accepted_blocks,
        )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["tier_joint_store_funnel"]
    assert funnel["callback_count"] == 3
    assert funnel["duplicate_plan_id_count"] == 1
    assert funnel["malformed_callback_count"] == 2
    assert funnel["terminal_success_count"] == 1
    assert funnel["applied_callback_count"] == 0
    assert funnel["applied_non_lru_tier_action_count"] == 0
    assert funnel["applied_victim_physical_group_count"] == 0


def test_adaptive_metrics_expand_policy_feedback_event_count(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    metrics.record(
        "policy_feedback",
        request_id="request-a",
        feedback="reuse",
        success=True,
        event_count=3,
    )
    metrics.flush()
    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [
            {
                "request_id": "request-a",
                "phase": "reuse",
                "scenario": "rag",
                "state_id": "hot",
                "reuse_intent": "exact",
            }
        ],
    )
    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 3
    assert result["by_phase"]["reuse"]["event_counts"] == {
        "policy_feedback": 3,
    }


def test_metrics_ignore_other_run_and_require_current_run_identity(tmp_path):
    OffloadMetrics(str(tmp_path), "stale", "worker").record("cpu_to_gpu_complete", success=True, blocks=3, tokens=48)
    current = OffloadMetrics(str(tmp_path), "current", "worker")
    current.record("cpu_to_gpu_complete", success=True, blocks=1, tokens=16); current.flush()
    assert aggregate_metrics(tmp_path, "current")["external_hit_tokens"] == 16


def test_promotion_funnel_uses_latest_sequenced_poll_snapshot_without_summing(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    # Deliberately reverse wall-clock timestamps: source/sequence, not wall
    # timestamp, defines the cumulative observation order.
    _record_completion_poll(
        metrics,
        snapshot_seq=1,
        calls=2,
        jobs_examined=3,
        completed_jobs=1,
        poll_cpu_us=4.0,
        timestamp_ns=20,
    )
    _record_completion_poll(
        metrics,
        event="ssd_completion_poll_summary",
        snapshot_seq=2,
        snapshot_ns=3_000_000,
        calls=5,
        jobs_examined=8,
        completed_jobs=2,
        poll_cpu_us=11.0,
        final=True,
        timestamp_ns=10,
    )
    metrics.flush()

    completion_queue = aggregate_metrics(tmp_path, "run")[
        "promotion_execution_funnel"
    ]["opportunities"]["completion_queue"]
    assert completion_queue == {
        "summary_seen": True,
        "snapshot_count": 1,
        "source_count": 1,
        "source_ids": ["tier-a"],
        "final_summary_seen": True,
        "pre_shutdown_snapshot_seen": True,
        "poll_calls": 5,
        "jobs_examined": 8,
        "completed_jobs": 2,
        "conservative_potential_us": 11.0,
        "observation_elapsed_us": 2_000.0,
    }


def test_promotion_funnel_accepts_pre_shutdown_snapshot_without_final_summary(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    _record_completion_poll(
        metrics,
        poll_cpu_us=60_000.0,
        snapshot_ns=1_001_000_000,
        calls=4,
        jobs_examined=7,
        completed_jobs=2,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["promotion_execution_funnel"]
    assert funnel["valid"] is True
    completion = funnel["opportunities"]["completion_queue"]
    assert completion["summary_seen"] is True
    assert completion["source_count"] == 1
    assert completion["final_summary_seen"] is False
    assert completion["pre_shutdown_snapshot_seen"] is True
    assert completion["poll_calls"] == 4
    assert completion["conservative_potential_us"] == 60_000.0
    assert completion["observation_elapsed_us"] == 1_000_000.0

    shadow = competition_metrics._promotion_shadow_evidence(
        {"promotion_execution_funnel": funnel},
        {
            "request_ids": ["request-a"],
            "steady_state": {
                "duration": 1.0,
                "warmup_requests_excluded": 0,
            },
        },
        None,
        required=True,
    )
    assert shadow["passed"] is True
    assert shadow["decision"] == "candidate"
    assert shadow["selected_route"] == "completion_queue"


def test_promotion_funnel_accepts_one_legacy_completion_poll_summary(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    metrics.record(
        "ssd_completion_poll_summary",
        success=True,
        calls=3,
        jobs_examined=4,
        completed_jobs=1,
        poll_cpu_us=7.0,
        observation_elapsed_us=9.0,
    )
    metrics.flush()

    completion_queue = aggregate_metrics(tmp_path, "run")[
        "promotion_execution_funnel"
    ]["opportunities"]["completion_queue"]
    assert completion_queue["summary_seen"] is True
    assert completion_queue["snapshot_count"] == 0
    assert completion_queue["source_count"] == 1
    assert completion_queue["source_ids"] == ["legacy-unattributed"]
    assert completion_queue["final_summary_seen"] is True
    assert completion_queue["pre_shutdown_snapshot_seen"] is False
    assert completion_queue["poll_calls"] == 3


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        (
            [
                {"snapshot_seq": 1},
                {
                    "event": "ssd_completion_poll_summary",
                    "snapshot_seq": 1,
                    "snapshot_ns": 3_000_000,
                    "final": True,
                },
            ],
            "duplicate or reversed completion poll sequence",
        ),
        (
            [
                {"snapshot_seq": 1, "calls": 2},
                {
                    "event": "ssd_completion_poll_summary",
                    "snapshot_seq": 2,
                    "snapshot_ns": 3_000_000,
                    "calls": 1,
                    "final": True,
                },
            ],
            "non-monotonic completion poll cumulative snapshot",
        ),
        ([{"source_id": ""}], "malformed sequenced completion poll snapshot"),
        ([{"success": False}], "malformed sequenced completion poll snapshot"),
        (
            [
                {
                    "observation_elapsed_us": 900.0,
                }
            ],
            "completion poll elapsed disagrees with monotonic window",
        ),
    ],
)
def test_promotion_funnel_rejects_invalid_sequenced_completion_poll(
    tmp_path, records, reason
):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    for index, overrides in enumerate(records):
        _record_completion_poll(
            metrics,
            timestamp_ns=index + 1,
            **overrides,
        )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["promotion_execution_funnel"]
    assert funnel["valid"] is False
    assert any(reason in item for item in funnel["invalid_reasons"])
    completion_queue = funnel["opportunities"]["completion_queue"]
    assert completion_queue["summary_seen"] is False
    assert completion_queue["conservative_potential_us"] is None
    assert completion_queue["observation_elapsed_us"] is None


def test_promotion_funnel_rejects_multiple_poll_sources_in_single_tier_shadow(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    _record_completion_poll(
        metrics,
        source_id="tier-a",
        poll_cpu_us=30_000.0,
        snapshot_ns=1_001_000_000,
    )
    _record_completion_poll(
        metrics,
        source_id="tier-b",
        poll_cpu_us=30_000.0,
        snapshot_ns=1_001_000_000,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["promotion_execution_funnel"]
    completion = funnel["opportunities"]["completion_queue"]
    assert funnel["valid"] is False
    assert any(
        "multiple completion poll sources" in reason
        for reason in funnel["invalid_reasons"]
    )
    assert completion["source_count"] == 2
    assert completion["source_ids"] == ["tier-a", "tier-b"]
    assert completion["summary_seen"] is False
    assert completion["conservative_potential_us"] is None
    shadow = competition_metrics._promotion_shadow_evidence(
        {"promotion_execution_funnel": funnel},
        {
            "request_ids": ["request-a"],
            "steady_state": {
                "duration": 1.0,
                "warmup_requests_excluded": 0,
            },
        },
        None,
        required=True,
    )
    assert shadow["decision"] == "invalid"
    assert shadow["selected_route"] is None


def test_promotion_funnel_counts_only_ordered_per_request_key_chain(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("SAVER_GIT_COMMIT", "test-commit")
    monkeypatch.setenv("SAVER_GIT_DIRTY", "0")
    monkeypatch.setenv("SAVER_MODEL_ID", "tiny-model")
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    worker_metrics = OffloadMetrics(str(tmp_path), "run", "worker-r0")
    source = {
        "job_id": 7,
        "flight_generation": 1,
    }
    ssd_keys = ["ssd-a:g0", "ssd-a:g1"]
    all_keys = ["cpu-a:g0", "cpu-a:g1", *ssd_keys]
    key_sources = [{"key_id": key_id, **source} for key_id in ssd_keys]
    external_fields = {
        "request_id": "request-a",
        "blocks": 2,
        "tokens": 32,
        "logical_blocks": 2,
        "logical_tokens": 32,
        "physical_key_blocks": 4,
        "physical_key_tokens": 64,
        "block_tokens": 16,
        "key_ids": all_keys,
        "logical_positions": [0, 1],
        "position_basis": "promotion_plan_prefix",
        "expected_kv_groups": 2,
        "logical_group_evidence": [
            {"logical_position": 0, "key_count": 2, "group_indices": [0, 1]},
            {"logical_position": 1, "key_count": 2, "group_indices": [0, 1]},
        ],
        "key_position_pairs": [
            {"key_id": "cpu-a:g0", "logical_position": 0, "group_index": 0},
            {"key_id": "cpu-a:g1", "logical_position": 0, "group_index": 1},
            {"key_id": "ssd-a:g0", "logical_position": 1, "group_index": 0},
            {"key_id": "ssd-a:g1", "logical_position": 1, "group_index": 1},
        ],
        "key_source_classes": [
            {
                "key_id": "cpu-a:g0",
                "logical_position": 0,
                "group_index": 0,
                "source": "cpu_primary",
            },
            {
                "key_id": "cpu-a:g1",
                "logical_position": 0,
                "group_index": 1,
                "source": "cpu_primary",
            },
            {
                "key_id": "ssd-a:g0",
                "logical_position": 1,
                "group_index": 0,
                "source": "ssd_promotion",
                **source,
            },
            {
                "key_id": "ssd-a:g1",
                "logical_position": 1,
                "group_index": 1,
                "source": "ssd_promotion",
                **source,
            },
        ],
        "cpu_primary_blocks": 1,
        "cpu_primary_tokens": 16,
        "cpu_primary_logical_blocks": 1,
        "cpu_primary_logical_tokens": 16,
        "cpu_primary_physical_key_blocks": 2,
        "cpu_primary_physical_key_tokens": 32,
        "ssd_promotion_blocks": 1,
        "ssd_promotion_tokens": 16,
        "ssd_promotion_logical_blocks": 1,
        "ssd_promotion_logical_tokens": 16,
        "ssd_promotion_physical_key_blocks": 2,
        "ssd_promotion_physical_key_tokens": 32,
    }
    metrics.record(
        "promotion_flight_submitted",
        success=True,
        request_id="request-a",
        key_ids=ssd_keys,
        consumer_request_ids=["request-a"],
        submitted_monotonic_ns=1,
        **source,
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        completed_key_ids=ssd_keys,
        completed_blocks=2,
        validation_completed_monotonic_ns=2,
        cpu_commit_started_monotonic_ns=3,
        cpu_commit_completed_monotonic_ns=4,
        **{"job_id": 7},
    )
    metrics.record(
        "promotion_job_completed",
        success=True,
        request_id="request-a",
        key_ids=ssd_keys,
        **source,
    )
    metrics.record(
        "promotion_flight_completed",
        success=True,
        completed_key_ids=ssd_keys,
        cpu_published_monotonic_ns=5,
        **source,
    )
    metrics.record(
        "promotion_gpu_load_prepared",
        success=True,
        request_id="request-a",
        key_ids=ssd_keys,
        key_source_flights=key_sources,
    )
    metrics.record("external_gpu_load_prepared", success=True, **external_fields)
    worker_metrics.record(
        "cpu_to_gpu_complete",
        success=True,
        blocks=4,
        tokens=64,
    )
    metrics.record("external_gpu_load_completed", success=True, **external_fields)
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        request_id="request-a",
        completed_key_ids=ssd_keys,
        completed_logical_positions=[1],
        key_position_pairs=[
            {
                "key_id": "ssd-a:g0",
                "logical_position": 1,
                "group_index": 0,
            },
            {
                "key_id": "ssd-a:g1",
                "logical_position": 1,
                "group_index": 1,
            },
        ],
        key_source_flights=key_sources,
        blocks=2,
        tokens=16,
        physical_key_blocks=2,
        physical_key_tokens=32,
        logical_blocks=1,
        logical_tokens=16,
        position_basis="promotion_plan_prefix",
    )
    metrics.flush()
    worker_metrics.flush()

    result = aggregate_metrics(tmp_path, "run")
    funnel = result["promotion_execution_funnel"]
    assert funnel["valid"] is True
    assert funnel["causal_gpu_completed_keys"] == 2
    assert funnel["causal_gpu_completed_tokens"] == 16
    assert funnel["aggregate_external_hit_excluded"] is True
    assert funnel["opportunities"]["completion_queue"]["summary_seen"] is None
    assert result["external_hit_tokens"] == 64
    attribution = funnel["external_gpu_source_attribution"]
    assert attribution["valid"] is True
    assert attribution["completed_blocks"] == 2
    assert attribution["completed_tokens"] == 32
    assert attribution["completed_physical_key_blocks"] == 4
    assert attribution["completed_physical_key_tokens"] == 64
    assert attribution["cpu_primary_blocks"] == 1
    assert attribution["cpu_primary_physical_key_blocks"] == 2
    assert attribution["cpu_primary_physical_key_tokens"] == 32
    assert attribution["ssd_promotion_blocks"] == 1
    assert attribution["ssd_promotion_physical_key_blocks"] == 2
    assert attribution["ssd_promotion_physical_key_tokens"] == 32
    assert attribution["worker_cpu_to_gpu_physical_key_blocks"] == 4
    assert attribution["worker_cpu_to_gpu_physical_key_tokens"] == 64
    assert attribution["promotion_gpu_load_completed_blocks"] == 1
    assert attribution["promotion_gpu_load_completed_key_blocks"] == 2
    assert attribution["promotion_gpu_load_completed_physical_key_blocks"] == 2
    assert attribution["promotion_gpu_load_completed_physical_key_tokens"] == 32
    assert attribution["position_scope"] == "full_prefix"
    assert attribution["completed_request_signatures"] == [
        {
            "request_id": "request-a",
            "position_basis": "promotion_plan_prefix",
            "position_scope": "full_prefix",
            "blocks": 2,
            "tokens": 32,
            "logical_blocks": 2,
            "logical_tokens": 32,
            "physical_key_blocks": 4,
            "physical_key_tokens": 64,
            "block_tokens": 16,
            "expected_kv_groups": 2,
            "key_sources": external_fields["key_source_classes"],
        }
    ]
    access_rows = [
        {
            "schema_version": ACCESS_STREAM_SCHEMA_VERSION,
            "event_seq": position,
            "request_id": "request-a",
            "arrival_offset_us": 0,
            "logical_content_id": f"logical-{position}",
            "token_start": position * 16,
            "token_count": 16,
            "expected_group_indices": [0, 1],
            "logical_bytes": 32,
            "access_kind": "request_logical_block",
            "metadata": {},
        }
        for position in range(2)
    ]
    native_events = [
        json.loads(line)
        for path in sorted(tmp_path.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    normalized = normalize_native_gpu_events(
        access_rows=access_rows,
        native_events=native_events,
    )
    reconciliation = reconcile_physical_sources(
        access_rows=access_rows,
        normalized_gpu_events=normalized,
    )
    assert reconciliation["summary"]["valid"] is True
    assert reconciliation["summary"]["completed_groups"] == 4
    assert (
        reconciliation["summary"][
            "longest_completed_external_prefix_tokens"
        ]
        == 32
    )

    cpu_metrics = OffloadMetrics(str(tmp_path), "cpu-only", "scheduler")
    cpu_worker = OffloadMetrics(str(tmp_path), "cpu-only", "worker-r0")
    cpu_only_fields = {
        **external_fields,
        "request_id": "cpu-only",
        "blocks": 1,
        "tokens": 16,
        "logical_blocks": 1,
        "logical_tokens": 16,
        "physical_key_blocks": 2,
        "physical_key_tokens": 32,
        "key_ids": all_keys[:2],
        "logical_positions": [0],
        "position_basis": "prepare_key_order",
        "logical_group_evidence": external_fields["logical_group_evidence"][:1],
        "key_position_pairs": external_fields["key_position_pairs"][:2],
        "key_source_classes": external_fields["key_source_classes"][:2],
        "cpu_primary_blocks": 1,
        "cpu_primary_tokens": 16,
        "cpu_primary_logical_blocks": 1,
        "cpu_primary_logical_tokens": 16,
        "cpu_primary_physical_key_blocks": 2,
        "cpu_primary_physical_key_tokens": 32,
        "ssd_promotion_blocks": 0,
        "ssd_promotion_tokens": 0,
        "ssd_promotion_logical_blocks": 0,
        "ssd_promotion_logical_tokens": 0,
        "ssd_promotion_physical_key_blocks": 0,
        "ssd_promotion_physical_key_tokens": 0,
    }
    cpu_metrics.record(
        "external_gpu_load_prepared", success=True, **cpu_only_fields
    )
    cpu_worker.record("cpu_to_gpu_complete", success=True, blocks=2, tokens=32)
    cpu_metrics.record(
        "external_gpu_load_completed", success=True, **cpu_only_fields
    )
    cpu_metrics.flush()
    cpu_worker.flush()
    cpu_only = aggregate_metrics(tmp_path, "cpu-only")["promotion_execution_funnel"]
    assert cpu_only["valid"] is True
    assert cpu_only["external_gpu_source_attribution"]["position_scope"] == (
        "load_batch_only"
    )

    suffix_mismatch_fields = copy.deepcopy(cpu_only_fields)
    suffix_mismatch_fields["request_id"] = "suffix-mismatch"
    suffix_mismatch_fields["key_ids"][0] = "cpu-a:g9"
    suffix_mismatch_fields["key_position_pairs"][0]["key_id"] = "cpu-a:g9"
    suffix_mismatch_fields["key_source_classes"][0]["key_id"] = "cpu-a:g9"
    cpu_metrics.record(
        "external_gpu_load_prepared", success=True, **suffix_mismatch_fields
    )
    cpu_metrics.record(
        "external_gpu_load_completed", success=True, **suffix_mismatch_fields
    )
    cpu_metrics.flush()
    suffix_rejected = aggregate_metrics(tmp_path, "cpu-only")[
        "promotion_execution_funnel"
    ]
    assert suffix_rejected["valid"] is False
    assert any(
        "external GPU source attribution: key_id group suffix disagrees"
        in reason
        for reason in suffix_rejected["invalid_reasons"]
    )

    metrics.record(
        "promotion_job_completed",
        success=True,
        request_id="request-b",
        key_ids=["ssd-a:g0"],
        **source,
    )
    fake_source = {"key_id": "ssd-a:g0", **source}
    metrics.record(
        "promotion_gpu_load_prepared",
        success=True,
        request_id="request-b",
        key_ids=["ssd-a:g0"],
        key_source_flights=[fake_source],
    )
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        request_id="request-b",
        completed_key_ids=["ssd-a:g0"],
        completed_logical_positions=[1],
        key_position_pairs=[
            {
                "key_id": "ssd-a:g0",
                "logical_position": 1,
                "group_index": 0,
            }
        ],
        key_source_flights=[fake_source],
        blocks=1,
        tokens=16,
        physical_key_blocks=1,
        physical_key_tokens=16,
        logical_blocks=1,
        logical_tokens=16,
        position_basis="promotion_plan_prefix",
    )
    metrics.record("external_gpu_load_prepared", success=True, **external_fields)
    metrics.record(
        "external_gpu_load_completed",
        success=False,
        request_id="request-missing",
        failure_code="source_attribution_incomplete",
    )
    worker_metrics.record("cpu_to_gpu_complete", success=True, blocks=1, tokens=16)
    metrics.flush()
    worker_metrics.flush()
    rejected = aggregate_metrics(tmp_path, "run")["promotion_execution_funnel"]
    assert rejected["valid"] is False
    assert rejected["causal_gpu_completed_tokens"] == 16
    assert any(
        "never an active consumer" in reason
        for reason in rejected["invalid_reasons"]
    )
    assert any(
        "external GPU source attribution: duplicate external_gpu_load_prepared"
        in reason
        for reason in rejected["invalid_reasons"]
    )
    assert any(
        "external GPU source attribution: external_gpu_load_completed success=false"
        in reason
        for reason in rejected["invalid_reasons"]
    )
    assert any(
        "external GPU source attribution: external GPU completion totals"
        in reason
        for reason in rejected["invalid_reasons"]
    )


def test_promotion_funnel_rejects_gpu_completion_with_mismatched_physical_key(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "run", "scheduler")
    source = {"job_id": 8, "flight_generation": 1}
    key_source = {"key_id": "key-a", **source}
    metrics.record(
        "promotion_flight_submitted",
        success=True,
        request_id="request-a",
        key_ids=["key-a"],
        consumer_request_ids=["request-a"],
        submitted_monotonic_ns=1,
        **source,
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        job_id=8,
        completed_key_ids=["key-b"],
        completed_blocks=1,
        validation_completed_monotonic_ns=2,
        cpu_commit_started_monotonic_ns=3,
        cpu_commit_completed_monotonic_ns=4,
    )
    metrics.record(
        "promotion_job_completed",
        success=True,
        request_id="request-a",
        key_ids=["key-a"],
        **source,
    )
    metrics.record(
        "promotion_flight_completed",
        success=True,
        completed_key_ids=["key-a"],
        cpu_published_monotonic_ns=5,
        **source,
    )
    metrics.record(
        "promotion_gpu_load_prepared",
        success=True,
        request_id="request-a",
        key_ids=["key-a"],
        key_source_flights=[key_source],
    )
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        request_id="request-a",
        completed_key_ids=["key-a"],
        key_source_flights=[key_source],
        blocks=1,
        tokens=16,
    )
    metrics.flush()

    funnel = aggregate_metrics(tmp_path, "run")["promotion_execution_funnel"]
    assert funnel["valid"] is False
    assert funnel["causal_gpu_completed_tokens"] == 0
    assert any(
        "incomplete physical promotion chain" in reason
        for reason in funnel["invalid_reasons"]
    )


def test_promotion_shadow_selects_tie_by_low_risk_priority_and_can_no_go():
    opportunities = {
        "completion_queue": {
            "summary_seen": True,
            "conservative_potential_us": 50_000.0,
            "observation_elapsed_us": 1_000_000.0,
        },
        "shared_zero_increment_join": {
            "conservative_potential_us": 55_000.0,
            "unresolved_event_count": 0,
            "interval_observations": [
                {
                    "request_id": "request-a",
                    "start_timestamp_ns": 1_000_000,
                    "finish_timestamp_ns": 56_000_000,
                }
            ],
        },
        "producer_supersession": {
            "conservative_potential_us": 0.0,
            "unresolved_event_count": 0,
            "interval_observations": [],
        },
        "late_cpu_binding": {
            "conservative_potential_us": 0.0,
            "observations": [],
        },
    }
    saver = {
        "promotion_execution_funnel": {
            "available": True,
            "valid": True,
            "invalid_reasons": [],
            "aggregate_external_hit_excluded": True,
            "opportunities": opportunities,
        }
    }
    raw = {
        "request_ids": ["request-a"],
        "steady_state": {
            "duration": 1.0,
            "warmup_requests_excluded": 0,
        },
    }
    selected = competition_metrics._promotion_shadow_evidence(
        saver, raw, None, required=True
    )
    assert selected["passed"] is True
    assert selected["decision"] == "candidate"
    assert selected["selected_route"] == "completion_queue"

    for row in opportunities.values():
        if "conservative_potential_us" in row:
            row["conservative_potential_us"] = 10_000.0
    opportunities["shared_zero_increment_join"]["interval_observations"][0][
        "finish_timestamp_ns"
    ] = 11_000_000
    no_go = competition_metrics._promotion_shadow_evidence(
        saver, raw, None, required=True
    )
    assert no_go["passed"] is True
    assert no_go["decision"] == "no_go"
    assert no_go["selected_route"] is None

    warmup_only = copy.deepcopy(saver)
    warmup_interval = warmup_only["promotion_execution_funnel"][
        "opportunities"
    ]["shared_zero_increment_join"]["interval_observations"][0]
    warmup_interval.update(
        request_id="warmup",
        start_timestamp_ns=1_000_000,
        finish_timestamp_ns=101_000_000,
    )
    warmup_raw = {
        "request_ids": ["warmup", "request-a"],
        "steady_state": {
            "duration": 1.0,
            "warmup_requests_excluded": 1,
        },
    }
    excluded = competition_metrics._promotion_shadow_evidence(
        warmup_only, warmup_raw, None, required=True
    )
    assert excluded["passed"] is True
    assert excluded["decision"] == "no_go"
    assert excluded["headroom_fraction"]["shared_zero_increment_join"] == 0.0

    producer_row = warmup_only["promotion_execution_funnel"][
        "opportunities"
    ]["producer_supersession"]
    producer_row["interval_observations"] = [
        {
            "beneficiary_request_ids": ["warmup"],
            "start_timestamp_ns": 1_000_000,
            "finish_timestamp_ns": 101_000_000,
        }
    ]
    warmup_beneficiary = competition_metrics._promotion_shadow_evidence(
        warmup_only, warmup_raw, None, required=True
    )
    assert warmup_beneficiary["decision"] == "no_go"
    producer_row["interval_observations"][0][
        "beneficiary_request_ids"
    ] = ["request-a"]
    steady_beneficiary = competition_metrics._promotion_shadow_evidence(
        warmup_only, warmup_raw, None, required=True
    )
    assert steady_beneficiary["decision"] == "candidate"
    assert steady_beneficiary["selected_route"] == "producer_supersession"


_SHADOW_REQUEST_ROUTES = (
    "shared_zero_increment_join",
    "producer_supersession",
    "late_cpu_binding",
)
_SHADOW_RESOLUTION_KEYS = (
    "direct", "cmpl_exact", "cmpl_envelope", "unmatched", "ambiguous", "invalid"
)


def _shadow_resolution(**counts):
    return {key: counts.get(key, 0) for key in _SHADOW_RESOLUTION_KEYS}


def _shadow_fixture(request_ids, *, warmup=1):
    opportunities = {
        "completion_queue": {
            "summary_seen": True,
            "conservative_potential_us": 0.0,
            "observation_elapsed_us": 1_000_000.0,
        },
        **{
            route: {
                "conservative_potential_us": 0.0,
                "unresolved_event_count": 0,
                "interval_observations": [],
            }
            for route in _SHADOW_REQUEST_ROUTES[:2]
        },
        "late_cpu_binding": {"conservative_potential_us": 0.0, "observations": []},
    }
    saver = {"promotion_execution_funnel": {
        "available": True, "valid": True, "invalid_reasons": [],
        "aggregate_external_hit_excluded": True, "opportunities": opportunities,
    }}
    raw = {"request_ids": request_ids, "steady_state": {
        "duration": 1.0, "warmup_requests_excluded": warmup,
    }}
    return opportunities, saver, raw


def _shadow_observation(route, request_id, *, finish_ns=2_000_000):
    if route == "producer_supersession":
        return {"beneficiary_request_ids": request_id, "start_timestamp_ns": 1_000_000,
                "finish_timestamp_ns": finish_ns}
    if route == "late_cpu_binding":
        return {"request_id": request_id, "recompute_cost_us": 1_000.0,
                "load_cost_us": 0.0, "timestamp_ns": 1_000_000}
    return {"request_id": request_id, "start_timestamp_ns": 1_000_000,
            "finish_timestamp_ns": finish_ns}


def _evaluate_shadow(saver, raw):
    return competition_metrics._promotion_shadow_evidence(
        saver, raw, None, required=True
    )


def test_promotion_shadow_resolves_exact_and_envelope_steady_request_ids():
    opportunities, saver, raw = _shadow_fixture(
        ["warmup", "trace-direct", "trace-envelope"]
    )
    opportunities["shared_zero_increment_join"]["interval_observations"] = [
        _shadow_observation(
            "shared_zero_increment_join", "trace-direct", finish_ns=61_000_000
        )
    ]
    opportunities["producer_supersession"]["interval_observations"] = [
        _shadow_observation("producer_supersession", ["cmpl-trace-envelope-0-a1b2c3d4"], finish_ns=21_000_000)
    ]
    opportunities["late_cpu_binding"]["observations"] = [
        _shadow_observation(
            "late_cpu_binding", "cmpl-trace-direct-0-a1b2c3d4"
        ) | {"recompute_cost_us": 40_000.0}
    ]
    shadow = _evaluate_shadow(saver, raw)
    assert shadow["passed"] is True
    assert shadow["decision"] == "candidate"
    assert shadow["selected_route"] == "shared_zero_increment_join"
    assert shadow["potential_us"] == {
        "completion_queue": 0.0, "shared_zero_increment_join": 60_000.0,
        "producer_supersession": 20_000.0, "late_cpu_binding": 40_000.0,
    }
    assert shadow["request_id_resolution"] == {
        "shared_zero_increment_join": _shadow_resolution(direct=1),
        "producer_supersession": _shadow_resolution(cmpl_envelope=1),
        "late_cpu_binding": _shadow_resolution(cmpl_envelope=1),
    }


@pytest.mark.parametrize(
    ("route", "request_ids", "observed_id", "expected_resolution"),
    [
        *( (route, ["warmup", "trace-a"], "cmpl-unknown-0-a1b2c3d4", "unmatched")
           for route in _SHADOW_REQUEST_ROUTES ),
        *( (route, ["warmup", "trace-a", "cmpl-trace-a-0-a1b2c3d4"],
            "cmpl-trace-a-0-a1b2c3d4", "ambiguous")
           for route in _SHADOW_REQUEST_ROUTES ),
    ],
)
def test_promotion_shadow_fails_closed_on_unresolved_request_identity(
    route, request_ids, observed_id, expected_resolution
):
    opportunities, saver, raw = _shadow_fixture(request_ids)
    field = "observations" if route == "late_cpu_binding" else "interval_observations"
    observation_id = [observed_id] if route == "producer_supersession" else observed_id
    opportunities[route][field] = [_shadow_observation(route, observation_id)]
    shadow = _evaluate_shadow(saver, raw)
    assert shadow["passed"] is False
    assert shadow["decision"] == "invalid"
    assert f"{route} request identity is {expected_resolution}" in shadow["reason"]
    assert shadow["request_id_resolution"][route][expected_resolution] == 1


def test_promotion_shadow_producer_counts_one_interval_for_mixed_beneficiaries():
    opportunities, saver, raw = _shadow_fixture(["warmup", "trace-steady"])
    opportunities["producer_supersession"]["interval_observations"] = [
        _shadow_observation(
            "producer_supersession",
            ["warmup", "cmpl-trace-steady-0-a1b2c3d4"],
            finish_ns=51_000_000,
        )
    ]
    shadow = _evaluate_shadow(saver, raw)
    assert shadow["passed"] is True
    assert shadow["selected_route"] == "producer_supersession"
    assert shadow["potential_us"]["producer_supersession"] == 50_000.0
    assert shadow["request_id_resolution"]["producer_supersession"] == (
        _shadow_resolution(direct=1, cmpl_envelope=1)
    )


def test_promotion_shadow_fails_closed_on_duplicate_raw_request_ids():
    _opportunities, saver, raw = _shadow_fixture(["warmup", "trace-a", "trace-a"])
    shadow = _evaluate_shadow(saver, raw)
    assert shadow["passed"] is False
    assert shadow["decision"] == "invalid"
    assert "steady-state request identity boundary is invalid" in shadow["reason"]


def test_point_ssd_cleanup_defers_while_owned_server_absence_is_unproven(
    tmp_path,
):
    run_dir = tmp_path / "point"
    ssd = run_dir / "ssd"
    ssd.mkdir(parents=True)
    (ssd / "live.sqlite").write_bytes(b"live")
    competition_metrics._cleanup_point_ssd(
        run_dir,
        retain=True,
        deferred_reason="owned_server_process_group_not_confirmed_absent",
    )
    marker = json.loads(
        (run_dir / "ssd_payload_cleanup.json").read_text(encoding="utf-8")
    )
    assert ssd.is_dir()
    assert marker["removed"] is False
    assert marker["cleanup_deferred"] is True
    assert marker["deferred_reason"] == (
        "owned_server_process_group_not_confirmed_absent"
    )


def test_exact_replay_records_three_arrival_timing_distributions(monkeypatch):
    requests = [
        {
            "request_id": "request-a",
            "arrival_offset_ms": 0.0,
            "prompt_tokens": 8,
            "output_tokens": 2,
        },
        {
            "request_id": "request-b",
            "arrival_offset_ms": 1.0,
            "prompt_tokens": 8,
            "output_tokens": 2,
        },
    ]
    manifest = {"trace_sha256": "trace-sha", "arrival_process": {"request_rate": 2.0}}

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    async def fake_stream_completion(*_, request, **__):
        started = replay_adaptive_trace.time.monotonic()
        await asyncio.sleep(0)
        http_started = replay_adaptive_trace.time.monotonic()
        return {
            "request_id": request["request_id"],
            "response_request_id": request["request_id"],
            "completion_id": "completion",
            "success": True,
            "error": "",
            "started": started,
            "http_started": http_started,
            "finished": http_started,
            "ttft": 0.0,
            "itls": [],
            "text": "ok",
            "output_tokens": 2,
            "finish_reason": "length",
            "stream_done": True,
            "usage_authoritative": True,
            "right_censored": False,
        }

    monkeypatch.setattr(replay_adaptive_trace, "load_trace", lambda *_: (requests, manifest))
    monkeypatch.setattr(replay_adaptive_trace.aiohttp, "ClientSession", lambda **_: _Session())
    monkeypatch.setattr(replay_adaptive_trace, "_stream_completion", fake_stream_completion)
    result = asyncio.run(
        replay_adaptive_trace._run(
            SimpleNamespace(
                trace_path="trace.jsonl",
                manifest_path="manifest.json",
                num_prompts=2,
                request_rate=2.0,
                max_concurrency=1,
                timeout_s=1.0,
                base_url="http://unused",
                model="test-model",
                ttft_slo_ms=100.0,
                e2e_slo_ms=100.0,
            )
        )
    )
    assert result["schema_version"] == "saver.exact-trace-replay.v3"
    assert {
        name: result[name]
        for name in ("offered", "completed", "failed", "right_censored")
    } == {
        "offered": 2,
        "completed": 2,
        "failed": 0,
        "right_censored": 0,
    }
    assert result["input_throughput"] > 0.0
    assert result["output_throughput"] > 0.0
    assert result["total_token_throughput"] > result["output_throughput"]
    assert result["steady_state"]["warmup_requests_excluded"] == 1
    assert result["cached_tokens"] == [0, 0]
    assert result["cached_tokens_omitted_zero_count"] == 2
    assert result["steady_state"]["offered"] == 1
    assert result["steady_state"]["completed"] == 1
    tail_window = replay_adaptive_trace._throughput_window(
        [
            (
                {"prompt_tokens": 8},
                {"started": 10.0, "finished": 11.0, "success": True, "output_tokens": 2},
            ),
            (
                {"prompt_tokens": 8},
                {"started": 10.5, "finished": 13.0, "success": False, "right_censored": True, "output_tokens": 0},
            ),
        ]
    )
    assert tail_window["right_censored"] == 1
    assert tail_window["failed"] == 0
    assert tail_window["duration"] == pytest.approx(3.0)
    assert [
        row["request_id"]
        for row in result["arrival_replay"]["per_request_timing"]
    ] == ["request-a", "request-b"]
    for name in (
        "deadline_wakeup_lag_ms",
        "semaphore_client_queue_ms",
        "semaphore_acquire_to_http_started_ms",
        "dispatch_lag_ms",
    ):
        summary = result["arrival_replay"][name]
        assert summary["count"] == 2
        assert summary["max"] >= summary["p99"] >= summary["p95"] >= summary["p50"] >= 0.0


class _SseContent:
    def __init__(self, events):
        self._events = events

    async def iter_any(self):
        for event in self._events:
            yield event.encode("utf-8")


class _SseResponse:
    status = 200
    headers = {"X-Request-Id": "request-a"}

    def __init__(self, events):
        self.content = _SseContent(events)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class _SseSession:
    def __init__(self, events):
        self._events = events

    def post(self, *_args, **_kwargs):
        return _SseResponse(self._events)


def _sse_event(payload):
    return f"data: {json.dumps(payload)}\n\n"


def _stream_request():
    return {"request_id": "request-a", "prompt": "prompt", "output_tokens": 2}


def test_exact_replay_requires_complete_sse_before_counting_success():
    events = [
        _sse_event({"id": "completion-a", "choices": [{"text": "ok", "finish_reason": None}]}),
        _sse_event({"id": "completion-a", "choices": [{"text": "", "finish_reason": "length"}]}),
        _sse_event({"id": "completion-a", "choices": [], "usage": {"completion_tokens": 2}}),
        "data: [DONE]\n\n",
    ]
    result = asyncio.run(
        replay_adaptive_trace._stream_completion(
            _SseSession(events),
            url="http://unused/v1/completions",
            model="test-model",
            request=_stream_request(),
        )
    )
    assert result["success"] is True
    assert result["stream_done"] is True
    assert result["finish_reason"] == "length"
    assert result["usage_authoritative"] is True
    assert result["output_tokens"] == 2

    class _TimeoutSession:
        def post(self, *_args, **_kwargs):
            raise asyncio.TimeoutError()

    timeout = asyncio.run(
        replay_adaptive_trace._stream_completion(
            _TimeoutSession(),
            url="http://unused/v1/completions",
            model="test-model",
            request=_stream_request(),
        )
    )
    assert timeout["success"] is False
    assert timeout["right_censored"] is True


@pytest.mark.parametrize(
    ("events", "expected_error"),
    [
        (
            [
                _sse_event({"choices": [{"text": "ok", "finish_reason": "length"}]}),
                _sse_event({"choices": [], "usage": {"completion_tokens": 2}}),
            ],
            "terminal [DONE]",
        ),
        (
            [
                _sse_event({"choices": [{"text": "ok", "finish_reason": "abort"}]}),
                _sse_event({"choices": [], "usage": {"completion_tokens": 2}}),
                "data: [DONE]\n\n",
            ],
            "invalid finish_reason",
        ),
        (
            [
                _sse_event({"choices": [{"text": "ok", "finish_reason": "length"}]}),
                "data: [DONE]\n\n",
            ],
            "authoritative completion-token usage",
        ),
        (
            [
                _sse_event({"choices": [{"text": "ok", "finish_reason": "length"}]}),
                _sse_event({"choices": [], "usage": {"completion_tokens": 1}}),
                "data: [DONE]\n\n",
            ],
            "does not match requested output",
        ),
    ],
)
def test_exact_replay_rejects_incomplete_or_non_authoritative_sse(
    events,
    expected_error,
):
    result = asyncio.run(
        replay_adaptive_trace._stream_completion(
            _SseSession(events),
            url="http://unused/v1/completions",
            model="test-model",
            request=_stream_request(),
        )
    )
    assert result["success"] is False
    assert expected_error in result["error"]


def _exact_replay_inputs():
    requests = [
        {
            "request_id": "request-a",
            "arrival_offset_ms": 0.0,
            "output_tokens": 2,
        },
        {
            "request_id": "request-b",
            "arrival_offset_ms": 100.0,
            "output_tokens": 2,
        },
    ]
    manifest = {
        "trace_sha256": "trace-sha",
        "arrival_process": {"request_rate": 4.0},
    }
    scaled_offsets = [0.0, 0.1]
    offsets_sha256 = hashlib.sha256(
        json.dumps(scaled_offsets, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    timing_rows = [
        {
            "request_id": "request-a",
            "scheduled_offset_s": 0.0,
            "deadline_wakeup_offset_s": 0.001,
            "semaphore_acquired_offset_s": 0.002,
            "dispatch_offset_s": 0.003,
            "http_started_offset_s": 0.004,
            "deadline_wakeup_lag_ms": 1.0,
            "semaphore_client_queue_ms": 1.0,
            "semaphore_acquire_to_http_started_ms": 2.0,
        },
        {
            "request_id": "request-b",
            "scheduled_offset_s": 0.1,
            "deadline_wakeup_offset_s": 0.102,
            "semaphore_acquired_offset_s": 0.104,
            "dispatch_offset_s": 0.105,
            "http_started_offset_s": 0.106,
            "deadline_wakeup_lag_ms": 2.0,
            "semaphore_client_queue_ms": 2.0,
            "semaphore_acquire_to_http_started_ms": 2.0,
        },
    ]
    timing = {
        name: replay_adaptive_trace._arrival_timing_distribution_ms(
            [float(row[name]) for row in timing_rows]
        )
        for name in (
            "deadline_wakeup_lag_ms",
            "semaphore_client_queue_ms",
            "semaphore_acquire_to_http_started_ms",
        )
    }
    raw = {
        "schema_version": "saver.exact-trace-replay.v3",
        "request_ids": [request["request_id"] for request in requests],
        "response_ids": [request["request_id"] for request in requests],
        "offered": 2,
        "completed": 2,
        "failed": 0,
        "right_censored": 0,
        "output_lens": [2, 2],
        "generated_texts": ["output-a", "output-b"],
        "errors": ["", ""],
        "completion_integrity": {
            "success": [True, True],
            "finish_reasons": ["length", "length"],
            "stream_done": [True, True],
            "usage_authoritative": [True, True],
            "right_censored": [False, False],
            "generated_text_sha256": [
                hashlib.sha256(value.encode("utf-8")).hexdigest()
                for value in ("output-a", "output-b")
            ],
        },
        "start_times": [0.003, 0.105],
        "arrival_replay": {
            "trace_sha256": "trace-sha",
            "manifest_rate": 4.0,
            "offered_rate": 4.0,
            "scale": 1.0,
            "scaled_offsets_sha256": offsets_sha256,
            "per_request_timing": timing_rows,
            "max_dispatch_lag_ms": 5.0,
            **timing,
        },
    }
    return raw, manifest, requests


def test_exact_replay_evidence_reports_valid_arrival_timing_unchanged():
    raw, manifest, requests = _exact_replay_inputs()
    evidence = _exact_trace_replay_evidence(
        raw,
        manifest,
        requests,
        expected_offered_rate=4.0,
        max_dispatch_lag_ms=250.0,
        max_semaphore_queue_p95_ms=5.0,
        max_semaphore_queue_p99_ms=5.0,
        max_deadline_wakeup_p99_ms=5.0,
        max_dispatch_lag_p99_ms=5.0,
    )
    assert evidence["passed"] is True
    assert evidence["completion_integrity_valid"] is True
    assert evidence["per_request_timing_valid"] is True
    assert evidence["recomputed_max_dispatch_lag_ms"] == pytest.approx(5.0)
    assert evidence["arrival_timing"] == {
        name: raw["arrival_replay"][name]
        for name in (
            "deadline_wakeup_lag_ms",
            "semaphore_client_queue_ms",
            "semaphore_acquire_to_http_started_ms",
        )
    }
    strict = _exact_trace_replay_evidence(raw, manifest, requests)
    assert strict["passed"] is False
    assert strict["checks"]["semaphore_queue_p95"] is False


def test_exact_replay_evidence_fails_closed_for_legacy_or_missing_timing():
    raw, manifest, requests = _exact_replay_inputs()
    raw["schema_version"] = "saver.exact-trace-replay.v1"
    legacy = _exact_trace_replay_evidence(raw, manifest, requests)
    assert legacy["passed"] is False
    assert legacy["legacy_schema_fail_closed"] is True
    assert "legacy exact replay schema v1 is fail-closed" in legacy["reason"]

    raw, manifest, requests = _exact_replay_inputs()
    raw["schema_version"] = "saver.exact-trace-replay.v2"
    assert _exact_trace_replay_evidence(
        raw, manifest, requests
    )["legacy_schema_fail_closed"] is True

    raw, manifest, requests = _exact_replay_inputs()
    raw["completion_integrity"]["stream_done"][1] = False
    incomplete = _exact_trace_replay_evidence(raw, manifest, requests)
    assert incomplete["passed"] is False
    assert incomplete["checks"]["completion_integrity"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["generated_texts"].pop()
    assert _exact_trace_replay_evidence(
        raw, manifest, requests
    )["checks"]["completion_integrity"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["arrival_replay"].pop("semaphore_client_queue_ms")
    missing = _exact_trace_replay_evidence(raw, manifest, requests)
    assert missing["passed"] is False
    assert missing["checks"]["semaphore_client_queue_ms"] is False
    assert missing["arrival_timing"]["semaphore_client_queue_ms"] is None

    raw, manifest, requests = _exact_replay_inputs()
    raw["arrival_replay"]["deadline_wakeup_lag_ms"]["mean"] = float("nan")
    non_finite = _exact_trace_replay_evidence(raw, manifest, requests)
    assert non_finite["passed"] is False
    assert non_finite["checks"]["deadline_wakeup_lag_ms"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["start_times"][1] = 0.3
    raw["arrival_replay"]["max_dispatch_lag_ms"] = 0.0
    forged = _exact_trace_replay_evidence(raw, manifest, requests)
    assert forged["passed"] is False
    assert forged["checks"]["dispatch_lag"] is False
    assert forged["per_request_timing_valid"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["arrival_replay"]["per_request_timing"][0][
        "semaphore_client_queue_ms"
    ] += 1.0
    assert _exact_trace_replay_evidence(
        raw, manifest, requests
    )["per_request_timing_valid"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["arrival_replay"]["per_request_timing"].pop()
    assert _exact_trace_replay_evidence(
        raw, manifest, requests
    )["per_request_timing_valid"] is False

    raw, manifest, requests = _exact_replay_inputs()
    raw["arrival_replay"]["per_request_timing"][0][
        "deadline_wakeup_offset_s"
    ] = -1.0
    assert _exact_trace_replay_evidence(
        raw, manifest, requests
    )["per_request_timing_valid"] is False


def test_fixed_throughput_diagnostic_runs_only_locked_rates(monkeypatch, tmp_path):
    calls = []

    def fake_point(args, mode, rate, attempt, run_dir, port):
        calls.append((mode, rate, attempt, run_dir, port))
        return {
            "passed": True,
            "measurement_valid": True,
            "slo_sustainable": True,
            "offered_rps": rate,
            "raw": {
                "request_throughput": rate,
                "input_throughput": rate * 8,
                "output_throughput": rate * 2,
                "total_token_throughput": rate * 10,
                "request_goodput": rate,
                "steady_state": {
                    "request_throughput": rate * 0.9,
                    "input_throughput": rate * 7.2,
                    "output_throughput": rate * 1.8,
                    "total_token_throughput": rate * 9,
                    "request_goodput": rate * 0.9,
                },
            },
        }

    monkeypatch.setattr(competition_metrics, "_run_goodput_point", fake_point)
    root = tmp_path / "fixed-throughput"
    root.mkdir()
    result = competition_metrics.run_throughput(
        SimpleNamespace(
            diagnostic=True,
            _throughput_diagnostic_rates=[1.0, 2.0],
            throughput_diagnostic_confirmations=1,
            port_base=19000,
        ),
        ["native", "saver-offload"],
        root,
    )
    assert result["search_performed"] is False
    assert result["performance_claim_eligible"] is False
    assert [(mode, rate) for mode, rate, *_ in calls] == [
        ("native", 1.0),
        ("native", 2.0),
        ("saver-offload", 1.0),
        ("saver-offload", 2.0),
    ]
    point = result["modes"]["saver-offload"]["fixed_points"][1]
    assert point["total_token_throughput_tok_s"] == 20.0
    assert point["steady_state"]["total_token_throughput_tok_s"] == 18.0

    invalid_calls = []

    def invalid_measurement(*point_args, **_point_kwargs):
        invalid_calls.append(point_args[2:4])
        return {
            "passed": False,
            "measurement_valid": False,
            "measurement_reason": "arrival gate",
        }

    monkeypatch.setattr(
        competition_metrics, "_run_goodput_point", invalid_measurement
    )
    stopped_root = tmp_path / "stopped-throughput"
    stopped_root.mkdir()
    with pytest.raises(RuntimeError, match="stopped at invalid measurement"):
        competition_metrics.run_throughput(
            SimpleNamespace(
                diagnostic=True,
                _throughput_diagnostic_rates=[1.0, 2.0],
                throughput_diagnostic_confirmations=1,
                port_base=19000,
            ),
            ["native", "saver-offload"],
            stopped_root,
        )
    assert invalid_calls == [(1.0, 1)]
    assert competition_metrics._read_working_set_tokens(
        tmp_path,
        {
            "config": {
                "workload_contract": {
                    "working_set_cacheable_tokens": 4080,
                }
            }
        },
    ) == 4080


def test_fixed_throughput_diagnostic_keeps_slo_saturated_measurement(monkeypatch, tmp_path):
    calls = []

    def fake_point(_args, mode, rate, attempt, run_dir, port):
        calls.append((mode, rate, attempt, run_dir, port))
        saturated = rate == 2.0
        return {
            "passed": not saturated,
            "measurement_valid": True,
            "measurement_reason": "",
            "slo_sustainable": not saturated,
            "reason": "SLO fraction=0.9000" if saturated else "",
            "raw": {
                "request_throughput": rate,
                "input_throughput": rate * 8,
                "output_throughput": rate * 2,
                "total_token_throughput": rate * 10,
                "request_goodput": rate * (0.9 if saturated else 1.0),
                "steady_state": {
                    "request_throughput": rate * 0.9,
                    "input_throughput": rate * 7.2,
                    "output_throughput": rate * 1.8,
                    "total_token_throughput": rate * 9,
                    "request_goodput": rate * (0.81 if saturated else 0.9),
                },
            },
        }

    monkeypatch.setattr(competition_metrics, "_run_goodput_point", fake_point)
    root = tmp_path / "slo-saturated-fixed-throughput"
    root.mkdir()
    result = competition_metrics.run_throughput(
        SimpleNamespace(
            diagnostic=True,
            _throughput_diagnostic_rates=[1.0, 2.0],
            throughput_diagnostic_confirmations=2,
            port_base=19000,
        ),
        ["native"],
        root,
    )
    assert [(rate, attempt) for _mode, rate, attempt, *_ in calls] == [
        (1.0, 1),
        (1.0, 2),
        (2.0, 1),
        (2.0, 2),
    ]
    summary = result["modes"]["native"]
    assert summary["evidence_valid"] is True
    assert summary["all_points_passed"] is False
    saturated = summary["fixed_points"][1]
    assert saturated["measurement_valid_attempts"] == 2
    assert saturated["all_attempts_measurement_valid"] is True
    assert saturated["slo_sustainable_attempts"] == 0
    assert saturated["all_attempts_slo_sustainable"] is False
    assert saturated["request_goodput_rps"] == pytest.approx(1.8)


@pytest.mark.parametrize(
    ("mutate", "invalid_field"),
    [
        (
            lambda raw: raw.pop("request_goodput"),
            "raw.request_goodput",
        ),
        (
            lambda raw: raw.__setitem__("output_throughput", float("nan")),
            "raw.output_throughput",
        ),
        (
            lambda raw: raw["steady_state"].__setitem__(
                "input_throughput", float("inf")
            ),
            "raw.steady_state.input_throughput",
        ),
        (
            lambda raw: raw.__setitem__("total_token_throughput", -1.0),
            "raw.total_token_throughput",
        ),
    ],
)
def test_fixed_throughput_diagnostic_rejects_invalid_raw_metrics(
    monkeypatch,
    tmp_path,
    mutate,
    invalid_field,
):
    calls = []

    def fake_point(_args, _mode, rate, attempt, _run_dir, _port):
        calls.append((rate, attempt))
        raw = {
            "request_throughput": rate,
            "input_throughput": rate * 8,
            "output_throughput": rate * 2,
            "total_token_throughput": rate * 10,
            "request_goodput": rate,
            "steady_state": {
                "request_throughput": rate * 0.9,
                "input_throughput": rate * 7.2,
                "output_throughput": rate * 1.8,
                "total_token_throughput": rate * 9,
                "request_goodput": rate * 0.9,
            },
        }
        mutate(raw)
        return {
            "passed": True,
            "measurement_valid": True,
            "measurement_reason": "",
            "slo_sustainable": True,
            "raw": raw,
        }

    monkeypatch.setattr(competition_metrics, "_run_goodput_point", fake_point)
    root = tmp_path / f"invalid-{invalid_field.replace('.', '-')}"
    root.mkdir()
    with pytest.raises(RuntimeError, match="stopped at invalid measurement") as exc:
        competition_metrics.run_throughput(
            SimpleNamespace(
                diagnostic=True,
                _throughput_diagnostic_rates=[1.0, 2.0],
                throughput_diagnostic_confirmations=2,
                port_base=19000,
            ),
            ["native"],
            root,
        )
    assert invalid_field in str(exc.value)
    assert calls == [(1.0, 1)]


@pytest.mark.parametrize(
    ("mutate", "invalid_field"),
    [
        (
            lambda raw: raw.__setitem__("request_throughput", float("nan")),
            "raw.request_throughput",
        ),
        (
            lambda raw: raw.pop("request_goodput"),
            "raw.request_goodput",
        ),
    ],
)
def test_formal_goodput_point_fails_closed_on_invalid_raw_metrics(
    monkeypatch,
    tmp_path,
    mutate,
    invalid_field,
):
    raw = {
        "completed": 1,
        "failed": 0,
        "request_throughput": 1.0,
        "input_throughput": 8.0,
        "output_throughput": 2.0,
        "total_token_throughput": 10.0,
        "request_goodput": 1.0,
        "steady_state": {
            "request_throughput": 0.9,
            "input_throughput": 7.2,
            "output_throughput": 1.8,
            "total_token_throughput": 9.0,
            "request_goodput": 0.9,
        },
    }
    mutate(raw)
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")

    class Sampler:
        def __init__(self, *_args, **_kwargs):
            pass

        def start(self):
            return None

        def stop(self):
            return {"valid": True}

    server_args = SimpleNamespace(
        _git_commit="qualified-commit",
        _git_dirty=False,
        _metrics_path="metrics",
        _metrics_run_id="run",
    )
    monkeypatch.setattr(competition_metrics, "_server_args", lambda *_args: server_args)
    monkeypatch.setattr(
        competition_metrics, "_start_server", lambda _args: SimpleNamespace(pid=1)
    )
    monkeypatch.setattr(
        competition_metrics,
        "_qualified_commit_evidence",
        lambda *_args, **_kwargs: {"passed": True, "reason": ""},
    )
    monkeypatch.setattr(
        competition_metrics, "_build_vllm_bench_command", lambda *_args, **_kwargs: ["bench"]
    )
    monkeypatch.setattr(competition_metrics, "_SystemMetricsSampler", Sampler)
    monkeypatch.setattr(
        competition_metrics.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(competition_metrics, "_find_saved_result", lambda _dir: raw_path)
    monkeypatch.setattr(
        competition_metrics,
        "_analyze_trace_outputs",
        lambda *_args, **_kwargs: {
            "integrity_passed": True,
            "same_boundary_correctness": {},
            "reuse_ledger": {},
        },
    )
    monkeypatch.setattr(
        competition_metrics,
        "_same_boundary_correctness_gate",
        lambda *_args, **_kwargs: {"passed": True, "reason": ""},
    )
    monkeypatch.setattr(
        competition_metrics,
        "_exact_trace_replay_evidence",
        lambda *_args, **_kwargs: {"passed": True, "reason": ""},
    )
    monkeypatch.setattr(competition_metrics.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(competition_metrics, "_collect_saver_internals", lambda *_args: {})
    monkeypatch.setattr(
        competition_metrics,
        "_policy_attribution_evidence",
        lambda *_args, **_kwargs: {"passed": True, "reason": ""},
    )
    monkeypatch.setattr(
        competition_metrics, "_finalize_reuse_ledger", lambda ledger, *_args, **_kwargs: ledger
    )
    monkeypatch.setattr(competition_metrics, "_saver_policy_identity", lambda *_args: {})
    monkeypatch.setattr(competition_metrics, "_system_overhead", lambda *_args: {})
    monkeypatch.setattr(competition_metrics, "_terminate_owned_server", lambda _server: None)

    result = competition_metrics._run_goodput_point(
        SimpleNamespace(
            diagnostic=False,
            connectivity_only=False,
            num_prompts=1,
            resource_sample_interval_s=1.0,
            point_timeout_s=1.0,
            ttft_slo_ms=1000.0,
            e2e_slo_ms=5000.0,
            settle_seconds=0.0,
            min_achieved_fraction=0.99,
            slo_success_fraction=0.99,
            _trace_requests=[],
            _trace_manifest={},
            _trace_path=None,
        ),
        "native",
        1.0,
        1,
        tmp_path / "point",
        19000,
    )
    assert result["passed"] is False
    assert result["performance_claim_eligible"] is False
    assert result["measurement_valid"] is False
    assert invalid_field in result["reason"]
    assert invalid_field in result["measurement_reason"]


@pytest.mark.parametrize(
    ("diagnostic", "phase"),
    [(True, "all"), (False, "throughput")],
)
def test_fixed_throughput_cli_rejects_search_capable_modes(diagnostic, phase):
    args = SimpleNamespace(
        diagnostic=diagnostic,
        phase=phase,
        throughput_diagnostic_rates="1,2",
    )
    with pytest.raises(SystemExit, match="requires --diagnostic"):
        competition_metrics._parse_throughput_diagnostic_rates(args)

    args.diagnostic = True
    args.phase = "throughput"
    assert competition_metrics._parse_throughput_diagnostic_rates(args) == [
        1.0,
        2.0,
    ]


@pytest.mark.parametrize("connector_mode", ["native", "apc", "lmcache-cpu"])
def test_working_set_ssd_fit_limit_is_saver_only(connector_mode):
    args = SimpleNamespace(connector_mode=connector_mode, saver_ssd_gb=0.25)
    assert saver_bench._working_set_ssd_capacity_bytes(args) is None

    args.connector_mode = "saver-offload"
    assert saver_bench._working_set_ssd_capacity_bytes(args) == int(
        0.25 * 1024**3
    )


def _capacity_manifest(
    prefix_index,
    key,
    *,
    finalized=False,
    requested_key_ids=None,
    selected_key_ids=None,
):
    requested = list([key] if requested_key_ids is None else requested_key_ids)
    selected = list([key] if selected_key_ids is None else selected_key_ids)
    return {
        "event": (
            "capacity_store_manifest_finalized"
            if finalized
            else "capacity_store_manifest_published"
        ),
        "success": True,
        "failure_code": "",
        "run_nonce": "nonce",
        "evidence_contract": "saver.capacity-boundary.v1",
        "capacity_role": "materialize",
        "prefix_index": prefix_index,
        "requested_key_ids": requested,
        "requested_blocks": len(requested),
        "selected_key_ids": selected,
        "selected_blocks": len(selected),
        "primary_selected_key_ids": selected,
        "primary_selected_blocks": len(selected),
    }


def _ssd_store_event(*, completed=(), pending=(), policy=(), failure_code=""):
    return {
        "event": "ssd_store_complete",
        "success": True,
        "failure_code": failure_code,
        "completed_key_ids": list(completed),
        "policy_skipped_key_ids": list(policy),
        "resource_skipped_key_ids": [],
        "skipped_existing_key_ids": [],
        "skipped_pending_key_ids": list(pending),
    }


def test_capacity_store_barrier_requires_manifest_store_coverage():
    events = [
        _capacity_manifest(0, "key-a"),
        _capacity_manifest(1, "key-b"),
        _capacity_manifest(0, "key-a", finalized=True),
        _capacity_manifest(1, "key-b", finalized=True),
        _ssd_store_event(completed=("key-a",), pending=("key-b",)),
        _ssd_store_event(completed=("key-b",)),
    ]
    ready = saver_bench._capacity_store_manifest_status(
        {"events": events, "parse_errors": [], "foreign_events": []},
        run_nonce="nonce",
        expected_prefix_count=2,
    )
    assert ready["ready"] is True
    assert ready["completed_requested_key_count"] == 2


def test_capacity_store_barrier_targets_full_requested_geometry_not_primary_selection():
    # A primary admission may keep only one of the two requested keys.  It is
    # not enough to see its 128/256-style selected half: recovery is released
    # only after every requested key has a current-run SSD completion.
    requested = ["key-a", "key-b"]
    events = [
        _capacity_manifest(
            0,
            "key-a",
            requested_key_ids=requested,
            selected_key_ids=["key-a"],
        ),
        _capacity_manifest(
            0,
            "key-a",
            finalized=True,
            requested_key_ids=requested,
            selected_key_ids=["key-a"],
        ),
        _ssd_store_event(completed=("key-a",), pending=("key-b",)),
    ]
    waiting = saver_bench._capacity_store_manifest_status(
        {"events": events, "parse_errors": [], "foreign_events": []},
        run_nonce="nonce",
        expected_prefix_count=1,
    )
    assert waiting["ready"] is False
    assert waiting["missing_key_ids"] == ["key-b"]
    assert waiting["manifest_requested_key_count"] == 2
    assert waiting["manifest_selected_key_count"] == 1

    completed = saver_bench._capacity_store_manifest_status(
        {
            "events": [*events, _ssd_store_event(completed=("key-b",))],
            "parse_errors": [],
            "foreign_events": [],
        },
        run_nonce="nonce",
        expected_prefix_count=1,
    )
    assert completed["ready"] is True
    assert completed["completed_requested_key_count"] == 2
    assert completed["completed_selected_key_count"] == 1

    policy_skipped = saver_bench._capacity_store_manifest_status(
        {
            "events": [*events, _ssd_store_event(policy=("key-b",))],
            "parse_errors": [],
            "foreign_events": [],
        },
        run_nonce="nonce",
        expected_prefix_count=1,
    )
    assert policy_skipped == {
        "ready": False,
        "fatal_reason": "ssd_store_policy_skipped",
    }

    inconsistent_primary_count = copy.deepcopy(events)
    inconsistent_primary_count[0]["primary_selected_blocks"] = 2
    assert saver_bench._capacity_store_manifest_status(
        {
            "events": inconsistent_primary_count,
            "parse_errors": [],
            "foreign_events": [],
        },
        run_nonce="nonce",
        expected_prefix_count=1,
    ) == {
        "ready": False,
        "fatal_reason": "invalid_capacity_store_selection",
    }

    bad_cases = [
        (
            events[:-1],
            2,
            "",
        ),
        (
            [*events, {"event": "ssd_load_rejected"}],
            2,
            "ssd_load_rejected",
        ),
        (
            [
                _capacity_manifest(0, "key-a"),
                _capacity_manifest(0, "key-a", finalized=True),
                _ssd_store_event(policy=("key-a",)),
            ],
            1,
            "ssd_store_policy_skipped",
        ),
        (
            [_capacity_manifest(2, "key-a")],
            1,
            "unexpected_capacity_store_manifest_prefix",
        ),
        (
            [
                _capacity_manifest(0, "key-a"),
                _capacity_manifest(0, "key-a", finalized=True),
                _ssd_store_event(
                    completed=("key-a",),
                    failure_code="short_write",
                ),
            ],
            1,
            "short_write",
        ),
    ]
    for bad_events, expected_prefix_count, failure in bad_cases:
        status = saver_bench._capacity_store_manifest_status(
            {
                "events": bad_events,
                "parse_errors": [],
                "foreign_events": [],
            },
            run_nonce="nonce",
            expected_prefix_count=expected_prefix_count,
        )
        assert status["ready"] is False
        assert status["fatal_reason"] == failure


def test_capacity_store_barrier_ignores_only_unfinished_jsonl_tail(tmp_path):
    run_id = "run"
    path = tmp_path / f"{run_id}.scheduler.jsonl"
    event = {"run_id": run_id, "event": "valid"}
    path.write_bytes(
        (json.dumps(event) + "\n").encode("utf-8") + b'{"run_id":"run"'
    )
    args = SimpleNamespace(_metrics_run_id=run_id, _metrics_path=str(tmp_path))
    live = saver_bench._read_capacity_store_barrier_raw_metrics(args)
    assert live["events"] == [event]
    assert live["parse_errors"] == []

    path.write_bytes(path.read_bytes() + b"} broken\n")
    invalid = saver_bench._read_capacity_store_barrier_raw_metrics(args)
    assert len(invalid["parse_errors"]) == 1


def _server_kwargs(mode):
    return dict(model="Qwen/Qwen3-4B", model_path="/models/qwen", served_model_name="qwen", port=18910, max_model_len=1024, gpu_util=.6, max_num_seqs=2, connector_mode=mode, lmcache_cpu_gb=1, wsl=False)


def test_baseline_and_lmcache_server_commands_preserve_identity_and_metrics_contract():
    native = saver_bench._build_server_cmd(**_server_kwargs("native"), enable_request_id_headers=True)
    assert "--no-enable-prefix-caching" in native and "--enable-request-id-headers" in native
    lmcache = saver_bench._build_server_cmd(**_server_kwargs("lmcache-cpu"))
    config = json.loads(lmcache[lmcache.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert extra["lmcache.internal_api_server_enabled"] is True
    assert extra["lmcache.internal_api_server_host"] == "127.0.0.1"


def test_server_command_forwards_fixed_gpu_block_count():
    command = saver_bench._build_server_cmd(
        **_server_kwargs("native"),
        num_gpu_blocks_override=727,
    )

    option = command.index("--num-gpu-blocks-override")
    assert command[option + 1] == "727"


@pytest.mark.parametrize(
    (
        "persistence_mode",
        "admission_mode",
        "backing_mode",
        "expected_blocks",
        "expected_factor",
    ),
    [
        ("run", "adaptive", "deferred", 64, 4),
        ("restart", "adaptive", "eager", 16, 1),
        ("run", "adaptive", "eager", 16, 1),
        ("run", "all", "deferred", 16, 1),
    ],
)
def test_store_frontier_defaults_are_performance_path_only(
    persistence_mode,
    admission_mode,
    backing_mode,
    expected_blocks,
    expected_factor,
):
    probation = saver_bench._effective_store_probation_config(
        None,
        persistence_mode=persistence_mode,
        store_admission_mode=admission_mode,
        backing_mode=backing_mode,
        block_tokens=16,
    )
    factor = saver_bench._effective_store_frontier_growth_factor(
        None,
        persistence_mode=persistence_mode,
        store_admission_mode=admission_mode,
        backing_mode=backing_mode,
    )
    assert probation["requested_tokens"] is None
    assert probation["effective_blocks"] == expected_blocks
    assert probation["effective_tokens"] == expected_blocks * 16
    assert probation["default_blocks"] == expected_blocks
    assert factor == expected_factor


@pytest.mark.parametrize("workload, enabled", [("shared_flight", False), ("partial_prefix", False), ("shared_flight", True)])
def test_service_gate_workloads_fail_closed_without_explicit_evidence(workload, enabled):
    args = SimpleNamespace(service_gate_evidence=enabled, service_gate_block_tokens=16, workload=workload,
        connector_mode="saver-offload", metrics_mode="diagnostic", output_dir="tmp/gate",
        require_offload_roundtrip=True, max_num_seqs=2, ablation=None)
    if enabled:
        assert saver_bench._validate_service_gate_evidence_args(args) is True
    else:
        with pytest.raises(SystemExit, match="requires --service-gate-evidence"):
            saver_bench._validate_service_gate_evidence_args(args)


_CAPACITY_SCHEMA = "saver.capacity-boundary.v1"


def _capacity_client_record(role, request_id):
    return {
        "prefix_index": 0,
        "role": role,
        "schema": _CAPACITY_SCHEMA,
        "run_nonce": "capacity-nonce",
        "request_id": request_id,
        "response_request_id": request_id,
        "request_id_match": True,
        "success": True,
        "prompt_tokens_expected": 32,
        "prompt_tokens_actual": 32,
        "prompt_token_ids_sha256": "prompt-sha",
        "prompt_sha256": "prompt-sha",
        "output_sha256": "output-sha",
        "api_cached_tokens": 0 if role == "materialize" else 16,
    }


def _capacity_raw_event(name, request_id, role, timestamp_ns, **fields):
    return {
        "event": name,
        "success": True,
        "timestamp_ns": timestamp_ns,
        "evidence_contract": _CAPACITY_SCHEMA,
        "request_id": request_id,
        "run_nonce": "capacity-nonce",
        "prefix_index": 0,
        "capacity_role": role,
        "prompt_tokens": 32,
        "prompt_token_ids_sha256": "prompt-sha",
        **fields,
    }


def _capacity_raw_inputs(*, ssd_recovery):
    materialize_id = "saver-capacity:capacity-nonce:p000000:materialize"
    reference_id = "saver-capacity:capacity-nonce:p000000:reference"
    recovery_id = "saver-capacity:capacity-nonce:p000000:recovery"
    records = [
        _capacity_client_record("materialize", materialize_id),
        _capacity_client_record("reference", reference_id),
        _capacity_client_record("recovery", recovery_id),
    ]
    materialized_key = "ssd-key" if ssd_recovery else "backing-key"
    events = [
        _capacity_raw_event(
            "capacity_scheduler_boundary_observed",
            materialize_id,
            "materialize",
            1,
            block_tokens=16,
            gpu_local_tokens=0,
        ),
        _capacity_raw_event(
            "capacity_store_manifest_published",
            materialize_id,
            "materialize",
            2,
            failure_code="",
            requested_key_ids=[materialized_key],
            selected_key_ids=[materialized_key],
            selected_blocks=1,
        ),
        _capacity_raw_event(
            "capacity_store_manifest_finalized",
            materialize_id,
            "materialize",
            3,
            failure_code="",
            requested_key_ids=[materialized_key],
            selected_key_ids=[materialized_key],
            selected_blocks=1,
        ),
        _capacity_raw_event(
            "capacity_scheduler_boundary_observed",
            reference_id,
            "reference",
            10,
            block_tokens=16,
            gpu_local_tokens=16,
        ),
    ]
    if not ssd_recovery:
        events.extend(
            [
                {
                    "event": "ssd_store_complete",
                    "success": True,
                    "timestamp_ns": 5,
                    "completed_key_ids": [materialized_key],
                },
                _capacity_raw_event(
                "capacity_scheduler_boundary_observed",
                recovery_id,
                "recovery",
                11,
                block_tokens=16,
                gpu_local_tokens=16,
                ),
            ]
        )
        aggregate = {
            "capacity_boundary": {
                "completed_request_count": 0,
                "completed_request_ids": [],
                "complete_tokens": 0,
                "cpu_complete_tokens": 0,
                "ssd_complete_tokens": 0,
            }
        }
        return {
            "client_contract_passed": True,
            "expected_prefix_count": 1,
            "client_records": records,
            "materialization_store_barrier": {"ready": True},
            "materialization_store_barriers": [
                {
                    "prefix_index": 0,
                    "expected_prefix_count": 1,
                    "ready": True,
                }
            ],
        }, {
            "events": events,
            "parse_errors": [],
            "foreign_events": [],
        }, aggregate

    common = {
        "block_tokens": 16,
        "gpu_local_tokens": 16,
        "expected_kv_groups": 1,
        "blocks": 1,
        "tokens": 16,
        "completed_key_ids": ["ssd-key"],
        "key_position_pairs": [
            {
                "key_id": "ssd-key",
                "group_index": 0,
                "logical_position": 1,
                "source": "ssd",
            }
        ],
        "complete_group_positions": [1],
        "cpu_complete_group_positions": [],
        "ssd_complete_group_positions": [1],
        "complete_tokens": 16,
        "cpu_complete_tokens": 0,
        "ssd_complete_tokens": 16,
    }
    events.extend(
        [
            {
                "event": "ssd_store_complete",
                "success": True,
                "timestamp_ns": 15,
                "completed_key_ids": ["ssd-key"],
            },
            _capacity_raw_event(
                "capacity_scheduler_boundary_observed",
                recovery_id,
                "recovery",
                11,
                block_tokens=16,
                gpu_local_tokens=16,
            ),
            {
                "event": "ssd_load_complete",
                "success": True,
                "timestamp_ns": 20,
                "completed_key_ids": ["ssd-key"],
            },
            {
                "event": "promotion_gpu_load_completed",
                "success": True,
                "timestamp_ns": 30,
                "request_id": recovery_id,
                "completed_key_ids": ["ssd-key"],
            },
            _capacity_raw_event(
                "capacity_external_gpu_load_prepared",
                recovery_id,
                "recovery",
                40,
                **common,
            ),
            _capacity_raw_event(
                "capacity_external_gpu_load_completed",
                recovery_id,
                "recovery",
                50,
                **common,
            ),
        ]
    )
    aggregate = {
        "capacity_boundary": {
            "completed_request_count": 1,
            "completed_request_ids": [recovery_id],
            "complete_tokens": 16,
            "cpu_complete_tokens": 0,
            "ssd_complete_tokens": 16,
        }
    }
    return {
        "client_contract_passed": True,
        "expected_prefix_count": 1,
        "client_records": records,
        "materialization_store_barrier": {"ready": True},
        "materialization_store_barriers": [
            {
                "prefix_index": 0,
                "expected_prefix_count": 1,
                "ready": True,
            }
        ],
    }, {
        "events": events,
        "parse_errors": [],
        "foreign_events": [],
    }, aggregate


def test_capacity_raw_oracle_accepts_full_gpu_and_ssd_causal_chain():
    client, raw, aggregate = _capacity_raw_inputs(ssd_recovery=False)
    full_gpu = saver_bench._validate_capacity_boundary_evidence(
        client, raw, aggregate
    )
    assert full_gpu["passed"] is True
    assert full_gpu["classification"] == "pass"
    assert full_gpu["raw_complete_tokens"] == 0
    assert full_gpu["aggregate_reconciled"] is True

    client, raw, aggregate = _capacity_raw_inputs(ssd_recovery=True)
    ssd = saver_bench._validate_capacity_boundary_evidence(client, raw, aggregate)
    assert ssd["passed"] is True
    assert ssd["raw_ssd_complete_tokens"] == 16
    assert all(item["ssd_chain_valid"] for item in ssd["per_request"])
    assert ssd["per_prefix_store_barriers_valid"] is True

    missing_per_prefix_barriers = copy.deepcopy(client)
    missing_per_prefix_barriers.pop("materialization_store_barriers")
    missing_barriers = saver_bench._validate_capacity_boundary_evidence(
        missing_per_prefix_barriers, raw, aggregate
    )
    assert missing_barriers["passed"] is False
    assert missing_barriers["per_prefix_store_barriers_valid"] is False

    enveloped_raw = copy.deepcopy(raw)
    client_ids = {
        record["request_id"] for record in client["client_records"]
    }
    for event in enveloped_raw["events"]:
        if event.get("request_id") in client_ids:
            event["request_id"] = f"cmpl-{event['request_id']}-0-deadbeef"
    enveloped_aggregate = copy.deepcopy(aggregate)
    enveloped_aggregate["capacity_boundary"]["completed_request_ids"] = [
        f"cmpl-{request_id}-0-deadbeef"
        for request_id in aggregate["capacity_boundary"]["completed_request_ids"]
    ]
    enveloped = saver_bench._validate_capacity_boundary_evidence(
        client,
        enveloped_raw,
        enveloped_aggregate,
    )
    assert enveloped["passed"] is True
    assert enveloped["foreign_capacity_event_count"] == 0
    assert enveloped["request_id_resolution_counts"]["cmpl_envelope"] > 0

    foreign_promotion_raw = copy.deepcopy(enveloped_raw)
    foreign_promotion_raw["events"].append(
        {
            "event": "promotion_gpu_load_completed",
            "success": True,
            "timestamp_ns": 45,
            "request_id": "cmpl-unrelated-request-0-deadbeef",
            "completed_key_ids": ["ssd-key"],
        }
    )
    foreign_promotion = saver_bench._validate_capacity_boundary_evidence(
        client,
        foreign_promotion_raw,
        enveloped_aggregate,
    )
    assert foreign_promotion["passed"] is False
    assert foreign_promotion["foreign_promotion_event_count"] == 1


def test_capacity_raw_oracle_rejects_cross_request_ssd_key_ownership():
    client, raw, aggregate = _capacity_raw_inputs(ssd_recovery=True)
    reference_id = client["client_records"][1]["request_id"]
    recovery_id = client["client_records"][2]["request_id"]
    bad_raw = copy.deepcopy(raw)
    for event in bad_raw["events"]:
        if (
            event.get("event") == "capacity_scheduler_boundary_observed"
            and event.get("request_id") == reference_id
        ):
            event["gpu_local_tokens"] = 16
    recovery_external_events = [
        event
        for event in bad_raw["events"]
        if event.get("event") in {
            "capacity_external_gpu_load_prepared",
            "capacity_external_gpu_load_completed",
        }
        and event.get("request_id") == recovery_id
    ]
    for event in recovery_external_events:
        duplicate = copy.deepcopy(event)
        duplicate["request_id"] = reference_id
        duplicate["capacity_role"] = "reference"
        duplicate["timestamp_ns"] -= 5
        bad_raw["events"].append(duplicate)
    bad_aggregate = copy.deepcopy(aggregate)
    bad_aggregate["capacity_boundary"] = {
        "completed_request_count": 2,
        "completed_request_ids": [reference_id, recovery_id],
        "complete_tokens": 32,
        "cpu_complete_tokens": 0,
        "ssd_complete_tokens": 32,
    }
    bad = saver_bench._validate_capacity_boundary_evidence(
        client, bad_raw, bad_aggregate
    )
    assert bad["passed"] is False
    recovery = next(
        item for item in bad["per_request"] if item["request_id"] == recovery_id
    )
    assert recovery["ssd_chain_valid"] is False
    assert recovery["ssd_chain_failures"] == ["ssd-key:multiple_request_owners"]


def test_capacity_raw_oracle_rejects_missing_late_or_ambiguous_ssd_chain():
    client, raw, aggregate = _capacity_raw_inputs(ssd_recovery=True)
    missing_store_raw = copy.deepcopy(raw)
    missing_store_raw["events"] = [
        event
        for event in missing_store_raw["events"]
        if event.get("event") != "ssd_store_complete"
    ]
    missing_store = saver_bench._validate_capacity_boundary_evidence(
        client, missing_store_raw, aggregate
    )
    assert missing_store["passed"] is False
    recovery_id = client["client_records"][2]["request_id"]
    recovery = next(
        item
        for item in missing_store["per_request"]
        if item["request_id"] == recovery_id
    )
    assert recovery["ssd_chain_failures"] == [
        "ssd-key:missing_or_late_causal_chain"
    ]

    late_store_raw = copy.deepcopy(raw)
    for event in late_store_raw["events"]:
        if event.get("event") == "ssd_store_complete":
            event["timestamp_ns"] = 21
            break
    late_store = saver_bench._validate_capacity_boundary_evidence(
        client, late_store_raw, aggregate
    )
    assert late_store["passed"] is False
    late_recovery = next(
        item
        for item in late_store["per_request"]
        if item["request_id"] == recovery_id
    )
    assert late_recovery["ssd_chain_failures"] == [
        "ssd-key:missing_or_late_causal_chain"
    ]

    duplicate_raw = copy.deepcopy(raw)
    duplicate_raw["events"].append(
        {
            "event": "ssd_store_complete",
            "success": True,
            "timestamp_ns": 16,
            "completed_key_ids": ["ssd-key"],
        }
    )
    duplicate = saver_bench._validate_capacity_boundary_evidence(
        client, duplicate_raw, aggregate
    )
    assert duplicate["passed"] is False
    recovery = next(
        item for item in duplicate["per_request"] if item["request_id"] == recovery_id
    )
    assert recovery["ssd_chain_valid"] is False
    assert recovery["ssd_chain_failures"] == ["ssd-key:ambiguous_causal_chain"]

    rejected_raw = copy.deepcopy(raw)
    rejected_raw["events"].append(
        {
            "event": "ssd_load_rejected",
            "success": False,
            "timestamp_ns": 25,
            "key_id": "ssd-key",
            "failure_code": "checksum_mismatch",
        }
    )
    rejected = saver_bench._validate_capacity_boundary_evidence(
        client, rejected_raw, aggregate
    )
    assert rejected["passed"] is False
    rejected_recovery = next(
        item
        for item in rejected["per_request"]
        if item["request_id"] == recovery_id
    )
    assert rejected_recovery["ssd_chain_failures"] == [
        "ssd-key:failed_ssd_event"
    ]


def test_capacity_raw_oracle_rejects_aggregate_noise_and_foreign_capacity_event():
    client, raw, aggregate = _capacity_raw_inputs(ssd_recovery=True)
    noisy_aggregate = copy.deepcopy(aggregate)
    noisy_aggregate["capacity_boundary"]["completed_request_ids"] = [
        "unrelated-request"
    ]
    noisy = saver_bench._validate_capacity_boundary_evidence(
        client, raw, noisy_aggregate
    )
    assert noisy["passed"] is False
    assert noisy["aggregate_reconciled"] is False

    foreign_raw = copy.deepcopy(raw)
    foreign_raw["events"].append(
        _capacity_raw_event(
            "capacity_scheduler_boundary_observed",
            "unrelated-request",
            "recovery",
            60,
            block_tokens=16,
            gpu_local_tokens=32,
        )
    )
    foreign = saver_bench._validate_capacity_boundary_evidence(
        client, foreign_raw, aggregate
    )
    assert foreign["passed"] is False
    assert foreign["foreign_capacity_event_count"] == 1

    parse_error_raw = copy.deepcopy(raw)
    parse_error_raw["parse_errors"] = [{"error": "invalid json"}]
    assert saver_bench._validate_capacity_boundary_evidence(
        client, parse_error_raw, aggregate
    )["passed"] is False

    failed_raw = copy.deepcopy(raw)
    failed_raw["events"].append(
        _capacity_raw_event(
            "capacity_external_gpu_load_completed",
            client["client_records"][2]["request_id"],
            "recovery",
            60,
            success=False,
            failure_code="incomplete_kv_group",
        )
    )
    failed = saver_bench._validate_capacity_boundary_evidence(
        client, failed_raw, aggregate
    )
    assert failed["passed"] is False
    assert failed["classification"] == "invalid_measurement"
    assert failed["boundary_eligible_failure"] is False
    assert failed["failure_codes"] == ["incomplete_kv_group"]


def test_capacity_diagnostic_is_isolated_from_formal_command_and_gates():
    args = SimpleNamespace(
        config="configs/benchmark.yaml",
        model="Qwen/Qwen3-4B",
        model_path="",
        served_model_name="",
        context_len=32,
        output_len=1,
        max_model_len=64,
        context_margin=8,
        gpu_memory_utilization=0.8,
        max_num_seqs=8,
        cpu_gb=1.0,
        ssd_gb=1.0,
        capacity_hit_fraction=0.95,
        mlt_mode="off",
        native_cpu_ops="auto",
        mlt_staging_pool_mb=64,
        saver_store_admission_mode="adaptive",
        promotion_queue_hard_timeout_s=1.0,
        promotion_queue_safety_factor=2.0,
        promotion_max_waiters=8,
        saver_persistence_mode="run",
        kv_cache_dtype="",
        seed=42,
        wsl=False,
    )
    formal = competition_metrics._build_capacity_command(
        args, "apc", 2, Path("/tmp/formal"), 8010
    )
    diagnostic = competition_metrics._build_capacity_command(
        args,
        "saver-offload",
        2,
        Path("/tmp/diagnostic"),
        8011,
        capacity_boundary_diagnostic=True,
    )
    assert "--capacity-boundary-diagnostic" not in formal
    assert "--metrics-mode" not in formal
    assert "--saver-backing-mode" not in formal
    assert formal[formal.index("--saver-store-admission-mode") + 1] == "adaptive"
    assert "--capacity-boundary-diagnostic" in diagnostic
    assert diagnostic[diagnostic.index("--metrics-mode") + 1] == "diagnostic"
    assert "--saver-backing-mode" not in diagnostic
    assert diagnostic[
        diagnostic.index("--saver-store-admission-mode") + 1
    ] == "adaptive"
    args.saver_policy_mode = "pace"
    pace_capacity = competition_metrics._build_capacity_command(
        args, "saver-offload", 2, Path("/tmp/pace-capacity"), 8012
    )
    assert pace_capacity[
        pace_capacity.index("--saver-policy-mode") + 1
    ] == "pace"

    diagnostic_args = SimpleNamespace(
        capacity_boundary_diagnostic=True,
        connector_mode="saver-offload",
        workload="working_set_reuse",
        capacity_fillers=2,
        metrics_mode="diagnostic",
        output_dir="/tmp/capacity-diagnostic",
        service_gate_evidence=False,
        trace_pair_diagnostic=False,
        require_mlt_roundtrip=False,
        expansion_sweep=False,
        ablation=None,
        saver_store_admission_mode="adaptive",
    )
    assert saver_bench._validate_capacity_boundary_diagnostic_args(
        diagnostic_args
    ) is True
    assert diagnostic_args.saver_backing_mode == "eager"
    assert diagnostic_args.saver_store_admission_mode == "all"
    assert diagnostic_args._saver_capacity_boundary_server_contract == {
        "connector_mode": "saver-offload",
        "requested_backing_mode": None,
        "requested_store_admission_mode": "adaptive",
        "requested_metrics_mode": "diagnostic",
        "backing_mode": "eager",
        "store_admission_mode": "all",
        "metrics_mode": "diagnostic",
        "diagnostic_connector": {
            "name": "SaverCapacityBoundaryOffloadingConnector",
            "module": "src.integration.vllm.offloading.diagnostic_connector",
            "gate_mode": "capacity-boundary-v1",
        },
        "diagnostic_force_ssd_backing": True,
    }
    requested_gib = 0.25
    geometry_block_tokens = 16
    geometry_bytes_per_token = 16
    materialization_blocks = 1
    pool_blocks = materialization_blocks
    minimum_gib = pool_blocks * geometry_bytes_per_token * geometry_block_tokens / 1024**3
    diagnostic_payload = {
        "config": {
            "capacity_boundary_diagnostic": True,
            "connector_mode": "saver-offload",
            "saver_backing_mode": "eager",
            "saver_store_admission_mode": "all",
            "metrics_mode": "diagnostic",
            "capacity_boundary_cpu_pool_requested_gib": requested_gib,
            "capacity_boundary_cpu_pool_effective_gib": requested_gib,
            "capacity_boundary_cpu_pool_minimum_gib": minimum_gib,
            "capacity_boundary_cpu_pool_materialization_blocks": materialization_blocks,
            "capacity_boundary_cpu_pool_blocks": pool_blocks,
            "capacity_boundary_cpu_pool_drain_strategy": "per-prefix-ssd-store-manifest-v1",
            "capacity_boundary_cpu_pool_geometry_source": "local_huggingface_config",
            "capacity_boundary_cpu_pool_geometry_dtype": "float16",
            "capacity_boundary_cpu_pool_geometry_bytes_per_token": geometry_bytes_per_token,
            "capacity_boundary_cpu_pool_geometry_block_tokens": geometry_block_tokens,
            "saver_capacity_boundary_server_contract": (
                diagnostic_args._saver_capacity_boundary_server_contract
            ),
        },
    }
    diagnostic_payload["config"]["saver_capacity_boundary_server_contract"][
        "cpu_pool"
    ] = {
        "requested_gib": requested_gib,
        "effective_gib": requested_gib,
        "minimum_gib": minimum_gib,
        "materialization_blocks": materialization_blocks,
        "pool_blocks": pool_blocks,
        "drain_strategy": "per-prefix-ssd-store-manifest-v1",
        "geometry_source": "local_huggingface_config",
        "geometry_dtype": "float16",
        "geometry_bytes_per_token": geometry_bytes_per_token,
        "geometry_block_tokens": geometry_block_tokens,
    }
    assert competition_metrics._capacity_boundary_server_contract(
        diagnostic_payload
    )["passed"] is True
    malformed_payload = copy.deepcopy(diagnostic_payload)
    malformed_payload["config"]["saver_backing_mode"] = "deferred"
    assert competition_metrics._capacity_boundary_server_contract(
        malformed_payload
    )["passed"] is False
    malformed_force_payload = copy.deepcopy(diagnostic_payload)
    malformed_force_payload["config"]["saver_capacity_boundary_server_contract"][
        "diagnostic_force_ssd_backing"
    ] = False
    assert competition_metrics._capacity_boundary_server_contract(
        malformed_force_payload
    )["passed"] is False
    malformed_cpu_pool_payload = copy.deepcopy(diagnostic_payload)
    malformed_cpu_pool_payload["config"][
        "capacity_boundary_cpu_pool_blocks"
    ] = pool_blocks + 1
    assert competition_metrics._capacity_boundary_server_contract(
        malformed_cpu_pool_payload
    )["passed"] is False
    formal_args = SimpleNamespace(capacity_boundary_diagnostic=False)
    assert saver_bench._validate_capacity_boundary_diagnostic_args(formal_args) is False
    assert not hasattr(formal_args, "saver_backing_mode")
    assert not hasattr(formal_args, "saver_store_admission_mode")
    assert competition_metrics._capacity_point_contract(
        args, capacity_boundary_diagnostic=False
    ) == ("saver.effective-context.v2", 0.95)
    assert competition_metrics._capacity_point_contract(
        args, capacity_boundary_diagnostic=True
    ) == ("saver.capacity-boundary.v1", 1.0)

    assert competition_metrics._capacity_point_classification(
        process_returncode=0,
        payload={"capacity_boundary_evidence": {"classification": "pass"}},
        client_contract_passed=True,
        physical_coverage_passed=True,
        exact=True,
        errors=0,
        resource_valid=True,
        commit_evidence_passed=True,
        server_contract_passed=True,
    ) == "pass"
    assert competition_metrics._capacity_point_classification(
        process_returncode=0,
        payload={"capacity_boundary_evidence": {"classification": "pass"}},
        client_contract_passed=True,
        physical_coverage_passed=True,
        exact=True,
        errors=0,
        resource_valid=True,
        commit_evidence_passed=True,
        server_contract_passed=False,
    ) == "invalid_measurement"
    assert competition_metrics._capacity_point_classification(
        process_returncode=0,
        payload={
            "capacity_boundary_evidence": {
                "classification": "invalid_measurement"
            }
        },
        client_contract_passed=True,
        physical_coverage_passed=False,
        exact=True,
        errors=0,
        resource_valid=True,
        commit_evidence_passed=True,
    ) == "invalid_measurement"
    assert competition_metrics._capacity_point_classification(
        process_returncode=0,
        payload={
            "capacity_boundary_evidence": {
                "classification": "capacity_exhausted"
            }
        },
        client_contract_passed=True,
        physical_coverage_passed=False,
        exact=True,
        errors=0,
        resource_valid=True,
        commit_evidence_passed=True,
    ) == "invalid_measurement"


def test_capacity_cpu_pool_auto_bump_is_local_to_capacity_diagnostic():
    geometry = {
        "geometry_source": "local_huggingface_config",
        "geometry_dtype": "float16",
        "bytes_per_token": 1024,
    }
    diagnostic = SimpleNamespace(
        capacity_boundary_diagnostic=True,
        context_len=160,
        service_gate_block_tokens=16,
        lmcache_cpu_gb=1e-12,
    )
    budget = saver_bench._configure_capacity_boundary_cpu_pool(
        diagnostic, geometry
    )
    assert budget is not None
    assert budget["requested_gib"] == 1e-12
    assert budget["materialization_blocks"] == 10
    assert budget["pool_blocks"] == 10
    assert budget["drain_strategy"] == "per-prefix-ssd-store-manifest-v1"
    assert budget["effective_gib"] == budget["minimum_gib"]
    assert diagnostic.lmcache_cpu_gb == budget["effective_gib"]
    assert saver_bench._single_result_capacity_boundary_cpu_config(
        diagnostic
    )["capacity_boundary_cpu_pool_materialization_blocks"] == 10

    formal = SimpleNamespace(
        capacity_boundary_diagnostic=False,
        context_len=160,
        service_gate_block_tokens=16,
        lmcache_cpu_gb=0.25,
    )
    assert saver_bench._configure_capacity_boundary_cpu_pool(formal, geometry) is None
    assert formal.lmcache_cpu_gb == 0.25
    assert saver_bench._single_result_capacity_boundary_cpu_config(formal) == {
        "capacity_boundary_cpu_pool_requested_gib": None,
        "capacity_boundary_cpu_pool_effective_gib": None,
        "capacity_boundary_cpu_pool_minimum_gib": None,
        "capacity_boundary_cpu_pool_materialization_blocks": None,
        "capacity_boundary_cpu_pool_blocks": None,
        "capacity_boundary_cpu_pool_drain_strategy": None,
        "capacity_boundary_cpu_pool_geometry_source": None,
        "capacity_boundary_cpu_pool_geometry_dtype": None,
        "capacity_boundary_cpu_pool_geometry_bytes_per_token": None,
        "capacity_boundary_cpu_pool_geometry_block_tokens": None,
    }


def test_capacity_materialization_drains_each_prefix_before_reference(
    monkeypatch,
):
    prompts = [[11] * 32, [12] * 32]
    phases = [
        SimpleNamespace(
            name="capacity_warmup_0",
            prompts=[prompts[0]],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="reference_0",
            prompts=[prompts[0]],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="capacity_warmup_1",
            prompts=[prompts[1]],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="reference_1",
            prompts=[prompts[1]],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="capacity_recovery",
            prompts=prompts,
            validate_output=True,
            min_delay_s=0.0,
            concurrent=False,
        ),
    ]
    timeline: list[tuple[str, str | int]] = []

    async def fake_send_request(*_args, **kwargs):
        request_id = str(kwargs["request_id"])
        timeline.append(("send", request_id.rsplit(":", 1)[-1]))
        role = request_id.rsplit(":", 1)[-1]
        return {
            "success": True,
            "output_text": "same-output",
            "prompt_tokens": 32,
            "output_tokens": 1,
            "cached_tokens": 16 if role == "reference" else 0,
            "ttft_s": 0.1,
            "e2el_s": 0.2,
            "request_id": request_id,
            "response_request_id": request_id,
            "request_id_match": True,
        }

    async def fake_store_barrier(
        _args, *, run_nonce, expected_prefix_count, **_kwargs
    ):
        assert run_nonce == "capacity-nonce"
        timeline.append(("barrier", expected_prefix_count))
        return {
            "ready": True,
            "manifest_prefix_count": expected_prefix_count,
            "completed_requested_key_count": expected_prefix_count,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    monkeypatch.setattr(
        saver_bench, "_wait_for_capacity_store_manifest", fake_store_barrier
    )
    workload = SimpleNamespace(
        name="working-set-reuse",
        phases=phases,
        target_prompt=prompts[0],
    )
    result = asyncio.run(
        saver_bench._run_workload_phases(
            None,
            "http://127.0.0.1:1",
            workload,
            "model",
            1,
            Metrics(),
            service_gate_block_tokens=16,
            capacity_run_nonce="capacity-nonce",
            capacity_metrics_args=SimpleNamespace(),
        )
    )
    assert timeline == [
        ("send", "materialize"),
        ("barrier", 1),
        ("send", "reference"),
        ("send", "materialize"),
        ("barrier", 2),
        ("send", "reference"),
        ("barrier", 2),
        ("send", "recovery"),
        ("send", "recovery"),
    ]
    validation = result["validation"]
    assert validation["materialization_store_barrier"]["ready"] is True
    assert validation["materialization_store_barriers"] == [
        {
            "phase": "capacity_warmup_0",
            "prefix_index": 0,
            "expected_prefix_count": 1,
            "ready": True,
            "manifest_prefix_count": 1,
            "completed_requested_key_count": 1,
        },
        {
            "phase": "capacity_warmup_1",
            "prefix_index": 1,
            "expected_prefix_count": 2,
            "ready": True,
            "manifest_prefix_count": 2,
            "completed_requested_key_count": 2,
        },
    ]


def test_capacity_materialization_barrier_failure_blocks_reference(monkeypatch):
    prompt = [11] * 32
    phases = [
        SimpleNamespace(
            name="capacity_warmup_0",
            prompts=[prompt],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="reference_0",
            prompts=[prompt],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
    ]
    sent_roles: list[str] = []

    async def fake_send_request(*_args, **kwargs):
        request_id = str(kwargs["request_id"])
        sent_roles.append(request_id.rsplit(":", 1)[-1])
        return {
            "success": True,
            "output_text": "same-output",
            "prompt_tokens": 32,
            "output_tokens": 1,
            "cached_tokens": 0,
            "ttft_s": 0.1,
            "e2el_s": 0.2,
            "request_id": request_id,
            "response_request_id": request_id,
            "request_id_match": True,
        }

    async def failing_store_barrier(*_args, **_kwargs):
        raise RuntimeError("capacity materialization store barrier failed: short_write")

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    monkeypatch.setattr(
        saver_bench, "_wait_for_capacity_store_manifest", failing_store_barrier
    )
    workload = SimpleNamespace(
        name="working-set-reuse",
        phases=phases,
        target_prompt=prompt,
    )
    with pytest.raises(RuntimeError, match="short_write"):
        asyncio.run(
            saver_bench._run_workload_phases(
                None,
                "http://127.0.0.1:1",
                workload,
                "model",
                1,
                Metrics(),
                capacity_run_nonce="capacity-nonce",
                capacity_metrics_args=SimpleNamespace(),
            )
        )
    assert sent_roles == ["materialize"]


def test_capacity_store_barrier_progresses_with_bounded_stable_request(monkeypatch):
    run_nonce = "capacity-nonce"
    progress_prompt = [7]
    progress_probe = {
        "schema": saver_bench._SAVER_CAPACITY_BOUNDARY_SCHEMA,
        "run_nonce": run_nonce,
        "prefix_index": 0,
        "role": "progress",
        **saver_bench._capacity_prompt_token_evidence(progress_prompt),
    }
    sent: list[dict] = []

    async def fake_send_request(*args, **kwargs):
        sent.append({"prompt": args[2], **kwargs})
        request_id = kwargs["request_id"]
        return {
            "success": True,
            "http_status": 200,
            "request_id": request_id,
            "response_request_id": request_id,
            "request_id_match": True,
            "prompt_tokens": 1,
            "output_tokens": 14,
            "output_tokens_estimated": False,
            "cached_tokens": 0,
        }

    progress_id = "saver-capacity:capacity-nonce:p000000:progress-a001"
    identity = {
        "success": True,
        "evidence_contract": saver_bench._SAVER_CAPACITY_BOUNDARY_SCHEMA,
        "request_id": progress_id,
        "run_nonce": run_nonce,
        "prefix_index": 0,
        "capacity_role": "progress",
        "prompt_tokens": 1,
        "prompt_token_ids_sha256": progress_probe["prompt_token_ids_sha256"],
    }
    ready_raw = {
        "events": [
            {
                "event": "capacity_store_manifest_published",
                "success": True,
                "failure_code": "",
                "evidence_contract": saver_bench._SAVER_CAPACITY_BOUNDARY_SCHEMA,
                "run_nonce": run_nonce,
                "prefix_index": 0,
                "capacity_role": "materialize",
                "requested_key_ids": ["store-key"],
                "selected_key_ids": ["store-key"],
                "primary_selected_key_ids": ["store-key"],
                "requested_blocks": 1,
                "selected_blocks": 1,
                "primary_selected_blocks": 1,
            },
            {
                "event": "capacity_store_manifest_finalized",
                "success": True,
                "failure_code": "",
                "evidence_contract": saver_bench._SAVER_CAPACITY_BOUNDARY_SCHEMA,
                "run_nonce": run_nonce,
                "prefix_index": 0,
                "capacity_role": "materialize",
                "requested_key_ids": ["store-key"],
                "selected_key_ids": ["store-key"],
                "primary_selected_key_ids": ["store-key"],
                "requested_blocks": 1,
                "selected_blocks": 1,
                "primary_selected_blocks": 1,
            },
            {
                "event": "ssd_store_complete",
                "success": True,
                "failure_code": "",
                "completed_key_ids": ["store-key"],
                "policy_skipped_key_ids": [],
                "resource_skipped_key_ids": [],
                "skipped_existing_key_ids": [],
                "skipped_pending_key_ids": [],
            },
            *[
                {"event": event, **identity}
                for event in (
                    "capacity_scheduler_boundary_observed",
                    "capacity_progress_tick",
                    "capacity_progress_complete",
                )
            ],
        ],
        "parse_errors": [],
        "foreign_events": [],
    }

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    monkeypatch.setattr(
        saver_bench,
        "_read_capacity_store_barrier_raw_metrics",
        lambda _args: ready_raw if sent else {
            "events": [], "parse_errors": [], "foreign_events": []
        },
    )
    status = asyncio.run(
        saver_bench._wait_for_capacity_store_manifest(
            SimpleNamespace(),
            run_nonce=run_nonce,
            expected_prefix_count=1,
            progress={
                "session": object(),
                "base_url": "http://127.0.0.1:1",
                "model": "model",
                "prompt": progress_prompt,
                "max_tokens": 14,
                "capacity_probe": progress_probe,
            },
        )
    )
    assert sent == [
        {
            "prompt": progress_prompt,
            "kv_transfer_params": {"saver_capacity_probe": progress_probe},
            "request_id": progress_id,
            "ignore_eos": True,
        }
    ]
    assert status["ready"] is True
    assert status["progress_required"] is True
    assert status["progress_attempt_count"] == 1
    assert status["progress_records"][0]["passed"] is True


@pytest.mark.parametrize(
    ("recovery_kind", "expected_exact"),
    [("same", True), ("different", False), ("missing", False)],
)
def test_formal_working_set_without_nonce_keeps_output_validation(
    monkeypatch,
    recovery_kind,
    expected_exact,
):
    prompt = [11] * 32
    phases = [
        SimpleNamespace(
            name="capacity_warmup_0",
            prompts=[prompt],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="reference_0",
            prompts=[prompt],
            validate_output=False,
            min_delay_s=0.0,
            concurrent=False,
        ),
        SimpleNamespace(
            name="capacity_recovery",
            prompts=[prompt],
            validate_output=True,
            min_delay_s=0.0,
            concurrent=False,
        ),
    ]
    recovery_response = (
        {
            "success": False,
            "error": "missing recovery response",
        }
        if recovery_kind == "missing"
        else {
            "success": True,
            "output_text": "same" if recovery_kind == "same" else "different",
            "prompt_tokens": 32,
            "output_tokens": 1,
            "cached_tokens": 0,
            "ttft_s": 0.1,
            "e2el_s": 0.2,
        }
    )
    responses = iter(
        [
            {
                "success": True,
                "output_text": "same",
                "prompt_tokens": 32,
                "output_tokens": 1,
                "cached_tokens": 0,
                "ttft_s": 0.1,
                "e2el_s": 0.2,
            },
            {
                "success": True,
                "output_text": "same",
                "prompt_tokens": 32,
                "output_tokens": 1,
                "cached_tokens": 32,
                "ttft_s": 0.1,
                "e2el_s": 0.2,
            },
            recovery_response,
        ]
    )

    async def fake_send_request(*_args, **_kwargs):
        return next(responses)

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    workload = SimpleNamespace(
        name="working-set-reuse",
        phases=phases,
        target_prompt=prompt,
    )
    result = asyncio.run(
        saver_bench._run_workload_phases(
            None,
            "http://127.0.0.1:1",
            workload,
            "model",
            1,
            Metrics(),
            capacity_run_nonce=None,
        )
    )
    assert result["validation"]["exact_match"] is expected_exact
    assert result["validation"]["schema"] == "saver.effective-context.v2"
    assert result["validation"]["reference_cached_tokens_by_request"] == [32]
    assert result["validation"]["recovery_cached_tokens_by_request_diagnostic"] == (
        [] if recovery_kind == "missing" else [0]
    )
