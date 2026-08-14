"""Focused persistence tests for offload telemetry."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from src.integration.vllm.offloading.metrics import (
    OffloadMetrics,
    _MetricsSink,
    aggregate_metrics,
)


def test_sink_retries_short_writes(tmp_path, monkeypatch):
    path = tmp_path / "short-write.jsonl"
    sink = _MetricsSink(path)
    original_write = os.write
    writes = []

    def short_write(fd, payload):
        count = min(3, len(payload))
        writes.append(count)
        return original_write(fd, payload[:count])

    monkeypatch.setattr(os, "write", short_write)
    sink.append(b'{"event":"complete"}\n', immediate=True)

    assert len(writes) > 1
    assert path.read_bytes() == b'{"event":"complete"}\n'


def test_nonterminal_event_flushes_on_periodic_cycle(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "periodic", "scheduler")
    metrics.record("external_lookup", request_id="request-1")

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if "external_lookup" in metrics.path.read_text():
            break
        time.sleep(0.02)

    assert "external_lookup" in metrics.path.read_text()


def test_gpu_apc_funnel_is_reduced_into_native_summary(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "gpu-hook", "scheduler")
    metrics.record(
        "gpu_apc_admission_decision",
        success=True,
        blocks=10,
        admitted_blocks=7,
        bypassed_blocks=3,
    )
    metrics.record(
        "gpu_apc_victim_decision",
        success=True,
        blocks=8,
        candidate_blocks=8,
        selected_blocks=0,
        required_blocks=2,
        lru_fallback=True,
        mixed_ready_candidate_blocks=3,
        native_union_loss_blocks=1,
        union_gain_blocks=0,
        reason="insufficient_evidence",
    )
    metrics.record(
        "gpu_apc_victim_applied",
        success=True,
        blocks=2,
        selected_blocks=2,
        applied_blocks=2,
        backed_evicted_blocks=2,
        backing_requested_blocks=1,
        union_loss_blocks=0,
        union_gain_blocks=1,
    )

    funnel = aggregate_metrics(tmp_path, "gpu-hook")["gpu_apc_funnel"]

    assert funnel["gpu_apc_admission_decision"]["totals"] == {
        "admitted_blocks": 7,
        "bypassed_blocks": 3,
    }
    assert funnel["gpu_apc_victim_decision"]["totals"]["lru_fallback"] == 1
    assert funnel["gpu_apc_victim_decision"]["totals"]["native_union_loss_blocks"] == 1
    assert funnel["gpu_apc_victim_applied"]["totals"]["union_gain_blocks"] == 1
    assert funnel["gpu_apc_victim_applied"]["totals"]["backing_requested_blocks"] == 1
    assert funnel["gpu_apc_victim_decision"]["reasons"] == {
        "insufficient_evidence": 1
    }


def test_geometry_and_cpu_to_ssd_store_path_are_reduced(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "tier-path", "scheduler")
    metrics.record(
        "cache_geometry",
        success=True,
        block_tokens=16,
        expected_kv_groups=1,
        gpu_logical_blocks=160,
        cpu_logical_blocks=192,
        ssd_logical_blocks=224,
        cpu_physical_key_blocks=192,
        ssd_physical_key_blocks=224,
        physical_key_block_bytes=10,
        logical_block_bytes=10,
        cpu_bytes=1920,
        ssd_bytes=2240,
    )
    metrics.record(
        "cpu_store_complete",
        success=True,
        completed_blocks=2,
        completed_key_ids=["one", "two"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=2,
        completed_key_ids=["two", "three"],
    )

    summary = aggregate_metrics(tmp_path, "tier-path")

    assert summary["cache_geometry"]["gpu_logical_blocks"] == 160
    assert summary["cache_geometry"]["physical_key_block_bytes"] == 10
    assert summary["cache_geometry"]["logical_block_bytes"] == 10
    assert summary["tier_store_path"] == {
        "cpu_completed_key_blocks": 2,
        "ssd_completed_key_blocks": 2,
        "cpu_ssd_overlap_key_blocks": 1,
    }


def test_expected_recovery_sidecar_is_reduced_into_native_summary(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "erc-shadow", "scheduler")
    metrics.record(
        "expected_recovery_request_terminal",
        segment_id="segment-a",
        request_id="request-1",
        clean_serial=1,
        commit_allowed=True,
    )

    summary = aggregate_metrics(tmp_path, "erc-shadow")

    shadow = summary["expected_recovery_shadow"]
    assert shadow["schema_version"] == "saver.expected-recovery-shadow.v1"
    assert shadow["event_stream"]["event_count"] == 1
    assert shadow["event_stream"]["max_timestamp_ns"] > 0
    assert shadow["event_stream"]["parse_errors"] == ()
    assert shadow["gate"]["passes"] is False


def test_expected_recovery_aggregation_keeps_producer_namespaces_separate(
    tmp_path,
):
    scheduler = OffloadMetrics(str(tmp_path), "erc-streams", "scheduler")
    worker = OffloadMetrics(str(tmp_path), "erc-streams", "worker")
    for metrics in (scheduler, worker):
        metrics.record(
            "expected_recovery_request_terminal",
            segment_id="segment-a",
            observation_sequence=1,
            request_id="same-local-id",
            clean_serial=1,
            commit_allowed=True,
        )

    shadow = aggregate_metrics(tmp_path, "erc-streams")["expected_recovery_shadow"]

    assert shadow["sidecar"]["stream_count"] == 2
    assert {(stream["role"], stream["pid"]) for stream in shadow["streams"]} == {
        ("scheduler", os.getpid()),
        ("worker", os.getpid()),
    }
    assert shadow["gate"]["passes"] is False


def test_expected_recovery_aggregation_fails_closed_on_malformed_action(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "erc-malformed", "scheduler")
    metrics.record(
        "expected_recovery_action",
        segment_id="segment-a",
        action_sequence=1,
        mutation_sequence=1,
    )

    shadow = aggregate_metrics(tmp_path, "erc-malformed")["expected_recovery_shadow"]

    assert shadow["sidecar"]["action_event_count"] == 1
    assert shadow["sidecar"]["extraction_errors"]["invalid_mutation"] == 1
    assert shadow["gate"]["passes"] is False


def test_erc_decision_funnel_joins_direct_and_online_selected_actions_once(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "erc-funnel", "scheduler")
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=1,
        eligibility_reason="eligible",
        source_safe=True,
        backing_safe=True,
        strict_new=True,
        selected_direct=True,
        selected_recovery=False,
        application_join_required=True,
    )
    metrics.record(
        "erc_decision_applied",
        segment_id=0,
        success=True,
        decision_id=1,
    )
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=2,
        eligibility_reason="eligible",
        source_safe=True,
        backing_safe=True,
        strict_new=True,
        selected_direct=False,
        selected_recovery=True,
        application_join_required=True,
    )
    metrics.record(
        "erc_decision_applied",
        segment_id=0,
        success=True,
        decision_id=2,
    )
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=3,
        eligibility_reason="eligible",
        source_safe=True,
        backing_safe=True,
        strict_new=True,
        selected_direct=True,
        selected_recovery=True,
        application_join_required=True,
    )
    metrics.record(
        "erc_decision_applied",
        segment_id=0,
        success=True,
        decision_id=3,
    )

    funnel = aggregate_metrics(tmp_path, "erc-funnel")["erc_decision_funnel"]

    assert funnel == {
        "available": True,
        "valid": True,
        "opportunities": 3,
        "eligible": 3,
        "source_safe": 3,
        "backing_safe": 3,
        "strict_new": 3,
        "selected": 3,
        "joined_applications": 3,
        "exact_applied": 3,
        "eligibility_reasons": {"eligible": 3},
        "duplicate_opportunities": 0,
        "duplicate_applications": 0,
        "orphan_applications": 0,
        "missing_applications": 0,
    }


def test_erc_decision_funnel_does_not_require_direct_cpu_join(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "erc-direct", "scheduler")
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=1,
        eligibility_reason="mode_not_online",
        source_safe=True,
        strict_new=True,
        selected_direct=True,
        application_join_required=False,
    )

    funnel = aggregate_metrics(tmp_path, "erc-direct")["erc_decision_funnel"]

    assert funnel["selected"] == 1
    assert funnel["joined_applications"] == 0
    assert funnel["missing_applications"] == 0
    assert funnel["valid"] is True


def test_erc_decision_funnel_excludes_non_strict_selected_and_applied(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "erc-equivalent", "scheduler")
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=1,
        eligibility_reason="not_strict_new",
        source_safe=True,
        strict_new=False,
        selected_direct=True,
        application_join_required=True,
    )
    metrics.record(
        "erc_decision_applied",
        segment_id=0,
        success=True,
        decision_id=1,
    )

    funnel = aggregate_metrics(tmp_path, "erc-equivalent")[
        "erc_decision_funnel"
    ]

    assert funnel["selected"] == 0
    assert funnel["joined_applications"] == 0
    assert funnel["exact_applied"] == 0
    assert funnel["missing_applications"] == 0
    assert funnel["orphan_applications"] == 0
    assert funnel["valid"] is True


def test_erc_decision_funnel_reduces_online_risk_budget_fields(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "erc-risk-budget", "scheduler")
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=1,
        request_id="request-1",
        tier="cpu",
        eligibility_reason="eligible",
        strict_new=True,
        selected_direct=False,
        application_join_required=False,
        risk_budget_epsilon=0.05,
        planner="greedy_swap",
        swaps=2,
        evaluated_pairs=11,
        risk_budget=0.3,
        risk=0.25,
        loss=0.025,
        frontier_nodes=7,
        online_frontier_nodes=3,
        cache_hit=True,
        fail_reason=None,
    )
    metrics.record(
        "erc_decision_opportunity",
        segment_id=0,
        success=True,
        decision_id=2,
        request_id="request-2",
        tier="gpu",
        eligibility_reason="not_strict_new",
        strict_new=False,
        selected_direct=False,
        application_join_required=False,
        risk_budget_epsilon=0.05,
        risk_budget=None,
        risk=None,
        loss=None,
        frontier_nodes=0,
        online_frontier_nodes=0,
        cache_hit=False,
        fail_reason="gpu_p_only_last_copy_partition",
    )

    funnel = aggregate_metrics(tmp_path, "erc-risk-budget")[
        "erc_decision_funnel"
    ]

    assert funnel["risk_budget"] == {
        "opportunities": 2,
        "cache_hits": 1,
        "frontier_nodes_total": 7,
        "frontier_nodes_max": 7,
        "risk_violations": 0,
        "fail_reasons": {"gpu_p_only_last_copy_partition": 1},
        "records": [
            {
                "decision_id": 1,
                "request_id": "request-1",
                "tier": "cpu",
                "epsilon": 0.05,
                "planner": "greedy_swap",
                "swaps": 2,
                "evaluated_pairs": 11,
                "budget": 0.3,
                "risk": 0.25,
                "loss": 0.025,
                "frontier_nodes": 7,
                "online_frontier_nodes": 3,
                "cache_hit": True,
                "fail_reason": None,
            },
            {
                "decision_id": 2,
                "request_id": "request-2",
                "tier": "gpu",
                "epsilon": 0.05,
                "planner": "exact",
                "swaps": 0,
                "evaluated_pairs": 0,
                "budget": None,
                "risk": None,
                "loss": None,
                "frontier_nodes": 0,
                "online_frontier_nodes": 0,
                "cache_hit": False,
                "fail_reason": "gpu_p_only_last_copy_partition",
            },
        ],
    }


def test_completed_external_load_survives_immediate_sigterm(tmp_path):
    script = """
import os
import signal
import sys
from src.integration.vllm.offloading.metrics import OffloadMetrics

metrics = OffloadMetrics(sys.argv[1], "terminated", "scheduler")
metrics.record(
    "external_gpu_load_completed",
    success=True,
    request_id="request-1",
    block_tokens=16,
    expected_kv_groups=1,
    key_source_classes=[{
        "key_id": "key-1",
        "logical_position": 0,
        "group_index": 0,
        "source": "cpu_primary",
    }],
)
os.kill(os.getpid(), signal.SIGTERM)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=os.getcwd(),
        check=False,
    )

    assert completed.returncode == -signal.SIGTERM
    paths = list(tmp_path.glob("terminated.scheduler.p*.jsonl"))
    assert len(paths) == 1
    events = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert events[-1]["event"] == "external_gpu_load_completed"
    assert events[-1]["request_id"] == "request-1"


def test_external_kv_access_latency_is_preserved_and_physically_weighted(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "external-latency", "scheduler")

    def record_load(
        request_id, source, block_tokens, physical_blocks, batch_latency_us
    ):
        per_block_latency_us = batch_latency_us / physical_blocks
        sources = [
            {
                "key_id": f"{request_id}:{position}",
                "logical_position": position,
                "group_index": 0,
                "source": source,
                "external_kv_access_latency_us": per_block_latency_us,
            }
            for position in range(physical_blocks)
        ]
        metrics.record(
            "external_gpu_load_completed",
            success=True,
            request_id=request_id,
            block_tokens=block_tokens,
            expected_kv_groups=1,
            physical_key_blocks=physical_blocks,
            physical_key_tokens=physical_blocks * block_tokens,
            cpu_primary_physical_key_blocks=(
                physical_blocks if source == "cpu_primary" else 0
            ),
            cpu_primary_physical_key_tokens=(
                physical_blocks * block_tokens if source == "cpu_primary" else 0
            ),
            ssd_promotion_physical_key_blocks=(
                physical_blocks if source == "ssd_promotion" else 0
            ),
            ssd_promotion_physical_key_tokens=(
                physical_blocks * block_tokens
                if source == "ssd_promotion"
                else 0
            ),
            external_kv_access_batch_latency_us=batch_latency_us,
            external_kv_access_latency_us=per_block_latency_us,
            key_source_classes=sources,
        )

    record_load("cpu", "cpu_primary", 16, 2, 40.0)
    record_load("ssd", "ssd_promotion", 32, 1, 90.0)

    summary = aggregate_metrics(tmp_path, "external-latency")
    latency = summary["external_kv_access_latency_us"]
    signatures = summary["external_gpu_loads"][
        "completed_request_signatures"
    ]

    assert signatures[0]["external_kv_access_latency_us"]["batch_latency_us"] == 40.0
    assert latency["valid"] is True
    assert latency["physical_key_blocks"] == 3
    assert latency["physical_key_tokens"] == 64
    assert latency["physical_key_block_weighted_mean"] == pytest.approx(130.0 / 3)
    assert latency["physical_key_token_weighted_mean"] == pytest.approx(55.0)
    assert latency["by_source"]["cpu_primary"]["mean"] == 20.0
    assert latency["by_source"]["ssd_promotion"]["mean"] == 90.0


def test_invalid_external_latency_does_not_invalidate_physical_attribution(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "bad-external-latency", "scheduler")
    metrics.record(
        "external_gpu_load_completed",
        success=True,
        request_id="request-1",
        block_tokens=16,
        expected_kv_groups=1,
        physical_key_blocks=1,
        physical_key_tokens=16,
        cpu_primary_physical_key_blocks=1,
        cpu_primary_physical_key_tokens=16,
        ssd_promotion_physical_key_blocks=0,
        ssd_promotion_physical_key_tokens=0,
        external_kv_access_batch_latency_us=25.0,
        external_kv_access_latency_us=10.0,
        key_source_classes=[
            {
                "key_id": "key-1",
                "logical_position": 0,
                "group_index": 0,
                "source": "cpu_primary",
                "external_kv_access_latency_us": 10.0,
            }
        ],
    )

    summary = aggregate_metrics(tmp_path, "bad-external-latency")

    assert summary["external_gpu_loads"]["valid"] is True
    assert summary["external_kv_access_latency_us"]["available"] is False
    assert "batch_per_physical_key_block_latency_mismatch" in summary[
        "external_kv_access_latency_us"
    ]["invalid_reasons"][0]
