"""Focused persistence tests for offload telemetry."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

import src.integration.vllm.offloading.metrics as metrics_module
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


def test_native_request_terminals_are_immediate_and_duplicate_safe(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "terminal", "scheduler")
    metrics.record("native_request_terminal", success=True, request_id="one")

    assert "native_request_terminal" in metrics.path.read_text()
    terminal = aggregate_metrics(tmp_path, "terminal")[
        "native_request_terminals"
    ]
    assert terminal["available"] is True
    assert terminal["valid"] is True
    assert terminal["request_ids"] == ["one"]
    assert terminal["duplicate_request_ids"] == []
    assert isinstance(terminal["last_timestamp_ns"], int)

    metrics.record("native_request_terminal", success=True, request_id="one")
    duplicated = aggregate_metrics(tmp_path, "terminal")[
        "native_request_terminals"
    ]
    assert duplicated["valid"] is False
    assert duplicated["duplicate_request_ids"] == ["one"]


def test_native_run_quiescence_is_immediate_and_reduced(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "quiescent", "scheduler")
    metrics.record(
        "native_run_quiescent",
        success=True,
        active_requests=0,
        transfer_jobs=0,
        tier_pending_jobs=0,
        primary_inflight_blocks=0,
        promotion_work=0,
    )

    assert "native_run_quiescent" in metrics.path.read_text()
    quiescence = aggregate_metrics(tmp_path, "quiescent")[
        "native_run_quiescence"
    ]
    assert quiescence["available"] is True
    assert quiescence["valid"] is True
    assert quiescence["event_count"] == 1
    assert isinstance(quiescence["last_timestamp_ns"], int)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("active_requests", False),
        ("transfer_jobs", False),
        ("tier_pending_jobs", False),
        ("primary_inflight_blocks", False),
        ("promotion_work", False),
        ("promotion_work", "0"),
        ("promotion_work", 0.5),
        ("promotion_work", -0.5),
        ("promotion_work", -1),
        ("promotion_work", 1),
        ("promotion_work", None),
    ),
)
def test_native_run_quiescence_reducer_fails_closed(
    field, value, tmp_path
):
    metrics = OffloadMetrics(str(tmp_path), "quiescence-invalid", "scheduler")
    fields = {
        "active_requests": 0,
        "transfer_jobs": 0,
        "tier_pending_jobs": 0,
        "primary_inflight_blocks": 0,
        "promotion_work": 0,
    }
    if value is None:
        fields.pop(field)
    else:
        fields[field] = value
    metrics.record("native_run_quiescent", success=True, **fields)

    quiescence = aggregate_metrics(tmp_path, "quiescence-invalid")[
        "native_run_quiescence"
    ]
    assert quiescence["available"] is True
    assert quiescence["event_count"] == 1
    assert quiescence["valid"] is False


def test_process_attestation_requires_every_worker_rank(
    tmp_path, monkeypatch
) -> None:
    pid = {"value": 100}
    monkeypatch.setattr(metrics_module.os, "getpid", lambda: pid["value"])
    OffloadMetrics(str(tmp_path), "missing-rank", "scheduler")
    pid["value"] = 101
    OffloadMetrics(
        str(tmp_path),
        "missing-rank",
        "worker-r0",
        process_role="worker",
        process_rank=0,
        process_world_size=2,
    )

    identity = aggregate_metrics(
        tmp_path, "missing-rank", expected_worker_world_size=2
    )["identity"]
    assert identity["valid"] is False
    assert identity["process_coverage"]["valid"] is False
    assert identity["process_coverage"]["worker_pids_by_rank"] == {
        "0": [101]
    }


def test_process_attestation_accepts_complete_worker_rank_set(
    tmp_path, monkeypatch
) -> None:
    pid = {"value": 150}
    monkeypatch.setattr(metrics_module.os, "getpid", lambda: pid["value"])
    OffloadMetrics(str(tmp_path), "complete-ranks", "scheduler")
    for rank in range(2):
        pid["value"] = 151 + rank
        OffloadMetrics(
            str(tmp_path),
            "complete-ranks",
            f"worker-r{rank}",
            process_role="worker",
            process_rank=rank,
            process_world_size=2,
        )

    identity = aggregate_metrics(
        tmp_path, "complete-ranks", expected_worker_world_size=2
    )["identity"]
    assert identity["process_coverage"]["valid"] is True
    monkeypatch.setenv("SAVER_EXPECTED_WORKER_WORLD_SIZE", "999")
    repeated = aggregate_metrics(
        tmp_path, "complete-ranks", expected_worker_world_size=2
    )["identity"]
    assert repeated == identity


def test_process_attestation_rejects_worker_module_path_mismatch(
    tmp_path, monkeypatch
) -> None:
    pid = {"value": 200}
    monkeypatch.setattr(metrics_module.os, "getpid", lambda: pid["value"])
    OffloadMetrics(str(tmp_path), "path-mismatch", "scheduler")
    pid["value"] = 201
    OffloadMetrics(
        str(tmp_path),
        "path-mismatch",
        "worker-r0",
        process_role="worker",
        process_rank=0,
        process_world_size=2,
    )
    monkeypatch.setattr(
        metrics_module, "_SAVER_POLICY_MODULE_PATH", "/different/policy.py"
    )
    pid["value"] = 202
    OffloadMetrics(
        str(tmp_path),
        "path-mismatch",
        "worker-r1",
        process_role="worker",
        process_rank=1,
        process_world_size=2,
    )

    identity = aggregate_metrics(
        tmp_path, "path-mismatch", expected_worker_world_size=2
    )["identity"]
    assert identity["valid"] is False
    assert identity["variant_count"] == 2
    assert identity["process_coverage"]["valid"] is True


def test_process_attestation_uses_real_worker_process(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SAVER_GIT_COMMIT", "abc")
    monkeypatch.setenv("SAVER_GIT_DIRTY", "0")
    monkeypatch.setenv("SAVER_MODEL_ID", "/model")
    monkeypatch.setenv("SAVER_SERVER_PORT", "8000")
    run_id = "real-worker"
    OffloadMetrics(str(tmp_path), run_id, "scheduler")
    code = """
import sys
from src.integration.vllm.offloading.metrics import OffloadMetrics
OffloadMetrics(
    sys.argv[1], sys.argv[2], "worker-r0",
    process_role="worker", process_rank=0, process_world_size=1,
).flush()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), run_id],
        cwd=os.getcwd(),
        env={**os.environ, "PYTHONPATH": os.getcwd()},
        check=True,
    )

    identity = aggregate_metrics(
        tmp_path, run_id, expected_worker_world_size=1
    )["identity"]
    assert identity["valid"] is True
    coverage = identity["process_coverage"]
    assert coverage["valid"] is True
    assert coverage["scheduler_pids"] != coverage["worker_pids_by_rank"]["0"]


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


def test_prefix_closure_shadow_does_not_score_censored_candidates_as_zero(
    tmp_path,
):
    metrics = OffloadMetrics(str(tmp_path), "closure-shadow", "scheduler")
    metrics.record(
        "prefix_closure_gpu_candidate",
        success=True,
        available=True,
        successor_groups=3,
        successor_tokens=48,
        successor_bytes=1200,
        censor_reason=None,
    )
    metrics.record(
        "prefix_closure_gpu_candidate",
        success=True,
        available=False,
        successor_groups=None,
        successor_tokens=None,
        successor_bytes=None,
        censor_reason="no_membership",
    )
    metrics.record(
        "prefix_closure_gpu_candidate_batch",
        success=True,
        available=False,
        candidate_count=65,
        successor_groups=None,
        successor_tokens=None,
        successor_bytes=None,
        censor_reason="candidate_window_exceeded",
    )
    metrics.record(
        "prefix_closure_gpu_action",
        success=False,
        reason="selected_applied_mismatch",
    )
    metrics.record(
        "prefix_closure_position_censored",
        success=False,
        reason="invalid_position",
    )
    metrics.record(
        "prefix_closure_censored",
        success=False,
        reason="residency_metadata_capacity",
    )
    metrics.flush()

    shadow = aggregate_metrics(tmp_path, "closure-shadow")[
        "prefix_closure_shadow"
    ]

    assert shadow["available_candidate_records"] == 1
    assert shadow["censored_candidate_records"] == 1
    assert shadow["censored_batch_blocks"] == 65
    assert shadow["position_censored_records"] == 1
    assert shadow["generic_censored_records"] == 1
    assert shadow["censor_reasons"] == {
        "no_membership": 1,
        "candidate_window_exceeded": 1,
        "invalid_position": 1,
        "residency_metadata_capacity": 1,
    }
    assert shadow["successor_distributions"]["successor_groups"] == {
        "count": 1,
        "mean": 3.0,
        "p50": 3.0,
        "p95": 3.0,
        "p99": 3.0,
        "max": 3.0,
    }
    assert shadow["selected_applied_mismatches"] == 1


def test_prefix_closure_position_censor_alone_is_present(tmp_path) -> None:
    metrics = OffloadMetrics(str(tmp_path), "position-only", "scheduler")
    metrics.record(
        "prefix_closure_position_censored",
        success=False,
        reason="position_conflict",
    )
    metrics.flush()

    shadow = aggregate_metrics(tmp_path, "position-only")[
        "prefix_closure_shadow"
    ]

    assert shadow["position_censored_records"] == 1
    assert shadow["generic_censored_records"] == 0
    assert shadow["censor_reasons"] == {"position_conflict": 1}
    assert shadow["successor_distributions"]["successor_groups"][
        "count"
    ] == 0


def test_prefix_closure_generic_capacity_censor_alone_is_present(
    tmp_path,
) -> None:
    metrics = OffloadMetrics(str(tmp_path), "capacity-only", "scheduler")
    metrics.record(
        "prefix_closure_censored",
        success=False,
        reason="residency_metadata_capacity",
    )
    metrics.flush()

    shadow = aggregate_metrics(tmp_path, "capacity-only")[
        "prefix_closure_shadow"
    ]

    assert shadow["position_censored_records"] == 0
    assert shadow["generic_censored_records"] == 1
    assert shadow["censor_reasons"] == {
        "residency_metadata_capacity": 1
    }


def test_prefix_closure_commit_failures_and_malformed_records_fail_closed(
    tmp_path,
) -> None:
    metrics = OffloadMetrics(str(tmp_path), "closure-malformed", "scheduler")
    metrics.record(
        "prefix_closure_commit",
        success=False,
        reason="position_gap",
    )
    metrics.record(
        "prefix_closure_commit",
        success="invalid",
        reason="malformed_success",
    )
    metrics.record(
        "prefix_closure_gpu_candidate",
        success=True,
        available="invalid",
        successor_groups=999,
        successor_tokens=999,
        successor_bytes=999,
    )
    metrics.record(
        "prefix_closure_gpu_candidate_batch",
        success=True,
        available=False,
        candidate_count="invalid",
        censor_reason="malformed_count",
    )
    metrics.flush()

    shadow = aggregate_metrics(tmp_path, "closure-malformed")[
        "prefix_closure_shadow"
    ]

    assert shadow["commits"] == 0
    assert shadow["commit_failures"] == 1
    assert shadow["malformed_commit_records"] == 1
    assert shadow["commit_failure_reasons"] == {
        "position_gap": 1,
        "malformed_success": 1,
    }
    assert shadow["malformed_candidate_records"] == 1
    assert shadow["malformed_batch_records"] == 1
    assert shadow["censored_batch_blocks"] == 0
    assert shadow["successor_distributions"]["successor_groups"][
        "count"
    ] == 0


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
    prefill_scope="initial",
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
            prefill_scope="initial",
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
        prefill_scope="initial",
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
