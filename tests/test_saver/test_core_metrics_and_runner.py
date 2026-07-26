"""Run-scoped telemetry and benchmark identity contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import src.runtime.saver_bench as saver_bench
from src.integration.vllm.offloading.metrics import OffloadMetrics, aggregate_metrics
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.runtime.adaptive_metrics import _policy_events_by_phase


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
    metrics.flush()
    result = aggregate_metrics(tmp_path, "run")
    assert result["policy_decisions"]["load"]["accepted"] == 4
    assert result["policy_feedback"]["reuse"] == 3


def test_summary_policy_events_keep_request_identity_for_phase_attribution(tmp_path):
    metrics = OffloadMetrics(
        str(tmp_path),
        "run",
        "scheduler",
        mode="summary",
    )
    coordinator = SAVERPolicyCoordinator(block_tokens=16, metrics=metrics)
    for _ in range(2):
        coordinator._record(
            "policy_decision",
            request_id="request-a",
            action="load",
            accepted=True,
            target_tier="GPU",
            backing_tier="none",
            reason="accepted",
            unavailable_fields=[],
        )
    for _ in range(3):
        coordinator._record(
            "policy_feedback",
            request_id="request-a",
            feedback="reuse",
            success=True,
        )
    coordinator.flush_metric_summary()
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
    assert result["assigned_event_count"] == 2
    assert result["unassigned_event_count"] == 0
    assert result["by_phase"]["reuse"]["event_counts"] == {
        "policy_decision": 2,
        "policy_feedback": 3,
    }


def test_metrics_ignore_other_run_and_require_current_run_identity(tmp_path):
    OffloadMetrics(str(tmp_path), "stale", "worker").record("cpu_to_gpu_complete", success=True, blocks=3, tokens=48)
    current = OffloadMetrics(str(tmp_path), "current", "worker")
    current.record("cpu_to_gpu_complete", success=True, blocks=1, tokens=16); current.flush()
    assert aggregate_metrics(tmp_path, "current")["external_hit_tokens"] == 16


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


def test_saver_performance_default_uses_native_transfer_and_summary_metrics():
    command = saver_bench._build_server_cmd(**_server_kwargs("saver-offload"))
    config = json.loads(command[command.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert extra["mlt_mode"] == "off"
    assert extra["metrics_mode"] == "summary"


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
