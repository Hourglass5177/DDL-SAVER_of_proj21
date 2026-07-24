import json
import os

from src.integration.vllm.offloading.metrics import OffloadMetrics, aggregate_metrics


def test_aggregate_metrics_is_run_scoped_and_counts_success_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SAVER_GIT_COMMIT", "abc123")
    monkeypatch.setenv("SAVER_GIT_DIRTY", "0")
    monkeypatch.setenv("SAVER_MODEL_ID", "model/unit")
    monkeypatch.setenv("SAVER_SERVER_PORT", "18910")
    current = OffloadMetrics(str(tmp_path), "run-current", "worker-r0")
    current.record(
        "cpu_to_gpu_complete", success=True, blocks=2, tokens=32, bytes=4096,
        engine="mlt", latency_s=0.002, staging_acquire_us=25.0,
        host_pack_us=70.0, mapping_prepare_us=15.0, kernel_submit_us=20.0,
        host_unpack_us=0.0,
    )
    current.record(
        "cpu_to_gpu_complete", success=False, blocks=3, tokens=48, bytes=6144
    )
    current.record(
        "mlt_qualification",
        requested="auto",
        effective="native",
        reason="performance gate",
        performance_benchmark_blocks=4,
        performance_benchmark_repeats=3,
        mlt_roundtrip_us=1565.0,
        native_roundtrip_us=1000.0,
        mlt_native_ratio=1.565,
        performance_gate_max_slowdown=1.25,
        performance_gate_passed=False,
    )
    current.record("admission", accepted=True)
    current.record(
        "policy_decision",
        action="store",
        accepted=True,
        reason="cpu_hot_admit",
        backing_tier="SSD",
        unavailable_fields=["apc_tokens", "recompute_cost_us"],
    )
    current.record("policy_feedback", feedback="reuse", success=True)
    current.record("policy_weight_update", old_weights={}, new_weights={})
    current.record(
        "backing_admission", accepted=False, reason="backing_not_cheaper"
    )
    current.record(
        "sticky_store_upgrade", reason="repeat_request_cpu_admission"
    )
    current.record(
        "ssd_backing_deferred", reason="foreground_request_budget"
    )
    current.record(
        "policy_feature_summary",
        features={"complete": {"available": 2, "nonzero": 1}},
    )
    current.record("external_lookup", ready=True, blocks=1, tokens=16)
    stale = OffloadMetrics(str(tmp_path), "run-stale", "worker-r0")
    stale.record(
        "cpu_to_gpu_complete", success=True, blocks=9, tokens=144, bytes=9999
    )

    result = aggregate_metrics(tmp_path, "run-current")

    assert result["load_count"] == 2
    assert result["external_hit_tokens"] == 32
    assert result["load_errors"] == 1
    assert result["external_ready_count"] == 1
    assert result["external_ready_tokens"] == 16
    assert result["external_lookup_count"] == 1
    assert result["external_lookup_positive_count"] == 1
    assert result["admission_accepts"] == 1
    assert result["policy_decisions"]["store"]["accepted"] == 1
    assert result["policy_reasons"] == {"cpu_hot_admit": 1}
    assert result["policy_backing_tiers"] == {"SSD": 1}
    assert result["policy_unavailable_fields"] == {
        "apc_tokens": 1,
        "recompute_cost_us": 1,
    }
    assert result["policy_feedback"] == {"reuse": 1}
    assert result["policy_weight_updates"] == 1
    assert result["backing_admissions"] == {"accepted": 0, "rejected": 1}
    assert result["backing_admission_reasons"] == {"backing_not_cheaper": 1}
    assert result["sticky_store_upgrades"] == {
        "repeat_request_cpu_admission": 1
    }
    assert result["backing_deferred_reasons"] == {
        "foreground_request_budget": 1
    }
    assert result["policy_feature_summary"]["complete"]["nonzero"] == 1
    assert result["metrics_git_commit"] == "abc123"
    assert result["metrics_git_dirty"] is False
    assert result["metrics_model_id"] == "model/unit"
    assert result["metrics_server_port"] == 18910
    assert result["mlt_requested"] == "auto"
    assert result["mlt_effective"] == "native"
    assert result["mlt_qualification"] == {
        "requested": "auto",
        "effective": "native",
        "reason": "performance gate",
        "performance_benchmark_blocks": 4,
        "performance_benchmark_repeats": 3,
        "mlt_roundtrip_us": 1565.0,
        "native_roundtrip_us": 1000.0,
        "mlt_native_ratio": 1.565,
        "performance_gate_max_slowdown": 1.25,
        "performance_gate_passed": False,
    }
    assert result["mlt_fallback_reasons"] == {"performance gate": 1}
    assert result["transfer_engine_blocks"]["cpu_to_gpu"] == {"mlt": 2}
    assert result["transfer_engine_batches"]["cpu_to_gpu"] == {"mlt": 1}
    assert result["load_avg_latency_us"] == 2000.0
    assert result["tier_latency_us"]["cpu_to_gpu_complete"] == {
        "count": 1,
        "mean": 2000.0,
        "p50": 2000.0,
        "p95": 2000.0,
        "p99": 2000.0,
        "max": 2000.0,
    }
    assert result["tier_latency_us"]["ssd_load_complete"]["mean"] is None
    assert result["transfer_phase_latency_us"]["cpu_to_gpu_complete"][
        "host_pack_us"
    ]["mean"] == 70.0
    assert result["transfer_phase_latency_us"]["gpu_to_cpu_complete"][
        "host_unpack_us"
    ]["mean"] is None


def test_aggregate_metrics_tracks_right_censored_backing_utility(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "utility", "worker-r0")
    metrics.record(
        "ssd_store_complete",
        success=True,
        blocks=2,
        bytes=200,
        completed_blocks=2,
        completed_bytes=200,
        completed_key_ids=["a", "b"],
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        blocks=2,
        bytes=200,
        completed_blocks=2,
        completed_bytes=200,
        completed_key_ids=["b", "restart-only"],
    )

    result = aggregate_metrics(tmp_path, "utility")
    utility = result["observed_window_backing_utility"]

    assert utility["available"] is True
    assert utility["written_keys"] == 2
    assert utility["later_loaded_keys"] == 1
    assert utility["key_fraction"] == 0.5
    assert utility["written_bytes"] == 200
    assert utility["later_loaded_bytes"] == 100
    assert utility["byte_fraction"] == 0.5
    assert utility["censoring"] == "right-censored-at-workload-end"


def test_aggregate_metrics_tracks_ssd_promotion_prepared_for_gpu(tmp_path):
    metrics = OffloadMetrics(tmp_path, "causal", "scheduler")
    metrics.record(
        "promotion_gpu_load_prepared",
        success=True,
        request_id="request-1",
        blocks=2,
        tokens=32,
    )
    metrics.flush()

    result = aggregate_metrics(tmp_path, "causal")

    assert result["ssd_gpu_load_prepared_blocks"] == 2
    assert result["ssd_gpu_load_prepared_tokens"] == 32


def test_aggregate_metrics_requires_ordered_key_chain_for_ssd_gpu_completion(
    tmp_path
):
    metrics = OffloadMetrics(tmp_path, "chain", "scheduler")
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=2,
        completed_bytes=200,
        completed_key_ids=["roundtrip", "store-only"],
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        completed_blocks=2,
        completed_bytes=200,
        completed_key_ids=["roundtrip", "restart-only"],
    )
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        blocks=2,
        tokens=32,
        completed_key_ids=["roundtrip", "restart-only"],
    )
    metrics.flush()

    result = aggregate_metrics(tmp_path, "chain")

    assert result["ssd_gpu_load_completed_blocks"] == 2
    assert result["ssd_gpu_load_completed_tokens"] == 32
    assert result["observed_window_tier_chain"] == {
        "available": True,
        "ssd_to_gpu_completed_keys": 2,
        "same_run_roundtrip_completed_keys": 1,
        "provenance": "timestamp-ordered physical-key intersection",
    }


def test_aggregate_metrics_does_not_infer_tier_chain_from_late_ssd_events(
    tmp_path
):
    metrics = OffloadMetrics(tmp_path, "late-chain", "scheduler")
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        blocks=1,
        tokens=16,
        completed_key_ids=["late"],
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        completed_blocks=1,
        completed_bytes=100,
        completed_key_ids=["late"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=1,
        completed_bytes=100,
        completed_key_ids=["late"],
    )
    metrics.flush()

    result = aggregate_metrics(tmp_path, "late-chain")

    assert result["ssd_gpu_load_completed_blocks"] == 1
    assert result["observed_window_tier_chain"] == {
        "available": True,
        "ssd_to_gpu_completed_keys": 0,
        "same_run_roundtrip_completed_keys": 0,
        "provenance": "timestamp-ordered physical-key intersection",
    }


def test_partial_store_keeps_published_key_chain_and_failure_counter(tmp_path):
    metrics = OffloadMetrics(tmp_path, "partial-chain", "scheduler")
    metrics.record(
        "ssd_store_complete",
        success=False,
        completed_blocks=1,
        completed_bytes=100,
        completed_key_ids=["published"],
        failure_code="enospc",
    )
    metrics.record(
        "ssd_load_complete",
        success=True,
        completed_blocks=1,
        completed_bytes=100,
        completed_key_ids=["published"],
    )
    metrics.record(
        "promotion_gpu_load_completed",
        success=True,
        blocks=1,
        tokens=16,
        completed_key_ids=["published"],
    )
    metrics.flush()

    result = aggregate_metrics(tmp_path, "partial-chain")

    assert result["event_failures"]["ssd_store_complete"] == 1
    assert result["observed_window_tier_chain"] == {
        "available": True,
        "ssd_to_gpu_completed_keys": 1,
        "same_run_roundtrip_completed_keys": 1,
        "provenance": "timestamp-ordered physical-key intersection",
    }


def test_aggregate_metrics_ignores_invalid_and_wrong_run_lines(tmp_path):
    path = tmp_path / "run-a.scheduler.p1.jsonl"
    path.write_text(
        "not-json\n"
        + json.dumps({"run_id": "run-b", "event": "external_lookup", "blocks": 8})
        + "\n",
        encoding="utf-8",
    )

    result = aggregate_metrics(tmp_path, "run-a")

    assert result["external_ready_count"] == 0


def test_partial_ssd_job_reports_only_completed_payload(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-partial", "scheduler")
    metrics.record(
        "ssd_store_complete",
        success=False,
        attempted_blocks=3,
        completed_blocks=2,
        blocks=2,
        bytes=4096,
        failure_code="enospc",
    )

    result = aggregate_metrics(tmp_path, "run-partial")

    assert result["demote_count"] == 2
    assert result["demote_bytes"] == 4096
    assert result["event_failures"]["ssd_store_complete"] == 1
    assert result["event_failure_codes"] == {
        "ssd_store_complete": {"enospc": 1}
    }


def test_resource_skipped_keys_are_preserved_for_fault_gates(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-resource-skip", "scheduler")
    metrics.record(
        "ssd_store_complete",
        success=False,
        completed_blocks=1,
        completed_bytes=1024,
        completed_key_ids=["completed"],
        resource_skipped_key_ids=["skipped-a", "skipped-b", "skipped-a"],
        failure_code="resource_skipped",
    )

    result = aggregate_metrics(tmp_path, "run-resource-skip")

    assert result["event_failure_codes"] == {
        "ssd_store_complete": {"resource_skipped": 1}
    }
    assert result["resource_skipped_key_counts"] == {"ssd_store_complete": 2}


def test_ssd_phase_timings_and_durability_are_aggregated(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-phases", "scheduler")
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=1,
        completed_bytes=1024,
        blocks=1,
        bytes=1024,
        latency_s=0.01,
        durability="run",
        queue_wait_us=10.0,
        write_us=200.0,
        data_sync_us=0.0,
        index_commit_us=30.0,
    )

    result = aggregate_metrics(tmp_path, "run-phases")

    assert result["metrics_schema_version"] == 4
    assert result["ssd_durability_counts"] == {"run": 1}
    store = result["ssd_phase_latency_us"]["ssd_store_complete"]
    assert store["queue_wait_us"]["mean"] == 10.0
    assert store["write_us"]["mean"] == 200.0
    assert store["data_sync_us"]["mean"] == 0.0
    assert result["ssd_phase_latency_us"]["ssd_load_complete"]["read_us"]["mean"] is None


def test_aggregate_metrics_keeps_scheduler_and_async_attribution_separate(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-timeline", "scheduler")
    metrics.record(
        "store_prefix_admission",
        success=True,
        request_id="r1",
        admission_enabled=True,
        logical_content_blocks=2,
        physical_blocks=4,
        existing_cpu_blocks=1,
        admitted_blocks=3,
        rejected_blocks=1,
        requested_backing_blocks=2,
    )
    metrics.record(
        "promotion_reservation_wait",
        success=True,
        request_id="r1",
        reason="cpu_reserve_limit",
        queue_wait_us=100.0,
    )
    metrics.record(
        "promotion_plan_reserved",
        success=True,
        request_id="r1",
        queue_wait_us=250.0,
    )
    metrics.record(
        "promotion_plan_released",
        success=True,
        request_id="r1",
        reason="gpu_load_prepared",
        plan_elapsed_us=300.0,
    )
    metrics.record(
        "ssd_backing_submitted",
        success=True,
        blocks=2,
        bytes=4096,
        reason="high_watermark",
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        blocks=2,
        bytes=4096,
        completed_blocks=2,
        completed_bytes=4096,
        origin="deferred_backing",
    )

    result = aggregate_metrics(tmp_path, "run-timeline")

    assert result["store_prefix_admission"] == {
        "available": True,
        "events": 1,
        "physical_blocks": 4,
        "logical_content_blocks": 2,
        "existing_cpu_blocks": 1,
        "admitted_blocks": 3,
        "rejected_blocks": 1,
        "requested_backing_blocks": 2,
    }
    timeline = result["promotion_timeline"]
    assert timeline["wait_reasons"] == {"cpu_reserve_limit": 1}
    assert timeline["reserved_count"] == 1
    assert timeline["wait_transition_count"] == 1
    assert timeline["terminal_wait_request_count"] == 1
    assert timeline["duplicate_terminal_count"] == 0
    assert timeline["queue_wait_us"]["count"] == 1
    assert timeline["queue_wait_us"]["mean"] == 250.0
    assert timeline["plan_elapsed_us"]["mean"] == 300.0
    assert result["backing_execution"] == {
        "submitted_reasons": {"high_watermark": 1},
        "submitted_blocks": 2,
        "submitted_bytes": 4096,
        "deferred_reasons": {},
    }
    assert result["ssd_job_origins"] == {
        "ssd_store_complete": {"deferred_backing": 1},
        "ssd_load_complete": {},
    }


def test_aggregate_metrics_counts_each_promotion_terminal_once(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-terminal", "scheduler")
    metrics.record(
        "promotion_reservation_wait",
        success=True,
        request_id="r1",
        reason="owner_limit",
        queue_wait_us=20.0,
    )
    metrics.record(
        "promotion_reservation_wait",
        success=True,
        request_id="r1",
        reason="cpu_allocation_unavailable",
        queue_wait_us=40.0,
    )
    metrics.record(
        "promotion_fallback",
        success=True,
        request_id="r1",
        reason="resource_wait_budget_exhausted",
        fallback_stage="before_io",
        queue_wait_us=80.0,
    )
    metrics.record(
        "promotion_fallback",
        success=True,
        request_id="r1",
        reason="late_duplicate",
        fallback_stage="before_io",
        queue_wait_us=120.0,
    )

    timeline = aggregate_metrics(tmp_path, "run-terminal")["promotion_timeline"]

    assert timeline["wait_transition_count"] == 2
    assert timeline["terminal_wait_request_count"] == 1
    assert timeline["duplicate_terminal_count"] == 1
    assert timeline["fallback_before_io"] == 2
    assert timeline["fallback_during_io"] == 0
    assert timeline["queue_wait_us"]["count"] == 1
    assert timeline["queue_wait_us"]["mean"] == 80.0


def test_aggregate_metrics_separates_queue_terminal_from_io_fallback(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-io-fallback", "scheduler")
    metrics.record(
        "promotion_plan_reserved",
        success=True,
        request_id="r1",
        queue_wait_us=25.0,
    )
    metrics.record(
        "promotion_fallback",
        success=True,
        request_id="r1",
        reason="owner_stall_fallback",
        fallback_stage="during_io",
        queue_wait_us=250.0,
    )

    timeline = aggregate_metrics(tmp_path, "run-io-fallback")["promotion_timeline"]

    assert timeline["terminal_wait_request_count"] == 1
    assert timeline["duplicate_terminal_count"] == 0
    assert timeline["fallback_before_io"] == 0
    assert timeline["fallback_during_io"] == 1
    assert timeline["queue_wait_us"]["count"] == 1
    assert timeline["queue_wait_us"]["mean"] == 25.0


def test_aggregate_metrics_expands_batched_admission_and_policy_counts(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-batched", "scheduler")
    metrics.record(
        "admission",
        accepted=False,
        decision_count=31,
        blocks=31,
        reason="first_request_probation_limit",
    )
    metrics.record(
        "policy_decision",
        action="store",
        accepted=False,
        backing_tier="none",
        reason="first_request_probation_limit",
        unavailable_fields=["recompute_cost_us"],
        decision_count=31,
        logical_blocks=31,
        batched=True,
    )

    result = aggregate_metrics(tmp_path, "run-batched")

    assert result["event_counts"]["admission"] == 1
    assert result["event_counts"]["policy_decision"] == 1
    assert result["admission_rejects"] == 31
    assert result["policy_decisions"] == {
        "store": {"accepted": 0, "rejected": 31}
    }
    assert result["policy_reasons"] == {"first_request_probation_limit": 31}
    assert result["policy_unavailable_fields"] == {"recompute_cost_us": 31}


def test_aggregate_metrics_preserves_batched_lookup_denominator(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "run-lookups", "scheduler")
    metrics.record(
        "external_lookup",
        event_count=10,
        ready=True,
        pending=True,
        blocks=3,
        tokens=48,
    )

    result = aggregate_metrics(tmp_path, "run-lookups")

    assert result["external_lookup_count"] == 10
    assert result["external_ready_count"] == 3
    assert result["external_lookup_positive_count"] == 3
    assert result["external_ready_tokens"] == 48


def test_legacy_failed_ssd_job_does_not_count_requested_bytes(tmp_path):
    metrics_path = tmp_path / "legacy.jsonl"
    metrics_path.write_text(
        __import__("json").dumps(
            {
                "schema_version": 1,
                "run_id": "run-legacy",
                "role": "scheduler",
                "pid": 1,
                "event": "ssd_store_complete",
                "success": False,
                "blocks": 3,
                "bytes": 6144,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = aggregate_metrics(tmp_path, "run-legacy")

    assert result["demote_count"] == 0
    assert result["demote_bytes"] == 0


def test_metrics_writer_retries_partial_writes(tmp_path, monkeypatch):
    real_write = os.write

    def partial_write(fd, payload):
        return real_write(fd, payload[:11])

    monkeypatch.setattr(
        "src.integration.vllm.offloading.metrics.os.write",
        partial_write,
    )
    metrics = OffloadMetrics(str(tmp_path), "partial-write", "scheduler")
    metrics.record("policy_feedback", feedback="reuse", success=True)

    lines = metrics.path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["event"] for line in lines] == [
        "process_start",
        "policy_feedback",
    ]


def test_summary_metrics_skip_redundant_per_block_publication(tmp_path):
    metrics = OffloadMetrics(
        str(tmp_path), "summary", "scheduler", mode="summary"
    )
    metrics.record(
        "ssd_store_published",
        success=True,
        key_id="block-1",
        blocks=1,
        bytes=1024,
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=1,
        completed_bytes=1024,
        blocks=1,
        bytes=1024,
    )

    result = aggregate_metrics(tmp_path, "summary")

    assert result["demote_count"] == 1
    events = [
        json.loads(line)["event"]
        for line in metrics.path.read_text(encoding="utf-8").splitlines()
    ]
    assert events == ["process_start", "ssd_store_complete"]


def test_off_metrics_do_not_publish_evidence(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "disabled", "scheduler", mode="off")
    metrics.record("cpu_to_gpu_complete", success=True, blocks=1, tokens=16)
    metrics.flush()

    assert metrics.path.read_bytes() == b""


def test_aggregate_metrics_reports_malformed_jsonl_records(tmp_path):
    path = tmp_path / "run-malformed.scheduler.p1.jsonl"
    path.write_text(
        json.dumps(
            {
                "run_id": "run-malformed",
                "event": "process_start",
                "role": "scheduler",
                "pid": 1,
            }
        )
        + "\n{truncated\n",
        encoding="utf-8",
    )

    result = aggregate_metrics(tmp_path, "run-malformed")

    assert result["parse_error_count"] == 1
    assert result["parse_errors"][0]["line"] == 2
