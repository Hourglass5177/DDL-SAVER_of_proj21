from argparse import Namespace

import pytest

from experiments.run_native_data_gates import (
    FAULT_CASES,
    _evaluate_connectivity_report,
    _evaluate_expected_fault,
    _evaluate_partial_prefix,
    _evaluate_shared_flight,
    _fault_command,
    _load_events,
    _load_samples,
    _partial_prefix_command,
    _run,
    _unsupported,
)


def _result(
    *,
    external_tokens=16,
    service_gate_evidence=None,
    expected_gate_failure=None,
):
    predicates = {
        "request_errors=0": True,
        "exact_match=true": True,
        "gpu_reference_cached_tokens>0": True,
        "gpu_to_cpu_blocks>0": True,
        "ssd_demote_blocks>0": True,
        "ssd_promote_blocks>0": True,
        "ssd_store_failures=0": True,
        "ssd_load_failures=0": True,
        "ssd_gpu_load_completed_blocks>0": True,
        "same_key_three_tier_roundtrip>0": True,
        "cpu_to_gpu_blocks>0": True,
        "external_hit_tokens>0": True,
        "ssd_write_bytes>0": True,
        "ssd_read_bytes>0": True,
    }
    failed_predicates = []
    if expected_gate_failure is not None:
        predicates[expected_gate_failure] = False
        failed_predicates = [expected_gate_failure]
    return {
        "config": {
            "connector_mode": "saver-offload",
            "run_id": "run-1",
            "metrics_run_id": "run-1",
            "metrics_git_commit": "abc123",
            "metrics_git_dirty": False,
        },
        "phase": {"num_errors": 0},
        "validation": {"exact_match": True, "reference_cached_tokens": 64},
        "saver": {"external_hit_tokens": external_tokens},
        "functional_evidence_gate": {
            "requested": "offload-roundtrip",
            "passed": not failed_predicates,
            "predicates": predicates,
            "failed_predicates": failed_predicates,
        },
        "service_gate_evidence": service_gate_evidence or {},
    }


def _event(name, **fields):
    return {"event": name, "run_id": "run-1", "timestamp_ns": 1, **fields}


def _roundtrip_events(key="unaffected"):
    return [
        _event(
            "ssd_store_complete",
            success=True,
            failure_code="",
            completed_blocks=1,
            completed_key_ids=[key],
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            failure_code="",
            completed_blocks=1,
            completed_key_ids=[key],
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            completed_key_ids=[key],
            timestamp_ns=30,
        ),
    ]


def _args():
    return Namespace(
        model="Qwen/Qwen3-4B",
        model_path="/model",
        served_model_name="qwen3-4b",
        context_len=2048,
        max_model_len=4608,
        gpu_memory_utilization=0.4,
        output_len=4,
        max_num_seqs=16,
        cpu_gb=0.25,
        ssd_gb=4.0,
        promotion_max_owners=2,
        workload_gpu_blocks=100,
        seed=42,
        port_base=18910,
        wsl=False,
        partial_reserve_ratio=0.001,
    )


def test_fault_command_uses_public_expected_fault_hook_and_roundtrip_gate(tmp_path):
    command = _fault_command(
        _args(), "enospc", tmp_path / "artifacts", tmp_path / "ssd"
    )

    assert command[1].endswith("src/runtime/saver_bench.py")
    assert command[command.index("--saver-ssd-fault-mode") + 1] == (
        "enospc_before_write"
    )
    assert "--require-offload-roundtrip" in command
    assert command[command.index("--metrics-mode") + 1] == "diagnostic"


def test_missing_fault_hooks_are_explicitly_unsupported():
    assert FAULT_CASES["short-write"]["execution_supported"] is False
    assert FAULT_CASES["queue-saturation"]["hook"] is None
    result = _unsupported("fault", "no safe hook")

    assert result["status"] == "unsupported"
    assert result["value"] is None
    assert result["unit"] == "N/A"


def test_expected_enospc_requires_resource_skip_and_no_publication():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["a", "b"],
            completed_key_ids=[],
            resource_skipped_key_ids=["a", "b"],
            completed_blocks=0,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["resource_skipped_key_ids"] == ["a", "b"]


def test_expected_fault_rejects_reverse_order_unaffected_roundtrip():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
            timestamp_ns=5,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            completed_key_ids=["good"],
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            completed_blocks=1,
            completed_key_ids=["good"],
            timestamp_ns=20,
        ),
        _event(
            "ssd_store_complete",
            success=True,
            completed_blocks=1,
            completed_key_ids=["good"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "unaffected_same_run_three_tier_roundtrip" in judged["failed_checks"]


def test_expected_fault_requires_ordinary_gate_to_fail_only_expected_predicate():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault("enospc", _result(), events)

    assert judged["passed"] is False
    assert (
        "ordinary_gate_failed_only_expected_fault_predicate"
        in judged["failed_checks"]
    )


def test_expected_enospc_rejects_unattributed_failure():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["a"],
            completed_key_ids=[],
            resource_skipped_key_ids=[],
            completed_blocks=0,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "resource_skip_attribution" in judged["failed_checks"]


def test_expected_enospc_allows_partial_batch_and_judges_only_failed_keys():
    events = [
        _event(
            "ssd_store_published",
            success=True,
            key_id="completed",
        ),
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["completed", "failed"],
            completed_key_ids=["completed"],
            resource_skipped_key_ids=["failed"],
            completed_blocks=1,
            completed_bytes=128,
        ),
        *_roundtrip_events("completed"),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["completed_key_ids"] == ["completed"]
    assert judged["evidence"]["failed_key_ids"] == ["failed"]


def test_expected_enospc_rejects_completed_key_as_resource_skipped():
    events = [
        _event(
            "ssd_store_published",
            success=True,
            key_id="completed",
        ),
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["completed", "failed"],
            completed_key_ids=["completed"],
            resource_skipped_key_ids=["completed", "failed"],
            completed_blocks=1,
            completed_bytes=128,
        ),
        *_roundtrip_events("completed"),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "fault_event_key_partitions_valid" in judged["failed_checks"]
    assert "resource_skip_attribution" in judged["failed_checks"]


def test_expected_enospc_allows_valid_republish_after_failed_attempt():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
            timestamp_ns=10,
        ),
        _event(
            "ssd_store_published",
            success=True,
            key_id="failed",
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            completed_key_ids=["failed"],
            timestamp_ns=30,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["fault_keys_recovered_after_retry"] == ["failed"]


def test_expected_enospc_rejects_publication_from_failed_attempt():
    events = [
        _event(
            "ssd_store_published",
            success=True,
            key_id="failed",
            timestamp_ns=9,
        ),
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
            timestamp_ns=10,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "fault_keys_not_reported_physical_store" in judged["failed_checks"]


def test_expected_fault_excludes_ordinary_skip_classes_from_failed_keys():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["existing", "pending", "policy", "failed"],
            completed_key_ids=[],
            skipped_existing_key_ids=["existing"],
            skipped_pending_key_ids=["pending"],
            policy_skipped_key_ids=["policy"],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["failed_key_ids"] == ["failed"]
    assert judged["evidence"]["ordinary_skipped_key_ids"] == [
        "existing",
        "pending",
        "policy",
    ]


def test_load_cancel_requires_zero_staged_publication():
    events = [
        _event(
            "ssd_load_complete",
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a", "b"],
            completed_key_ids=["a"],
            resource_skipped_key_ids=[],
            completed_blocks=1,
            completed_bytes=128,
            quarantined=False,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "load_cancel_staged_all_or_nothing" in judged["failed_checks"]


def test_partial_prefix_contract_reconciles_geometry_and_three_token_ledgers():
    events = [
        _event(
            "promotion_prefix_truncated",
            success=True,
            request_id="recovery-request",
            selected_blocks=1,
            recompute_tail_blocks=2,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            job_id=7,
            completed_blocks=1,
            completed_key_ids=["a"],
            timestamp_ns=11,
        ),
        _event(
            "promotion_job_completed",
            success=True,
            request_id="recovery-request",
            job_id=7,
            timestamp_ns=11,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="recovery-request",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=12,
        ),
    ]
    samples = [
        {
            "phase": "recovery",
            "prompt_tokens": 53,
            "cached_tokens": 16,
        }
    ]

    service = {
        "partial_prefix": {
            "token_lcp_tokens": 53,
            "restored_block_positions": [0],
            "first_recomputed_block_position": 1,
            "open_tail_tokens": 5,
        }
    }
    judged = _evaluate_partial_prefix(
        _result(external_tokens=16, service_gate_evidence=service), events, samples
    )

    assert judged["passed"] is True
    assert judged["evidence"]["block_tokens"] == 16
    assert judged["evidence"]["recompute_tail_blocks"] == 2


def test_partial_prefix_allows_unrelated_run_external_tokens_above_request_tokens():
    events = [
        _event(
            "promotion_prefix_truncated",
            success=True,
            request_id="r",
            selected_blocks=1,
            recompute_tail_blocks=1,
            timestamp_ns=1,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            job_id=8,
            completed_blocks=1,
            completed_key_ids=["a"],
            timestamp_ns=2,
        ),
        _event(
            "promotion_job_completed",
            success=True,
            request_id="r",
            job_id=8,
            timestamp_ns=2,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="r",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=3,
        ),
    ]

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=32,
            service_gate_evidence={
                "partial_prefix": {
                    "token_lcp_tokens": 33,
                    "restored_block_positions": [0],
                    "first_recomputed_block_position": 1,
                    "open_tail_tokens": 1,
                }
            },
        ),
        events,
        [{"phase": "recovery", "prompt_tokens": 33, "cached_tokens": 16}],
    )

    assert judged["passed"] is True


def test_partial_prefix_is_unsupported_without_logical_block_positions():
    events = [
        _event(
            "promotion_prefix_truncated",
            success=True,
            request_id="r",
            selected_blocks=1,
            recompute_tail_blocks=1,
            timestamp_ns=1,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            job_id=9,
            completed_blocks=1,
            completed_key_ids=["a"],
            timestamp_ns=2,
        ),
        _event(
            "promotion_job_completed",
            success=True,
            request_id="r",
            job_id=9,
            timestamp_ns=2,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="r",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=3,
        ),
    ]

    judged = _evaluate_partial_prefix(
        _result(),
        events,
        [{"phase": "recovery", "prompt_tokens": 33, "cached_tokens": 16}],
    )

    assert judged["status"] == "unsupported"
    assert "logical block positions" in judged["unavailable_reason"]


def test_partial_command_uses_bounded_reserve_with_ordinary_roundtrip_gate(
    tmp_path,
):
    command = _partial_prefix_command(
        _args(), tmp_path / "artifacts", tmp_path / "ssd"
    )

    assert command[command.index("--promotion-reserve-ratio") + 1] == "0.001"
    assert "--require-offload-roundtrip" in command


def test_partial_prefix_rejects_ssd_read_after_gpu_completion():
    service = {
        "partial_prefix": {
            "token_lcp_tokens": 33,
            "restored_block_positions": [0],
            "first_recomputed_block_position": 1,
            "open_tail_tokens": 1,
        }
    }
    events = [
        _event(
            "promotion_prefix_truncated",
            success=True,
            request_id="r",
            selected_blocks=1,
            recompute_tail_blocks=1,
            timestamp_ns=10,
        ),
        _event(
            "promotion_job_completed",
            success=True,
            request_id="r",
            job_id=10,
            timestamp_ns=15,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="r",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            job_id=10,
            completed_blocks=1,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_partial_prefix(
        _result(service_gate_evidence=service),
        events,
        [{"phase": "recovery", "prompt_tokens": 33, "cached_tokens": 16}],
    )

    assert judged["passed"] is False
    assert "physical_ssd_load_precedes_gpu_completion" in judged["failed_checks"]


def test_shared_flight_contract_requires_explicit_service_snapshot():
    judged = _evaluate_shared_flight(_result(), [_event("server_started")])

    assert judged["status"] == "unsupported"
    assert "same-boundary" in judged["unavailable_reason"]


def test_shared_flight_contract_accepts_coalesced_read_and_zero_final_state():
    service = {
        "shared_flight": {
            "same_boundary_exact": True,
            "reference_cached_tokens": 64,
            "concurrent_request_count": 2,
            "shared_key_ids": ["a", "b"],
            "competition_or_cancel_outcomes_valid": True,
            "failed_competitor_external_hit_tokens": 0,
            "cpu_ready_hits_preserved": True,
            "final_state": {
                "active_plans": 0,
                "key_flights": 0,
                "job_tokens": 0,
                "deferred_requests": 0,
                "reserved_refs": 0,
                "staging_blocks": 0,
            },
        }
    }
    events = [
        _event("promotion_waiter_joined", job_id=7, timestamp_ns=20),
        _event(
            "promotion_flight_completed",
            job_id=7,
            success=True,
            consumer_count=2,
            completed_key_ids=["a", "b"],
            timestamp_ns=40,
        ),
        _event(
            "ssd_load_complete",
            job_id=7,
            success=True,
            completed_key_ids=["a", "b"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_shared_flight(
        _result(service_gate_evidence=service), events
    )

    assert judged["passed"] is True
    assert judged["evidence"]["physical_key_read_counts"] == {"a": 1, "b": 1}


@pytest.mark.parametrize(
    ("join_ns", "load_ns", "flight_ns"),
    [(50, 30, 40), (20, 50, 40), (0, 30, 40)],
)
def test_shared_flight_rejects_missing_or_reverse_causality(
    join_ns, load_ns, flight_ns
):
    service = {
        "shared_flight": {
            "same_boundary_exact": True,
            "reference_cached_tokens": 64,
            "concurrent_request_count": 2,
            "shared_key_ids": ["a"],
            "competition_or_cancel_outcomes_valid": True,
            "failed_competitor_external_hit_tokens": 0,
            "cpu_ready_hits_preserved": True,
            "final_state": {
                field: 0
                for field in (
                    "active_plans",
                    "key_flights",
                    "job_tokens",
                    "deferred_requests",
                    "reserved_refs",
                    "staging_blocks",
                )
            },
        }
    }
    events = [
        _event("promotion_waiter_joined", job_id=7, timestamp_ns=join_ns),
        _event(
            "promotion_flight_completed",
            job_id=7,
            success=True,
            consumer_count=2,
            completed_key_ids=["a"],
            timestamp_ns=flight_ns,
        ),
        _event(
            "ssd_load_complete",
            job_id=7,
            success=True,
            completed_key_ids=["a"],
            timestamp_ns=load_ns,
        ),
    ]

    judged = _evaluate_shared_flight(
        _result(service_gate_evidence=service), events
    )

    assert judged["passed"] is False


def test_shared_flight_rejects_unrelated_physical_read_job():
    service = {
        "shared_flight": {
            "same_boundary_exact": True,
            "reference_cached_tokens": 64,
            "concurrent_request_count": 2,
            "shared_key_ids": ["a"],
            "competition_or_cancel_outcomes_valid": True,
            "failed_competitor_external_hit_tokens": 0,
            "cpu_ready_hits_preserved": True,
            "final_state": {
                field: 0
                for field in (
                    "active_plans",
                    "key_flights",
                    "job_tokens",
                    "deferred_requests",
                    "reserved_refs",
                    "staging_blocks",
                )
            },
        }
    }
    events = [
        _event("promotion_waiter_joined", job_id=7, timestamp_ns=20),
        _event(
            "promotion_flight_completed",
            job_id=7,
            success=True,
            consumer_count=2,
            completed_key_ids=["a"],
            timestamp_ns=40,
        ),
        _event(
            "ssd_load_complete",
            job_id=99,
            success=True,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_shared_flight(
        _result(service_gate_evidence=service), events
    )

    assert judged["passed"] is False
    assert "one_physical_read_per_shared_key" in judged["failed_checks"]


def test_trace_connectivity_is_blocked_by_selected_failed_prerequisite(
    monkeypatch, tmp_path
):
    args = Namespace(
        gates="shared-flight,trace-connectivity",
        fault_cases="enospc",
        partial_reserve_ratio=0.5,
        output_root=tmp_path,
    )
    connectivity_calls = []
    monkeypatch.setattr(
        "experiments.run_native_data_gates._execute_shared_flight",
        lambda _args: _unsupported("shared-flight", "missing service evidence"),
    )
    monkeypatch.setattr(
        "experiments.run_native_data_gates._execute_connectivity",
        lambda *_args: connectivity_calls.append(True),
    )

    report = _run(args)

    assert connectivity_calls == []
    assert report["status"] == "incomplete"
    assert report["results"]["trace-connectivity"]["status"] == "blocked"
    assert report["results"]["trace-connectivity"]["blocking_gates"] == {
        "shared-flight": "unsupported"
    }


def test_connectivity_report_is_not_performance_evidence():
    report = {
        "schema_version": "saver.trace-connectivity.v1",
        "connectivity": {
            "point_count": 1,
            "search_performed": False,
            "cross_mode_comparison_performed": False,
            "arrival_offsets_rescaled": False,
            "performance_claim_eligible": False,
            "actual_reuse_tier": "none_observed",
            "evidence": {
                "passed": True,
                "performance_claim_eligible": False,
            },
        },
    }

    judged = _evaluate_connectivity_report(report)

    assert judged["passed"] is True
    assert judged["performance_claim_eligible"] is False


def test_native_gate_rejects_malformed_raw_metrics(tmp_path):
    metrics = tmp_path / "raw_metrics"
    metrics.mkdir()
    (metrics / "run.scheduler.p1.jsonl").write_text(
        '{"event":"ssd_store_complete","timestamp_ns":1}\n{truncated\n',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="malformed records"):
        _load_events(tmp_path)


@pytest.mark.parametrize(
    "invalid_line",
    ["{truncated", '["not", "an", "object"]'],
)
def test_native_gate_rejects_malformed_request_samples(tmp_path, invalid_line):
    (tmp_path / "request_samples.jsonl").write_text(
        '{"phase":"recovery"}\n' + invalid_line + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="malformed records"):
        _load_samples(tmp_path)
