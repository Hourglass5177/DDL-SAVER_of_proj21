from argparse import Namespace

import pytest

from experiments.run_native_data_gates import (
    FAULT_CASES,
    _causal_three_tier_roundtrip_keys,
    _evaluate_connectivity_report,
    _evaluate_expected_fault,
    _evaluate_partial_prefix,
    _evaluate_shared_flight,
    _fault_command,
    _load_events,
    _load_samples,
    _partial_prefix_command,
    _request_id_matches,
    _run,
    _shared_flight_command,
    _unsupported,
)

_PARTIAL_BYTES_PER_TOKEN = 147456
_PARTIAL_BLOCK_TOKENS = 16
_PARTIAL_BLOCK_BYTES = _PARTIAL_BYTES_PER_TOKEN * _PARTIAL_BLOCK_TOKENS


def _result(
    *,
    external_tokens=64,
    service_gate_evidence=None,
    expected_gate_failure=None,
    reference_cached_tokens=64,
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
        "diagnostic_only": True,
        "performance_claim_eligible": False,
        "config": {
            "connector_mode": "saver-offload",
            "run_id": "run-1",
            "metrics_run_id": "run-1",
            "metrics_git_commit": "abc123",
            "metrics_git_dirty": False,
            "ablation": None,
            "effective_policy_mode": "saver",
        },
        "phase": {"num_errors": 0},
        "validation": {
            "exact_match": True,
            "reference_cached_tokens": reference_cached_tokens,
            "all_recovery_phases_exact": True,
        },
        "saver": {"external_hit_tokens": external_tokens},
        "functional_evidence_gate": {
            "requested": "offload-roundtrip",
            "passed": not failed_predicates,
            "predicates": predicates,
            "failed_predicates": failed_predicates,
        },
        "service_gate_evidence": service_gate_evidence or {},
    }


def _partial_result(**kwargs):
    """Construct the explicitly controlled-LRU partial service-gate fixture."""
    result = _result(**kwargs)
    block_tokens = _PARTIAL_BLOCK_TOKENS
    context_len = 2048
    reference_blocks = 127
    reserved_blocks = 140
    bytes_per_token = _PARTIAL_BYTES_PER_TOKEN
    minimum_gib = (
        reserved_blocks * block_tokens * bytes_per_token / 1024**3
    )
    effective_gib = max(0.25, minimum_gib)
    result["config"].update(
        {
            "ablation": "no_ghost_ftrl",
            "effective_policy_mode": "lru",
            "context_len": context_len,
            "lmcache_cpu_gb": effective_gib,
            "service_gate_cpu_pool_requested_gib": 0.25,
            "service_gate_cpu_pool_effective_gib": effective_gib,
            "service_gate_cpu_pool_minimum_gib": minimum_gib,
            "service_gate_cpu_pool_reference_blocks": reference_blocks,
            "service_gate_cpu_pool_reserved_blocks": reserved_blocks,
            "service_gate_cpu_pool_geometry_source": "local_huggingface_config",
            "service_gate_cpu_pool_geometry_dtype": "bfloat16",
            "service_gate_cpu_pool_geometry_bytes_per_token": bytes_per_token,
            "service_gate_cpu_pool_geometry_block_tokens": block_tokens,
        }
    )
    return result


def _event(name, **fields):
    return {"event": name, "run_id": "run-1", "timestamp_ns": 1, **fields}


def _roundtrip_events(key="unaffected"):
    return [
        _event(
            "ssd_store_complete",
            success=True,
            failure_code="",
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=[key],
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            failure_code="",
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=[key],
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            blocks=1,
            completed_key_ids=[key],
            timestamp_ns=30,
        ),
    ]


def _request_identity(
    request_id,
    *,
    phase,
    cached_tokens,
    prompt_tokens=53,
    prompt_sha="same-prompt",
    digest="same-output",
    prompt_token_ids_sha=None,
    prompt_token_count_exact=None,
):
    """客户端实际 HTTP 事实；位置/状态不能从这个对象伪造。"""
    return {
        "rid": request_id,
        "request_id": request_id,
        "response_request_id": request_id,
        "match": True,
        "request_id_match": True,
        "phase": phase,
        "success": True,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "prompt_sha256": prompt_sha,
        "prompt_token_ids_sha256": prompt_token_ids_sha,
        "prompt_token_count_exact": prompt_token_count_exact,
        "output_tokens": 4,
        "output_sha256": digest,
    }


def _partial_client_facts(*, recovery_id="partial_recovery-0", response_id=None):
    prefix_digest = "primer-prompt"
    identity = _request_identity(
        recovery_id,
        phase="partial_recovery",
        cached_tokens=16,
        prompt_token_ids_sha="same-prompt",
        prompt_token_count_exact=53,
    )
    if response_id is not None:
        identity["response_request_id"] = response_id
        identity["match"] = False
        identity["request_id_match"] = False
    return {
        "schema_version": 2,
        "kind": "partial_prefix_client",
        "diagnostic_only": True,
        "request_identity": [
            _request_identity(
                "reference-0",
                phase="reference",
                cached_tokens=16,
                prompt_token_ids_sha="same-prompt",
                prompt_token_count_exact=53,
            ),
            _request_identity(
                "primer-0",
                phase="primer",
                cached_tokens=0,
                prompt_tokens=16,
                prompt_sha="primer-prompt",
                prompt_token_ids_sha=prefix_digest,
                prompt_token_count_exact=16,
            ),
            identity,
        ],
        "reference_request_id": "reference-0",
        "recovery_request_ids": [recovery_id],
        "primer_request_id": "primer-0",
        "same_boundary_exact": True,
        "token_boundary": {
            "block_tokens": 16,
            "primer_token_count": 16,
            "primer_token_ids_sha256": prefix_digest,
            "reference_prefix_token_ids_sha256": prefix_digest,
            "recovery_prefix_token_ids_sha256": [prefix_digest],
        },
    }


def _partial_events(*, request_id="partial_recovery-0", include_gpu=True):
    events = [
        _event(
            "promotion_prefix_truncated",
            success=True,
            request_id=request_id,
            evidence_contract="saver.partial-prefix.v1",
            block_tokens=16,
            position_source="vllm_prefix_lookup_order",
            requested_logical_blocks=3,
            selected_logical_blocks=1,
            recompute_full_blocks=2,
            selected_logical_positions=[0],
            first_recomputed_block_position=1,
            selected_key_ids=["a"],
            selected_blocks=1,
            recompute_tail_blocks=2,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            job_id=7,
            completed_blocks=1,
            completed_bytes=_PARTIAL_BLOCK_BYTES,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_job_completed",
            success=True,
            request_id=request_id,
            job_id=7,
            blocks=1,
            timestamp_ns=21,
        ),
    ]
    if include_gpu:
        events.append(
            _event(
                "promotion_gpu_load_completed",
                success=True,
                request_id=request_id,
                blocks=1,
                tokens=16,
                completed_key_ids=["a"],
                completed_logical_positions=[0],
                timestamp_ns=30,
            )
        )
        events.append(
            _event(
                "promotion_state_snapshot",
                trigger="request_finished",
                request_id=request_id,
                active_plans=0,
                promotion_scans=0,
                waiting_requests=0,
                key_flights=0,
                physical_flight_jobs=0,
                job_tokens=0,
                promotion_transfer_jobs=0,
                deferred_requests=0,
                reserved_ref_keys=0,
                reserved_refs=0,
                gpu_load_tracking_requests=0,
                staging_blocks=0,
                secondary_pending_read_jobs=0,
                secondary_pending_read_bytes=0,
                secondary_active_key_refs=0,
                secondary_active_read_refs=0,
                secondary_active_write_refs=0,
                secondary_queued_read_blocks=0,
                timestamp_ns=31,
            )
        )
    events.extend(
        [
            _event(
                "ssd_store_published",
                success=True,
                key_id="a",
                blocks=1,
                bytes=_PARTIAL_BLOCK_BYTES,
                timestamp_ns=5,
            ),
            _event(
                "ssd_store_complete",
                success=True,
                job_id=3,
                completed_blocks=1,
                completed_bytes=_PARTIAL_BLOCK_BYTES,
                completed_key_ids=["a"],
                timestamp_ns=6,
            ),
            _event(
                "promotion_flight_completed",
                success=True,
                job_id=7,
                blocks=1,
                completed_key_ids=["a"],
                timestamp_ns=22,
            ),
        ]
    )
    return events


def _shared_client_facts(*, response_ids=None):
    response_ids = response_ids or ["recovery-1", "recovery-2"]
    identities = [
        _request_identity("reference-request", phase="reference", cached_tokens=32),
        *[
            _request_identity(
                request_id,
                phase="shared_recovery",
                cached_tokens=32,
            )
            for request_id in ("recovery-1", "recovery-2")
        ],
    ]
    for identity, response_id in zip(identities[1:], response_ids):
        identity["response_request_id"] = response_id
        identity["match"] = response_id == identity["request_id"]
        identity["request_id_match"] = identity["match"]
    return {
        "schema_version": 2,
        "kind": "shared_flight_client",
        "diagnostic_only": True,
        "request_identity": identities,
        "reference_request_id": "reference-request",
        "recovery_request_ids": ["recovery-1", "recovery-2"],
        "reference_cached_tokens": 32,
        "same_boundary_exact": True,
        "concurrent_request_count": 2,
        # 这些是客户端观察到的竞态结果；物理 join/read/GPU/state 仍必须
        # 从 raw events 重算，不能靠 service snapshot 代替。
        "competition_or_cancel_outcomes_valid": True,
        "failed_competitor_external_hit_tokens": 0,
        "cpu_ready_hits_preserved": True,
    }


def _partial_sample(**overrides):
    sample = {
        "rid": "partial_recovery-0",
        "phase": "partial_recovery",
        "prompt_tokens": 53,
        "cached_tokens": 16,
    }
    sample.update(overrides)
    return sample


def _shared_events(
    *,
    duplicate_read=False,
    include_gpu=True,
    gpu_consumers=("recovery-1", "recovery-2"),
    latest_state=True,
):
    events = [
        _event(
            "promotion_waiter_joined",
            request_id="recovery-2",
            job_id=7,
            overlap_blocks=2,
            timestamp_ns=20,
        ),
        _event(
            "ssd_load_complete",
            job_id=7,
            success=True,
            completed_key_ids=["a", "b"],
            completed_blocks=2,
            completed_bytes=256,
            timestamp_ns=30,
        ),
        _event(
            "promotion_job_completed",
            request_id="recovery-1",
            job_id=7,
            success=True,
            blocks=2,
            timestamp_ns=35,
        ),
        _event(
            "promotion_job_completed",
            request_id="recovery-2",
            job_id=7,
            success=True,
            blocks=2,
            timestamp_ns=36,
        ),
        _event(
            "promotion_flight_completed",
            job_id=7,
            success=True,
            blocks=2,
            consumer_count=2,
            consumer_request_ids=["recovery-1", "recovery-2"],
            completed_key_ids=["a", "b"],
            timestamp_ns=40,
        ),
    ]
    if duplicate_read:
        events.insert(
            2,
            _event(
                "ssd_load_complete",
                job_id=7,
                success=True,
                completed_key_ids=["a", "b"],
                completed_blocks=2,
                completed_bytes=256,
                timestamp_ns=31,
            ),
        )
    if include_gpu:
        events.extend(
            [
                _event(
                    "promotion_gpu_load_completed",
                    request_id=request_id,
                    success=True,
                    blocks=2,
                    tokens=32,
                    completed_key_ids=["a", "b"],
                    completed_logical_positions=[0, 1],
                    timestamp_ns=50 + index,
                )
                for index, request_id in enumerate(gpu_consumers)
            ]
        )
    # 旧的中间 snapshot 不能覆盖最后一个 request_finished 后的真实状态。
    events.append(
        _event(
            "promotion_state_snapshot",
            trigger="request_finished",
            request_id="recovery-1",
            active_plans=1,
            promotion_scans=1,
            waiting_requests=0,
            key_flights=1,
            physical_flight_jobs=1,
            job_tokens=1,
            promotion_transfer_jobs=1,
            deferred_requests=0,
            reserved_ref_keys=1,
            reserved_refs=2,
            gpu_load_tracking_requests=1,
            staging_blocks=2,
            secondary_pending_read_jobs=1,
            secondary_pending_read_bytes=128,
            secondary_active_key_refs=2,
            secondary_active_read_refs=2,
            secondary_active_write_refs=0,
            secondary_queued_read_blocks=2,
            timestamp_ns=55,
        )
    )
    if latest_state:
        events.append(
            _event(
                "promotion_state_snapshot",
                trigger="request_finished",
                request_id="recovery-2",
                active_plans=0,
                promotion_scans=0,
                waiting_requests=0,
                key_flights=0,
                physical_flight_jobs=0,
                job_tokens=0,
                promotion_transfer_jobs=0,
                deferred_requests=0,
                reserved_ref_keys=0,
                reserved_refs=0,
                gpu_load_tracking_requests=0,
                staging_blocks=0,
                secondary_pending_read_jobs=0,
                secondary_pending_read_bytes=0,
                secondary_active_key_refs=0,
                secondary_active_read_refs=0,
                secondary_active_write_refs=0,
                secondary_queued_read_blocks=0,
                transfer_jobs=0,
                promotion_jobs=0,
                ssd_pending_jobs=0,
                ssd_queued_read_blocks=0,
                ssd_pending_read_bytes=0,
                timestamp_ns=60,
            )
        )
    return events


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
        promotion_queue_hard_timeout_s=1.0,
        promotion_queue_safety_factor=2.0,
        promotion_max_waiters=64,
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
    assert command[command.index("--promotion-queue-hard-timeout-s") + 1] == "1.0"
    assert command[command.index("--promotion-queue-safety-factor") + 1] == "2.0"
    assert command[command.index("--promotion-max-waiters") + 1] == "64"


def test_load_cancel_command_uses_two_recovery_diagnostic_workload(tmp_path):
    command = _fault_command(
        _args(), "load-cancel", tmp_path / "artifacts", tmp_path / "ssd"
    )

    assert command[command.index("--workload") + 1] == "load_cancel_recovery"
    assert "--require-offload-roundtrip" in command


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("promotion_queue_hard_timeout_s", "--promotion-queue-hard-timeout-s"),
        ("promotion_queue_safety_factor", "--promotion-queue-safety-factor"),
        ("promotion_max_waiters", "--promotion-max-waiters"),
    ],
)
def test_native_gate_runner_rejects_nonpositive_promotion_queue_controls(
    tmp_path, field, message
):
    args = Namespace(
        gates="trace-connectivity",
        fault_cases="enospc",
        partial_reserve_ratio=0.5,
        output_root=tmp_path,
        promotion_queue_hard_timeout_s=1.0,
        promotion_queue_safety_factor=2.0,
        promotion_max_waiters=64,
    )
    setattr(args, field, 0)

    with pytest.raises(ValueError, match=message):
        _run(args)


def test_native_gate_report_records_promotion_queue_controls(monkeypatch, tmp_path):
    args = Namespace(
        gates="trace-connectivity",
        fault_cases="enospc",
        partial_reserve_ratio=0.5,
        output_root=tmp_path,
        promotion_queue_hard_timeout_s=1.5,
        promotion_queue_safety_factor=3.0,
        promotion_max_waiters=32,
    )
    monkeypatch.setattr(
        "experiments.run_native_data_gates._execute_connectivity",
        lambda *_args: {"status": "passed", "passed": True},
    )

    report = _run(args)

    assert report["config"] == {
        "promotion_queue_hard_timeout_s": 1.5,
        "promotion_queue_safety_factor": 3.0,
        "promotion_max_waiters": 32,
    }


def test_new_service_safe_fault_hooks_are_registered():
    assert FAULT_CASES["short-write"]["hook"] == "short_write_after_partial"
    assert FAULT_CASES["short-write"]["execution_supported"] is True
    assert FAULT_CASES["queue-saturation"]["hook"] == "queue_saturation"
    assert FAULT_CASES["queue-saturation"]["execution_supported"] is True
    assert FAULT_CASES["queue-saturation"]["expected_runner_nonzero"] is False


def test_unsafe_crash_hook_remains_explicitly_unsupported():
    assert FAULT_CASES["crash-reconciliation"]["execution_supported"] is False
    result = _unsupported("fault", "no safe hook")

    assert result["status"] == "unsupported"
    assert result["value"] is None
    assert result["unit"] == "N/A"


def test_expected_short_write_rejects_publication_before_retry():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="short_write",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=[],
            completed_blocks=0,
            timestamp_ns=5,
        ),
        _event(
            "ssd_store_published",
            success=True,
            key_id="failed",
            timestamp_ns=4,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "short-write",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert "fault_keys_not_reported_physical_store" in judged["failed_checks"]


def test_expected_queue_saturation_is_resource_skip_not_store_failure():
    events = [
        _event(
            "ssd_store_complete",
            success=True,
            failure_code="write_backpressure",
            attempted_key_ids=["skipped"],
            completed_key_ids=[],
            resource_skipped_key_ids=["skipped"],
            completed_blocks=0,
            timestamp_ns=5,
        ),
        *_roundtrip_events(),
    ]

    judged = _evaluate_expected_fault(
        "queue-saturation",
        _result(),
        events,
        {
            "resource_skipped_key_counts": {
                "ssd_store_complete": 1,
            }
        },
    )

    assert judged["passed"] is True
    assert judged["checks"]["ordinary_gate_matches_expected_fault_semantics"] is True
    assert judged["evidence"]["resource_skipped_key_ids"] == ["skipped"]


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


def test_expected_store_fault_counts_completed_subset_without_successful_job():
    events = [
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["completed", "failed"],
            completed_key_ids=["completed"],
            resource_skipped_key_ids=["failed"],
            completed_blocks=1,
            completed_bytes=128,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["completed"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            blocks=1,
            tokens=16,
            completed_key_ids=["completed"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["unaffected_roundtrip_key_ids"] == ["completed"]


def test_failed_load_completed_keys_never_form_physical_chain():
    events = [
        _event(
            "ssd_store_complete",
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            job_id=1,
            success=False,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    assert _causal_three_tier_roundtrip_keys(events) == set()


def test_load_cancel_requires_post_fault_retry_of_canceled_key():
    events = [
        _event(
            "ssd_store_complete",
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=5,
        ),
        _event(
            "ssd_load_complete",
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            job_id=2,
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_flight_completed",
            job_id=2,
            success=True,
            blocks=1,
            completed_key_ids=["a"],
            consumer_request_ids=["retry"],
            timestamp_ns=25,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="retry",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["post_cancel_complete_retry"] is True


def test_load_cancel_requires_complete_canceled_key_set_on_retry():
    events = [
        _event(
            "ssd_load_complete",
            job_id=1,
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a", "b"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            job_id=2,
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_flight_completed",
            job_id=2,
            success=True,
            blocks=1,
            completed_key_ids=["a"],
            consumer_request_ids=["retry"],
            timestamp_ns=25,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="retry",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert judged["evidence"]["post_cancel_complete_retry"] is False
    assert (
        "load_cancel_retried_complete_failed_set_to_gpu"
        in judged["failed_checks"]
    )


def test_load_cancel_accepts_complete_multi_key_retry_as_one_staged_set():
    events = [
        _event(
            "ssd_load_complete",
            job_id=1,
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a", "b"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            job_id=2,
            success=True,
            completed_blocks=2,
            completed_bytes=256,
            completed_key_ids=["a", "b"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_flight_completed",
            job_id=2,
            success=True,
            blocks=2,
            completed_key_ids=["a", "b"],
            consumer_request_ids=["retry"],
            timestamp_ns=25,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="retry",
            blocks=2,
            tokens=32,
            completed_key_ids=["a", "b"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is True
    assert judged["evidence"]["post_fault_load_to_gpu_key_sets"] == [["a", "b"]]


def test_load_cancel_rejects_same_keys_spliced_across_jobs():
    events = [
        _event(
            "ssd_load_complete",
            job_id=1,
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            job_id=2,
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_flight_completed",
            job_id=3,
            success=True,
            blocks=1,
            completed_key_ids=["a"],
            consumer_request_ids=["retry"],
            timestamp_ns=25,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            request_id="retry",
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert judged["evidence"]["post_cancel_complete_retry"] is False


def test_load_cancel_rejects_only_pre_fault_physical_chain():
    events = [
        *_roundtrip_events("a"),
        _event(
            "ssd_load_complete",
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=40,
        ),
    ]

    judged = _evaluate_expected_fault(
        "load-cancel",
        _result(expected_gate_failure="ssd_load_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert (
        "load_cancel_retried_complete_failed_set_to_gpu"
        in judged["failed_checks"]
    )


def test_load_cancel_requires_both_recovery_outputs_exact():
    events = [
        _event(
            "ssd_store_complete",
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=5,
        ),
        _event(
            "ssd_load_complete",
            success=False,
            failure_code="canceled",
            attempted_key_ids=["a"],
            completed_key_ids=[],
            completed_blocks=0,
            completed_bytes=0,
            quarantined=False,
            timestamp_ns=10,
        ),
        _event(
            "ssd_load_complete",
            success=True,
            completed_blocks=1,
            completed_bytes=128,
            completed_key_ids=["a"],
            timestamp_ns=20,
        ),
        _event(
            "promotion_gpu_load_completed",
            success=True,
            blocks=1,
            tokens=16,
            completed_key_ids=["a"],
            timestamp_ns=30,
        ),
    ]
    result = _result(expected_gate_failure="ssd_load_failures=0")
    result["validation"]["all_recovery_phases_exact"] = False

    judged = _evaluate_expected_fault("load-cancel", result, events)

    assert judged["passed"] is False
    assert "load_cancel_recovery_outputs_exact" in judged["failed_checks"]


def test_expected_fault_requires_one_shot_failure_event():
    fault = _event(
        "ssd_store_complete",
        success=False,
        failure_code="enospc",
        attempted_key_ids=["failed"],
        completed_key_ids=[],
        resource_skipped_key_ids=["failed"],
        completed_blocks=0,
        completed_bytes=0,
        timestamp_ns=5,
    )
    repeated = dict(fault, timestamp_ns=6)

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        [fault, repeated, *_roundtrip_events()],
    )

    assert judged["passed"] is False
    assert "one_shot_fault_event" in judged["failed_checks"]


def test_store_fault_rejects_unaffected_chain_completed_before_fault():
    events = [
        *_roundtrip_events("unaffected"),
        _event(
            "ssd_store_complete",
            success=False,
            failure_code="enospc",
            attempted_key_ids=["failed"],
            completed_key_ids=[],
            resource_skipped_key_ids=["failed"],
            completed_blocks=0,
            completed_bytes=0,
            timestamp_ns=40,
        ),
    ]

    judged = _evaluate_expected_fault(
        "enospc",
        _result(expected_gate_failure="ssd_store_failures=0"),
        events,
    )

    assert judged["passed"] is False
    assert (
        "unaffected_same_run_three_tier_roundtrip"
        in judged["failed_checks"]
    )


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


def test_partial_prefix_derives_positions_and_identity_from_raw_events():
    events = _partial_events(request_id="partial_recovery-0")
    samples = [_partial_sample()]
    service = _partial_client_facts()

    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        events,
        samples,
    )

    assert judged["passed"] is True
    evidence = judged["evidence"]
    assert evidence["block_tokens"] == 16
    assert evidence["recompute_tail_blocks"] == 2
    assert evidence["selected_logical_positions"] == [0]
    assert evidence["completed_logical_positions"] == [0]
    assert evidence["first_recomputed_block_position"] == 1
    assert evidence["request_id"] == "partial_recovery-0"


def test_generic_gate_fixture_does_not_implicitly_claim_controlled_lru():
    assert _result()["config"] == {
        "connector_mode": "saver-offload",
        "run_id": "run-1",
        "metrics_run_id": "run-1",
        "metrics_git_commit": "abc123",
        "metrics_git_dirty": False,
        "ablation": None,
        "effective_policy_mode": "saver",
    }
    assert _partial_result()["config"]["effective_policy_mode"] == "lru"


@pytest.mark.parametrize(
    "mutation",
    ["missing-field", "effective-below-minimum", "lmcache-mismatch", "bad-reserve"],
)
def test_partial_prefix_requires_recorded_cpu_budget_contract(mutation):
    result = _partial_result(
        external_tokens=16,
        reference_cached_tokens=16,
        service_gate_evidence=_partial_client_facts(),
    )
    config = result["config"]
    if mutation == "missing-field":
        config.pop("service_gate_cpu_pool_geometry_source")
    elif mutation == "effective-below-minimum":
        config["service_gate_cpu_pool_effective_gib"] = 0.01
        config["lmcache_cpu_gb"] = 0.01
    elif mutation == "lmcache-mismatch":
        config["lmcache_cpu_gb"] += 0.1
    else:
        config["service_gate_cpu_pool_reserved_blocks"] = 127

    judged = _evaluate_partial_prefix(
        result, _partial_events(), [_partial_sample()]
    )

    assert judged["passed"] is False
    assert (
        "partial_cpu_pool_budget_fields_present"
        if mutation == "missing-field"
        else "partial_cpu_pool_budget_contract_valid"
    ) in judged["failed_checks"]


def test_partial_prefix_rejects_multiple_selected_keys_despite_matching_stages():
    events = _partial_events()
    truncation = events[0]
    truncation["selected_key_ids"] = ["a", "b"]
    load = next(event for event in events if event["event"] == "ssd_load_complete")
    load.update(completed_key_ids=["a", "b"], completed_blocks=2)
    gpu = next(
        event for event in events if event["event"] == "promotion_gpu_load_completed"
    )
    gpu["completed_key_ids"] = ["a", "b"]
    flight = next(
        event
        for event in events
        if event["event"] == "promotion_flight_completed"
    )
    flight["completed_key_ids"] = ["a", "b"]
    events.extend(
        [
            _event("ssd_store_published", success=True, key_id="b", blocks=1, timestamp_ns=5),
            _event(
                "ssd_store_complete",
                success=True,
                job_id=4,
                completed_blocks=1,
                completed_bytes=128,
                completed_key_ids=["b"],
                timestamp_ns=6,
            ),
        ]
    )

    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "unique_selected_block_key_contract" in judged["failed_checks"]


def test_partial_prefix_rejects_job_and_flight_without_its_own_ssd_load():
    events = _partial_events()
    events.extend(
        [
            _event(
                "promotion_job_completed",
                success=True,
                request_id="partial_recovery-0",
                job_id=8,
                blocks=1,
                timestamp_ns=21,
            ),
            _event(
                "promotion_flight_completed",
                success=True,
                job_id=8,
                blocks=1,
                completed_key_ids=["a"],
                timestamp_ns=22,
            ),
        ]
    )

    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "one_physical_ssd_load_per_promotion_job" in judged["failed_checks"]
    assert "unique_load_job_flight_binding" in judged["failed_checks"]


@pytest.mark.parametrize(
    "mutation",
    ["missing-ledger", "duplicate-id", "wrong-phase", "detached-record"],
)
def test_partial_prefix_rejects_noncanonical_client_ledger(mutation):
    service = _partial_client_facts()
    if mutation == "missing-ledger":
        service.pop("request_identity")
    elif mutation == "duplicate-id":
        service["request_identity"].append(dict(service["request_identity"][0]))
    elif mutation == "wrong-phase":
        service["request_identity"][-1]["phase"] = "pressure"
    else:
        service["reference"] = dict(service["request_identity"][0])

    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        _partial_events(),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "client_request_identity_bound" in judged["failed_checks"]


def test_partial_prefix_rejects_unrelated_primer_token_ids():
    service = _partial_client_facts()
    service["token_boundary"]["primer_token_ids_sha256"] = "unrelated"

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        _partial_events(),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "primer_is_selected_complete_prefix" in judged["failed_checks"]


@pytest.mark.parametrize(
    ("record_index", "phase"),
    [
        (0, "reference_spliced"),
        (0, "reference_0"),
        (-1, "pressure_recovery_shadow"),
    ],
)
def test_partial_prefix_requires_exact_phase_names(record_index, phase):
    service = _partial_client_facts()
    service["request_identity"][record_index]["phase"] = phase

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        _partial_events(),
        [_partial_sample(phase=phase) if record_index == -1 else _partial_sample()],
    )

    assert judged["passed"] is False
    assert "client_request_identity_bound" in judged["failed_checks"]


def test_partial_prefix_rejects_inconsistent_token_prompt_digest():
    service = _partial_client_facts()
    service["request_identity"][1]["prompt_sha256"] = "spliced-primer"

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        _partial_events(),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "token_id_prompt_digests_self_consistent" in judged["failed_checks"]


def test_partial_prefix_rejects_sample_from_different_request():
    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        _partial_events(),
        [_partial_sample(rid="other-request")],
    )

    assert judged["passed"] is False
    assert "recovery_sample_matches_client" in judged["failed_checks"]


def test_partial_prefix_rejects_client_response_request_id_mismatch():
    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence={
                "partial_prefix": _partial_client_facts(response_id="wrong-id")
            },
        ),
        _partial_events(request_id="partial_recovery-0"),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert any("request" in check and "ident" in check for check in judged["failed_checks"])


def test_partial_prefix_accepts_vllm_completion_request_id_wrapper():
    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        _partial_events(
            request_id="cmpl-partial_recovery-0-0-deadbeef"
        ),
        [_partial_sample()],
    )

    assert judged["passed"] is True


def test_partial_prefix_rejects_candidate_without_actual_gpu_completion():
    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence={"partial_prefix": _partial_client_facts()},
        ),
        _partial_events(request_id="partial_recovery-0", include_gpu=False),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "truncation_reached_gpu" in judged["failed_checks"]


def test_partial_prefix_requires_controlled_lru_eviction_profile():
    result = _result(
        external_tokens=16,
        reference_cached_tokens=16,
        service_gate_evidence=_partial_client_facts(),
    )
    result["config"]["ablation"] = None
    result["config"]["effective_policy_mode"] = "saver"

    judged = _evaluate_partial_prefix(
        result,
        _partial_events(),
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert "controlled_lru_eviction_profile" in judged["failed_checks"]


@pytest.mark.parametrize(
    "mutation",
    ["missing-publish", "missing-store", "store-after-load"],
)
def test_partial_prefix_requires_selected_key_store_before_load(mutation):
    events = _partial_events()
    if mutation == "missing-publish":
        events = [
            event
            for event in events
            if event.get("event") != "ssd_store_published"
        ]
    elif mutation == "missing-store":
        events = [
            event
            for event in events
            if event.get("event") != "ssd_store_complete"
        ]
    else:
        next(
            event
            for event in events
            if event.get("event") == "ssd_store_complete"
        )["timestamp_ns"] = 21

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert (
        "selected_key_store_load_flight_gpu_causality"
        in judged["failed_checks"]
    )


@pytest.mark.parametrize(
    ("event_name", "field", "value", "failed_check"),
    [
        (
            "ssd_load_complete",
            "completed_bytes",
            0,
            "physical_ssd_load_geometry_valid",
        ),
        (
            "promotion_flight_completed",
            "completed_key_ids",
            ["other"],
            "promotion_flight_geometry_valid",
        ),
        (
            "promotion_gpu_load_completed",
            "tokens",
            0,
            "gpu_completion_geometry_valid",
        ),
    ],
)
def test_partial_prefix_rejects_inconsistent_physical_stage_geometry(
    event_name, field, value, failed_check
):
    events = _partial_events()
    next(
        event for event in events if event.get("event") == event_name
    )[field] = value

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert failed_check in judged["failed_checks"]


@pytest.mark.parametrize(
    ("event_name", "field"),
    [
        ("ssd_store_published", "bytes"),
        ("ssd_store_complete", "completed_bytes"),
        ("ssd_load_complete", "completed_bytes"),
    ],
)
def test_partial_prefix_rejects_payload_bytes_that_disagree_with_geometry(
    event_name, field
):
    events = _partial_events()
    next(
        event for event in events if event.get("event") == event_name
    )[field] = _PARTIAL_BLOCK_BYTES - 1

    judged = _evaluate_partial_prefix(
        _partial_result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert (
        "selected_payload_bytes_match_recorded_geometry"
        in judged["failed_checks"]
    )


def test_partial_prefix_rejects_missing_promotion_flight_completion():
    events = [
        event
        for event in _partial_events()
        if event.get("event") != "promotion_flight_completed"
    ]

    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=_partial_client_facts(),
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert (
        "one_job_and_flight_completion_per_job"
        in judged["failed_checks"]
    )


def test_partial_prefix_rejects_selected_position_without_matching_gpu_position():
    events = _partial_events(request_id="partial_recovery-0")
    events[0]["selected_logical_positions"] = [1]
    service = {"partial_prefix": _partial_client_facts()}
    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert any("position" in check for check in judged["failed_checks"])


def test_partial_prefix_does_not_accept_legacy_hand_written_position_snapshot():
    events = _partial_events(request_id="partial_recovery-0")
    # 删除真实位置字段，只留下过去由 runner 手填的 service snapshot。
    events[0].pop("selected_logical_positions")
    events[0].pop("first_recomputed_block_position")
    next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    ).pop("completed_logical_positions")
    service = {
        "partial_prefix": {
            "token_lcp_tokens": 53,
            "restored_block_positions": [0],
            "first_recomputed_block_position": 1,
            "open_tail_tokens": 5,
            **_partial_client_facts(),
        }
    }
    judged = _evaluate_partial_prefix(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert judged["status"] in {"failed", "unsupported"}


def test_partial_command_uses_bounded_reserve_with_ordinary_roundtrip_gate(
    tmp_path,
):
    command = _partial_prefix_command(
        _args(), tmp_path / "artifacts", tmp_path / "ssd"
    )

    assert command[command.index("--promotion-reserve-ratio") + 1] == "0.001"
    assert "--require-offload-roundtrip" in command
    assert command[command.index("--workload") + 1] == "partial_prefix"
    assert command[command.index("--ablation") + 1] == "no_ghost_ftrl"
    assert "--service-gate-evidence" in command
    assert command[command.index("--service-gate-block-tokens") + 1] == "16"


def test_shared_flight_command_runs_public_concurrent_service_gate(tmp_path):
    command = _shared_flight_command(
        _args(), tmp_path / "artifacts", tmp_path / "ssd"
    )

    assert command[command.index("--workload") + 1] == "shared_flight"
    assert "--service-gate-evidence" in command
    assert command[command.index("--service-gate-block-tokens") + 1] == "16"
    assert "--require-offload-roundtrip" in command


def test_partial_prefix_rejects_ssd_read_after_gpu_completion():
    events = _partial_events(request_id="partial_recovery-0")
    events[1]["timestamp_ns"] = 40
    events[2]["timestamp_ns"] = 41
    events[3]["timestamp_ns"] = 30
    service = {"partial_prefix": _partial_client_facts()}

    judged = _evaluate_partial_prefix(
        _result(reference_cached_tokens=16, service_gate_evidence=service),
        events,
        [_partial_sample()],
    )

    assert judged["passed"] is False
    assert (
        "selected_key_store_load_flight_gpu_causality"
        in judged["failed_checks"]
    )


def test_shared_flight_requires_client_facts_even_when_raw_events_exist():
    judged = _evaluate_shared_flight(_result(), [_event("server_started")])

    assert judged["status"] == "unsupported"
    assert "same-boundary" in judged["unavailable_reason"]


def test_shared_flight_derives_join_consumers_reads_gpu_completions_and_final_state():
    service = _shared_client_facts()
    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service),
        _shared_events(),
    )

    assert judged["passed"] is True
    evidence = judged["evidence"]
    assert evidence["shared_key_ids"] == ["a", "b"]
    assert evidence["physical_key_read_counts"] == {"a": 1, "b": 1}
    assert evidence["consumer_request_ids"] == ["recovery-1", "recovery-2"]
    assert evidence["direct_external_gpu_consumer_ids"] == [
        "recovery-1",
        "recovery-2",
    ]
    assert evidence["gpu_resident_reuse_consumer_ids"] == []
    assert evidence["final_state_request_id"] == "recovery-2"


def test_shared_flight_rejects_missing_canonical_request_ledger():
    service = _shared_client_facts()
    service.pop("request_identity")

    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service),
        _shared_events(),
    )

    assert judged["passed"] is False
    assert "client_request_identity_bound" in judged["failed_checks"]


def test_shared_flight_rejects_reference_counter_outside_canonical_ledger():
    service = _shared_client_facts()
    service["reference_cached_tokens"] = 16
    events = _shared_events(gpu_consumers=("recovery-1",))
    gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    )
    gpu["tokens"] = 16

    judged = _evaluate_shared_flight(
        _result(
            external_tokens=16,
            reference_cached_tokens=16,
            service_gate_evidence=service,
        ),
        events,
    )

    assert judged["passed"] is False
    assert (
        "reference_cached_tokens_match_canonical_ledger"
        in judged["failed_checks"]
    )
    assert (
        "gpu_completion_counters_match_cache_boundary"
        in judged["failed_checks"]
    )


@pytest.mark.parametrize(
    ("record_index", "phase"),
    [(0, "reference_spliced"), (1, "pressure_recovery_shadow")],
)
def test_shared_flight_requires_exact_phase_names(record_index, phase):
    service = _shared_client_facts()
    service["request_identity"][record_index]["phase"] = phase

    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service),
        _shared_events(),
    )

    assert judged["passed"] is False
    assert "client_request_identity_bound" in judged["failed_checks"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("diagnostic_only", False),
        ("performance_claim_eligible", True),
        ("diagnostic_only", None),
        ("performance_claim_eligible", None),
    ],
)
def test_service_gate_requires_top_level_performance_isolation(field, value):
    result = _result(
        reference_cached_tokens=32,
        service_gate_evidence=_shared_client_facts(),
    )
    if value is None:
        result.pop(field)
    else:
        result[field] = value

    judged = _evaluate_shared_flight(result, _shared_events())

    assert judged["passed"] is False
    assert any(field.split("_")[0] in check for check in judged["failed_checks"])


def test_shared_flight_ignores_unrelated_active_background_write():
    events = _shared_events()
    final_state = events[-1]
    final_state["secondary_active_key_refs"] = 2
    final_state["secondary_active_write_refs"] = 2
    final_state["secondary_active_read_refs"] = 0

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence=_shared_client_facts(),
        ),
        events,
    )

    assert judged["passed"] is True


def test_shared_flight_rejects_active_promotion_read_reference():
    events = _shared_events()
    events[-1]["secondary_active_read_refs"] = 1

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence=_shared_client_facts(),
        ),
        events,
    )

    assert judged["passed"] is False
    assert "final_promotion_state_at_baseline" in judged["failed_checks"]


@pytest.mark.parametrize(
    ("join_ns", "load_ns", "flight_ns"),
    [(50, 30, 40), (20, 50, 40), (0, 30, 40)],
)
def test_shared_flight_rejects_missing_or_reverse_causality(
    join_ns, load_ns, flight_ns
):
    service = {"shared_flight": _shared_client_facts()}
    events = [
        _event(
            "promotion_waiter_joined",
            request_id="recovery-2",
            job_id=7,
            timestamp_ns=join_ns,
        ),
        _event(
            "promotion_flight_completed",
            job_id=7,
            success=True,
            consumer_count=2,
            consumer_request_ids=["recovery-1", "recovery-2"],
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
        _result(reference_cached_tokens=32, service_gate_evidence=service), events
    )

    assert judged["passed"] is False


def test_shared_flight_rejects_unrelated_physical_read_job():
    service = {"shared_flight": _shared_client_facts()}
    events = _shared_events()
    events[1]["job_id"] = 99

    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service), events
    )

    assert judged["passed"] is False
    assert "one_physical_read_per_shared_key" in judged["failed_checks"]


def test_shared_flight_rejects_duplicate_physical_read_for_one_flight():
    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        _shared_events(duplicate_read=True),
    )

    assert judged["passed"] is False
    assert "one_physical_read_per_shared_key" in judged["failed_checks"]


@pytest.mark.parametrize("conflicting_consumer_count", [2, 1])
def test_shared_flight_rejects_duplicate_successful_flight_completion(
    conflicting_consumer_count,
):
    events = _shared_events()
    flight = next(
        event
        for event in events
        if event.get("event") == "promotion_flight_completed"
    )
    events.append(
        {
            **flight,
            "consumer_count": conflicting_consumer_count,
            "timestamp_ns": 41,
        }
    )

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert (
        "one_successful_flight_completion_per_job"
        in judged["failed_checks"]
    )
    assert judged["evidence"]["duplicate_shared_flight_job_ids"] == [7]


def test_shared_flight_rejects_flight_without_any_actual_gpu_completion():
    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        _shared_events(include_gpu=False),
    )

    assert judged["passed"] is False
    assert any("gpu" in check for check in judged["failed_checks"])


def test_shared_flight_rejects_gpu_completion_before_flight():
    events = _shared_events(gpu_consumers=("recovery-1",))
    gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    )
    gpu["timestamp_ns"] = 39

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert "shared_keys_restored_to_gpu_after_flight" in judged["failed_checks"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("blocks", 0),
        ("blocks", 1),
        ("tokens", 0),
        ("tokens", 16),
    ],
)
def test_shared_flight_rejects_gpu_completion_counter_mismatch(field, value):
    events = _shared_events(gpu_consumers=("recovery-1",))
    gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    )
    gpu[field] = value

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert (
        "gpu_completion_counters_match_cache_boundary"
        in judged["failed_checks"]
    )


def test_shared_flight_requires_external_tokens_to_cover_direct_gpu_restores():
    judged = _evaluate_shared_flight(
        _result(
            external_tokens=63,
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        _shared_events(),
    )

    assert judged["passed"] is False
    assert (
        "external_tokens_cover_direct_gpu_restores"
        in judged["failed_checks"]
    )


def test_shared_flight_rejects_partial_direct_gpu_completion():
    events = _shared_events()
    first_gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
        and event.get("request_id") == "recovery-1"
    )
    first_gpu["completed_key_ids"] = ["a"]
    first_gpu["blocks"] = 1

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert (
        "all_observed_gpu_completions_cover_exact_shared_keys_once"
        in judged["failed_checks"]
    )


def test_shared_flight_requires_every_job_consumer_completion_pair():
    events = _shared_events(gpu_consumers=("recovery-1",))
    gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    )
    gpu["completed_key_ids"] = ["a", "b", "c", "d"]
    gpu["blocks"] = 4
    events.extend(
        [
            _event(
                "promotion_waiter_joined",
                request_id="recovery-2",
                job_id=8,
                overlap_blocks=2,
                timestamp_ns=21,
            ),
            _event(
                "ssd_load_complete",
                job_id=8,
                success=True,
                completed_key_ids=["c", "d"],
                completed_blocks=2,
                completed_bytes=256,
                timestamp_ns=31,
            ),
            _event(
                "promotion_job_completed",
                request_id="recovery-1",
                job_id=8,
                success=True,
                blocks=2,
                timestamp_ns=36,
            ),
            _event(
                "promotion_flight_completed",
                job_id=8,
                success=True,
                blocks=2,
                consumer_count=2,
                consumer_request_ids=["recovery-1", "recovery-2"],
                completed_key_ids=["c", "d"],
                timestamp_ns=41,
            ),
        ]
    )

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert "request_job_completion_matrix" in judged["failed_checks"]


def test_shared_flight_rejects_unknown_or_duplicate_job_completion():
    events = _shared_events(gpu_consumers=("recovery-1",))
    events.append(
        _event(
            "promotion_job_completed",
            request_id="unknown-consumer",
            job_id=7,
            success=True,
            blocks=2,
            timestamp_ns=37,
        )
    )

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert "request_job_completion_matrix" in judged["failed_checks"]


def test_shared_flight_rejects_load_keys_swapped_between_jobs():
    events = _shared_events(gpu_consumers=("recovery-1",))
    first_load = next(
        event
        for event in events
        if event.get("event") == "ssd_load_complete"
        and event.get("job_id") == 7
    )
    first_load["completed_key_ids"] = ["c", "d"]
    gpu = next(
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
    )
    gpu["completed_key_ids"] = ["a", "b", "c", "d"]
    gpu["blocks"] = 4
    events.extend(
        [
            _event(
                "promotion_waiter_joined",
                request_id="recovery-2",
                job_id=8,
                overlap_blocks=2,
                timestamp_ns=21,
            ),
            _event(
                "ssd_load_complete",
                job_id=8,
                success=True,
                completed_key_ids=["a", "b"],
                completed_blocks=2,
                completed_bytes=256,
                timestamp_ns=31,
            ),
            _event(
                "promotion_job_completed",
                request_id="recovery-1",
                job_id=8,
                success=True,
                blocks=2,
                timestamp_ns=36,
            ),
            _event(
                "promotion_job_completed",
                request_id="recovery-2",
                job_id=8,
                success=True,
                blocks=2,
                timestamp_ns=37,
            ),
            _event(
                "promotion_flight_completed",
                job_id=8,
                success=True,
                blocks=2,
                consumer_count=2,
                consumer_request_ids=["recovery-1", "recovery-2"],
                completed_key_ids=["c", "d"],
                timestamp_ns=41,
            ),
        ]
    )

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert "load_matches_flight_per_job" in judged["failed_checks"]


def test_shared_flight_accepts_one_direct_gpu_restore_and_one_resident_reuse():
    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        _shared_events(gpu_consumers=("recovery-1",)),
    )

    assert judged["passed"] is True
    assert judged["evidence"]["direct_external_gpu_consumer_ids"] == [
        "recovery-1"
    ]
    assert judged["evidence"]["gpu_resident_reuse_consumer_ids"] == [
        "recovery-2"
    ]


def test_shared_flight_rejects_resident_reuse_finishing_before_gpu_restore():
    events = _shared_events(gpu_consumers=("recovery-1",))
    events[-1]["timestamp_ns"] = 45

    judged = _evaluate_shared_flight(
        _result(
            reference_cached_tokens=32,
            service_gate_evidence={"shared_flight": _shared_client_facts()},
        ),
        events,
    )

    assert judged["passed"] is False
    assert (
        "gpu_resident_reuse_consumers_finished_after_restore"
        in judged["failed_checks"]
    )


def test_shared_flight_rejects_stale_zero_snapshot_when_latest_state_leaks():
    events = _shared_events(latest_state=False)
    events.append(
        _event(
            "promotion_state_snapshot",
            trigger="request_finished",
            request_id="recovery-2",
            active_plans=1,
            key_flights=1,
            job_tokens=1,
            deferred_requests=0,
            reserved_refs=1,
            staging_blocks=1,
            timestamp_ns=60,
        )
    )
    service = {"shared_flight": _shared_client_facts()}
    # 旧实现把这个手写的 zero snapshot 当作证据；现在只能取最新 raw snapshot。
    service["shared_flight"]["final_state"] = {
        "active_plans": 0,
        "key_flights": 0,
        "job_tokens": 0,
        "deferred_requests": 0,
        "reserved_refs": 0,
        "staging_blocks": 0,
    }
    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service), events
    )

    assert judged["passed"] is False
    assert any("state" in check for check in judged["failed_checks"])


def test_shared_flight_rejects_client_request_id_mismatch():
    service = {"shared_flight": _shared_client_facts(response_ids=["wrong-id", "recovery-2"])}
    judged = _evaluate_shared_flight(
        _result(reference_cached_tokens=32, service_gate_evidence=service),
        _shared_events(),
    )

    assert judged["passed"] is False
    assert any("request" in check and "ident" in check for check in judged["failed_checks"])


def test_shared_flight_accepts_vllm_completion_request_id_wrapper():
    events = _shared_events()
    wrappers = {
        "recovery-1": "cmpl-recovery-1-0-deadbeef",
        "recovery-2": "cmpl-recovery-2-0-acde1234",
    }
    for event in events:
        request_id = event.get("request_id")
        if request_id in wrappers:
            event["request_id"] = wrappers[request_id]
        if event.get("event") == "promotion_flight_completed":
            event["consumer_request_ids"] = list(wrappers.values())
    judged = _evaluate_shared_flight(
        _result(service_gate_evidence=_shared_client_facts()),
        events,
    )

    assert judged["passed"] is True


def test_request_id_matcher_accepts_bounded_vllm_suffix_only():
    assert _request_id_matches(
        "cmpl-shared_recovery-0-0-867f18cf",
        "shared_recovery-0",
    )
    assert not _request_id_matches(
        "cmpl-shared_recovery-01-0-867f18cf",
        "shared_recovery-0",
    )
    assert not _request_id_matches(
        "cmpl-shared_recovery-0-1-867f18cf",
        "shared_recovery-0",
    )
    assert not _request_id_matches(
        "cmpl-shared_recovery-0-0-867f18cf00",
        "shared_recovery-0",
    )
    assert not _request_id_matches(
        "cmpl-shared_recovery-0-arbitrary",
        "shared_recovery-0",
    )
    assert not _request_id_matches(
        "prefix-cmpl-shared_recovery-0-0-867f18cf",
        "shared_recovery-0",
    )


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
        lambda *_args: _unsupported("shared-flight", "missing service evidence"),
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
