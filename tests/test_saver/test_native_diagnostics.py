from __future__ import annotations

from src.runtime.native_diagnostics import (
    GPU_APC_HOOK_EVENTS,
    summarize_gpu_apc_hooks,
    summarize_request_performance,
)


def test_request_diagnostics_use_only_observed_rows_and_no_offered_rate() -> None:
    summary = summarize_request_performance(
        [
            {
                "success": True,
                "ttft_s": 0.01,
                "e2e_s": 0.10,
                "dispatch_lag_ms": 1.0,
            },
            {
                "success": True,
                "ttft_s": 0.03,
                "e2e_s": 0.20,
                "dispatch_lag_ms": 3.0,
            },
            {
                "success": False,
                "dispatch_lag_ms": 2.0,
            },
        ]
    )

    assert summary["schema_version"] == "saver.native-request-diagnostics.v1"
    assert summary["request_count"] == 3
    assert summary["successful_request_count"] == 2
    assert summary["ttft_s"]["mean"] == 0.02
    assert summary["ttft_s"]["p95"] == 0.03
    assert summary["dispatch_lag_ms"]["sample_count"] == 3
    assert "offered_rps" not in summary
    assert "slo" not in summary


def test_request_diagnostics_expose_incomplete_latency_rows() -> None:
    summary = summarize_request_performance(
        [{"success": True, "ttft_s": None, "e2e_s": 0.1, "dispatch_lag_ms": 0.0}]
    )

    assert summary["ttft_s"] == {
        "available": False,
        "valid": False,
        "sample_count": 0,
        "missing_or_invalid_count": 1,
        "mean": None,
        "p50": None,
        "p95": None,
        "p99": None,
        "max": None,
    }


def test_gpu_apc_diagnostics_are_isolated_from_the_result_envelope() -> None:
    summary = summarize_gpu_apc_hooks(
        {
            "event_counts": {"gpu_apc_access_completed": 2},
            "event_blocks": {"gpu_apc_access_completed": 8},
        }
    )

    assert set(summary["events"]) == set(GPU_APC_HOOK_EVENTS)
    assert summary["events"]["gpu_apc_access_completed"]["count"] == 2
    assert summary["events"]["gpu_apc_access_completed"]["blocks"] == 8
    assert summary["events"]["gpu_apc_victim_decision"]["count"] == 0
