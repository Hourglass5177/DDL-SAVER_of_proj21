from __future__ import annotations

import pytest

from src.runtime.adaptive_metrics import (
    build_native_external_kv_access_latency,
    select_physical_prefix_reuse,
)


def _latency_signature(request_id: str, per_block_us: float, positions: int) -> dict:
    sources = [
        {
            "key_id": f"{request_id}-{position}",
            "logical_position": position,
            "group_index": 0,
            "source": "cpu_primary",
        }
        for position in range(positions)
    ]
    return {
        "request_id": request_id,
        "block_tokens": 16,
        "key_sources": sources,
        "external_kv_access_latency_us": {
            "valid": True,
            "batch_latency_us": per_block_us * positions,
            "per_physical_key_block_latency_us": per_block_us,
            "physical_key_blocks": positions,
            "physical_key_tokens": positions * 16,
        },
    }


def test_scored_external_latency_filters_requests_and_reports_both_means() -> None:
    requests = [{"request_id": value} for value in ("warmup", "score-a", "score-b")]
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _latency_signature("warmup", 100.0, 4),
                _latency_signature("score-a", 10.0, 2),
                _latency_signature("score-b", 40.0, 1),
            ],
        }
    }

    metric = build_native_external_kv_access_latency(
        requests, saver, request_ids=("score-a", "score-b")
    )

    assert metric["valid"] is True
    assert metric["selected_request_count"] == 2
    assert metric["request_count"] == 2
    assert metric["batch_count"] == 2
    assert metric["physical_key_blocks"] == 3
    assert metric["sum_batch_latency_us"] == 60.0
    assert metric["physical_key_block_weighted_mean"] == 20.0
    assert metric["batch_arithmetic_mean"] == 30.0
    assert metric["headline_unit"] == "us_per_physical_key_block"


def test_scored_external_latency_rejects_invalid_selection_and_telemetry() -> None:
    requests = [{"request_id": "one"}]
    invalid_selection = build_native_external_kv_access_latency(
        requests,
        {"external_gpu_loads": {"valid": True, "completed_request_signatures": []}},
        request_ids=("missing",),
    )
    invalid_telemetry = build_native_external_kv_access_latency(
        requests,
        {
            "external_gpu_loads": {
                "valid": False,
                "invalid_reasons": ["corrupt"],
                "completed_request_signatures": [],
            }
        },
    )

    assert invalid_selection["invalid_reasons"] == ["selected_request_ids_invalid"]
    assert invalid_telemetry["invalid_reasons"] == ["corrupt"]


def test_scored_physical_prefix_is_exact_window_subset() -> None:
    metric = {
        "per_request": [
            {
                "request_id": "warmup",
                "valid": True,
                "invalid_reasons": [],
                "eligible_tokens": 100,
                "continuous_reused_tokens": 100,
                "ordinary_reused_tokens": 100,
            },
            {
                "request_id": "score-a",
                "valid": True,
                "invalid_reasons": [],
                "eligible_tokens": 64,
                "continuous_reused_tokens": 48,
                "ordinary_reused_tokens": 64,
            },
            {
                "request_id": "score-b",
                "valid": True,
                "invalid_reasons": [],
                "eligible_tokens": 32,
                "continuous_reused_tokens": 16,
                "ordinary_reused_tokens": 16,
            },
        ]
    }

    scored = select_physical_prefix_reuse(
        metric, ("score-a", "score-b"), window_id="score-steady"
    )

    assert scored["valid"] is True
    assert scored["request_count"] == 2
    assert scored["eligible_tokens"] == 96
    assert scored["continuous_reused_tokens"] == 64
    assert scored["continuous_reuse_rate"] == pytest.approx(2 / 3)


def test_scored_physical_prefix_fails_closed_on_missing_or_invalid_request() -> None:
    metric = {
        "per_request": [
            {
                "request_id": "score-a",
                "valid": False,
                "invalid_reasons": ["output_not_verified"],
                "eligible_tokens": None,
                "continuous_reused_tokens": None,
                "ordinary_reused_tokens": None,
            }
        ]
    }

    scored = select_physical_prefix_reuse(
        metric, ("score-a", "score-b"), window_id="score-steady"
    )

    assert scored["valid"] is False
    assert "selected_physical_requests_missing" in scored["invalid_reasons"]
    assert "score-a:output_not_verified" in scored["invalid_reasons"]
    assert scored["eligible_tokens"] is None
