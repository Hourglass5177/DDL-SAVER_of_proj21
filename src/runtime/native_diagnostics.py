"""Secondary diagnostics for one native benchmark run.

Headline benchmark metrics live in the native result and scenario scorecard.
This module deliberately contains no workload-specific SLO, offered-rate, or
capacity policy; it only summarizes measurements produced by the runner.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

GPU_APC_HOOK_EVENTS = (
    "gpu_apc_access_completed",
    "gpu_apc_admission_decision",
    "gpu_apc_victim_decision",
    "gpu_apc_victim_applied",
    "gpu_apc_native_victim_applied",
)


def _distribution(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    values: list[float] = []
    invalid = 0
    for row in rows:
        value = row.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            invalid += 1
            continue
        values.append(float(value))
    if not values:
        return {
            "available": False,
            "valid": invalid == 0,
            "sample_count": 0,
            "missing_or_invalid_count": invalid,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = max(0, math.ceil(fraction * len(ordered)) - 1)
        return ordered[index]

    return {
        "available": True,
        "valid": invalid == 0,
        "sample_count": len(values),
        "missing_or_invalid_count": invalid,
        "mean": sum(values) / len(values),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
    }


def summarize_request_performance(
    request_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize observed request latency without inventing an offered rate."""

    successful = [row for row in request_rows if row.get("success") is True]
    return {
        "schema_version": "saver.native-request-diagnostics.v1",
        "request_count": len(request_rows),
        "successful_request_count": len(successful),
        "failed_request_count": len(request_rows) - len(successful),
        "ttft_s": _distribution(successful, "ttft_s"),
        "e2e_s": _distribution(successful, "e2e_s"),
        "dispatch_lag_ms": _distribution(request_rows, "dispatch_lag_ms"),
    }


def summarize_gpu_apc_hooks(saver: Mapping[str, Any]) -> dict[str, Any]:
    """Select stable counters for the native GPU APC hook funnel."""

    counts = saver.get("event_counts")
    blocks = saver.get("event_blocks")
    latency = saver.get("latency_us")
    funnel = saver.get("gpu_apc_funnel")
    counts = counts if isinstance(counts, Mapping) else {}
    blocks = blocks if isinstance(blocks, Mapping) else {}
    latency = latency if isinstance(latency, Mapping) else {}
    funnel = funnel if isinstance(funnel, Mapping) else {}
    return {
        "schema_version": "saver.native-gpu-apc-diagnostics.v1",
        "events": {
            event: {
                "count": int(counts.get(event, 0) or 0),
                "blocks": int(blocks.get(event, 0) or 0),
                "latency_us": latency.get(event),
                "funnel": funnel.get(event, {"totals": {}, "reasons": {}}),
            }
            for event in GPU_APC_HOOK_EVENTS
        },
    }


__all__ = [
    "GPU_APC_HOOK_EVENTS",
    "summarize_gpu_apc_hooks",
    "summarize_request_performance",
]
