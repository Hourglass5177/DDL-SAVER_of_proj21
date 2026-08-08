from argparse import Namespace
import json
from pathlib import Path

import pytest

from experiments.run_competition_metrics import _run_ab, build_native_command
from src.runtime.competition_metrics import (
    BoundaryResult,
    FROZEN_E2E_SLO_S,
    FROZEN_TTFT_SLO_S,
    build_competition_scorecard,
    evaluate_capacity_point,
    evaluate_slo,
    fixed_point_summary,
    search_integer_boundary,
    search_sustainable_rate,
)


def test_integer_and_rate_boundaries_confirm_last_pass() -> None:
    integer = search_integer_boundary(
        lambda value, attempt: (value <= 13, f"attempt-{attempt}"),
        start=2,
        maximum=20,
        confirmations=2,
    )
    assert integer.confirmed
    assert integer.max_passing == 13
    assert integer.first_failing == 14
    assert [record.attempt for record in integer.records if record.value == 13] == [1, 2]

    rate = search_sustainable_rate(
        lambda value, _attempt: (value <= 5.0, ""),
        start_rps=1.0,
        max_rps=10.0,
        relative_precision=0.05,
        confirmations=2,
    )
    assert rate.confirmed
    assert rate.max_passing == pytest.approx(5.0)
    assert rate.first_failing > rate.max_passing


def test_slo_goodput_uses_successful_requests_within_both_latency_limits() -> None:
    result = {
        "requests": {"duration_s": 2.0, "failed": 0, "total_token_throughput": 99.0},
        "output_comparison": {"all_match": True},
    }
    rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.5},
        {"success": True, "ttft_s": 0.2, "e2e_s": 0.7},
    ]
    assessment = evaluate_slo(
        result,
        rows,
        offered_rps=1.0,
        ttft_p95_s=0.3,
        e2e_p95_s=1.0,
    )
    assert assessment["passed"]
    assert assessment["request_goodput"] == 1.0

    rows[1]["ttft_s"] = 0.4
    assessment = evaluate_slo(
        result,
        rows,
        offered_rps=1.0,
        ttft_p95_s=0.3,
        e2e_p95_s=1.0,
    )
    assert not assessment["passed"]
    assert "ttft_p95" in assessment["failures"]


def test_scorecard_reports_native_ab_and_boundary_factors() -> None:
    def native(policy: str, request: float, tokens: float, reused: int, rate: float) -> dict:
        return {
            "requests": {
                "request_throughput": request,
                "total_token_throughput": tokens,
                "failed": 0,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": rate,
            },
            "request_performance": {
                "passed": True,
                "request_goodput": request,
            },
            "output_comparison": {"all_match": policy == "chain"},
        }

    fixed = fixed_point_summary(
        native("lru", 3.0, 100.0, 100, 0.5),
        native("chain", 3.3, 110.0, 140, 0.7),
    )
    capacity = {
        "lru": BoundaryResult(10, 11, True, ()),
        "chain": BoundaryResult(15, 16, True, ()),
    }
    throughput = {
        "lru": BoundaryResult(4.0, 4.5, True, ()),
        "chain": BoundaryResult(5.0, 5.5, True, ()),
    }
    scorecard = build_competition_scorecard(
        fixed_point=fixed,
        capacity=capacity,
        throughput=throughput,
    )
    assert fixed["continuous_reused_tokens"]["delta"] == 40
    assert fixed["passed"]
    assert scorecard["effective_context_extension_factor"] == 1.5
    assert scorecard["sustainable_rps_factor"] == 1.25


def test_fixed_summary_reports_frozen_slo_latency_dispatch_and_gpu_hooks() -> None:
    def native(policy: str, event_count: int) -> dict:
        return {
            "requests": {
                "duration_s": 2.0,
                "request_rate": 1.0,
                "request_throughput": 1.0,
                "total_token_throughput": 100.0,
                "failed": 0,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": 100,
                "continuous_reuse_rate": 0.7,
                "per_request": [
                    {
                        "gpu_local_prefix_tokens": 60 + event_count,
                        "external_tokens": 40 - event_count,
                    }
                ],
            },
            "output_comparison": {"all_match": policy == "chain"},
            "saver": {
                "event_counts": {"gpu_apc_victim_decision": event_count},
                "event_blocks": {"gpu_apc_victim_decision": event_count * 2},
                "latency_us": {
                    "gpu_apc_victim_decision": {"count": event_count, "mean": 3.0}
                },
                "gpu_apc_funnel": {
                    "gpu_apc_victim_decision": {
                        "totals": {"selected_blocks": event_count},
                        "reasons": {"chain": event_count},
                    }
                },
            },
        }

    lru_rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "dispatch_lag_ms": 1.0},
        {"success": True, "ttft_s": 0.2, "e2e_s": 0.3, "dispatch_lag_ms": 2.0},
    ]
    chain_rows = [
        {"success": True, "ttft_s": 0.2, "e2e_s": 0.3, "dispatch_lag_ms": 3.0},
        {"success": True, "ttft_s": 0.3, "e2e_s": 0.4, "dispatch_lag_ms": 4.0},
    ]

    summary = fixed_point_summary(
        native("lru", 1), native("chain", 3), lru_rows, chain_rows
    )

    assert summary["frozen_slo"] == {
        "ttft_s": FROZEN_TTFT_SLO_S,
        "e2e_s": FROZEN_E2E_SLO_S,
    }
    assert summary["request_goodput"]["lru"] == 1.0
    assert summary["ttft_s"]["mean"]["chain"] == pytest.approx(0.25)
    assert summary["dispatch_lag_ms"]["p99"]["chain"] == 4.0
    assert summary["gpu_local_prefix_tokens"]["delta"] == 2
    assert summary["external_prefix_tokens"]["delta"] == -2
    hook = summary["gpu_apc_hooks"]["gpu_apc_victim_decision"]
    assert hook["count"]["delta"] == 2
    assert hook["blocks"]["chain"] == 6
    assert hook["latency_us"]["lru"]["mean"] == 3.0
    assert hook["funnel"]["chain"]["totals"]["selected_blocks"] == 3


def test_capacity_point_requires_output_physical_goodput_and_chain_throughput() -> None:
    lru = {
        "requests": {
            "duration_s": 2.0,
            "request_rate": 1.0,
            "failed": 0,
            "total_token_throughput": 100.0,
        },
        "physical_prefix_reuse": {"valid": True, "continuous_reuse_rate": 0.60},
        "output_comparison": {"all_match": None},
    }
    rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "dispatch_lag_ms": 1.0},
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "dispatch_lag_ms": 1.0},
    ]
    chain = {
        **lru,
        "requests": {**lru["requests"], "total_token_throughput": 95.0},
        "output_comparison": {"all_match": True},
    }

    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
    )
    assert assessment["passed"]

    chain["requests"]["total_token_throughput"] = 94.9
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
    )
    assert assessment["checks"]["chain_token_throughput"] is False

    chain["requests"]["total_token_throughput"] = 95.0
    chain["saver"] = {"event_counts": {"promotion_fallback": 1}}
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
    )
    assert assessment["checks"]["data_plane_fallback_zero"] is False


def test_native_command_preserves_single_runner_and_same_resources() -> None:
    args = Namespace(
        model_path=Path("/models/qwen"),
        manifest=None,
        gpu_blocks=727,
        cpu_gb=1.0,
        ssd_gb=2.0,
        port=8000,
        native_arg=[],
    )
    command = build_native_command(
        args,
        policy="chain",
        trace=Path("trace/requests.jsonl"),
        output_dir=Path("out/chain"),
        request_rate=3.0,
        reference_result=Path("out/lru"),
    )
    assert command[1:3] == ["-m", "src.runtime.native_runner"]
    assert command[command.index("--policy") + 1] == "chain"
    assert command[command.index("--gpu-blocks") + 1] == "727"
    assert command[command.index("--reference-result") + 1] == "out/lru"


def test_ab_can_inherit_closed_lru_directory(tmp_path, monkeypatch) -> None:
    def native(policy: str, reused: int, throughput: float) -> dict:
        return {
            "requests": {
                "duration_s": 1.0,
                "request_rate": 1.0,
                "request_throughput": 1.0,
                "total_token_throughput": throughput,
                "failed": 0,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": reused / 200,
            },
            "output_comparison": {"all_match": policy == "chain"},
        }

    rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "dispatch_lag_ms": 1.0}
    ]
    lru_dir = tmp_path / "closed-lru"
    lru_dir.mkdir()
    (lru_dir / "result.json").write_text(
        json.dumps(native("lru", 100, 100.0)), encoding="utf-8"
    )
    (lru_dir / "requests.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )
    calls = []

    def fake_run_native(_args, **kwargs):
        calls.append(kwargs)
        return native("chain", 120, 101.0), rows

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native", fake_run_native
    )
    args = Namespace(
        output_dir=tmp_path / "ab",
        lru_dir=lru_dir,
        trace=Path("trace.jsonl"),
        request_rate=1.0,
    )

    report = _run_ab(args)

    assert report["inherited_lru"] is True
    assert report["fixed_point"]["passed"] is True
    assert len(calls) == 1
    assert calls[0]["policy"] == "chain"
    assert calls[0]["reference_result"] == lru_dir
