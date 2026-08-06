from argparse import Namespace
from pathlib import Path

import pytest

from experiments.run_competition_metrics import build_native_command
from src.runtime.competition_metrics import (
    BoundaryResult,
    build_competition_scorecard,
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
