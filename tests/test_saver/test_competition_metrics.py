import pytest
from argparse import Namespace
from pathlib import Path

from experiments.run_competition_metrics import _build_vllm_bench_command
from src.runtime.competition_metrics import (
    relative_improvement,
    search_integer_boundary,
    search_sustainable_rate,
)


def test_integer_boundary_uses_exponential_then_binary_and_confirms_edge():
    calls = []

    def probe(value, attempt):
        calls.append((value, attempt))
        return value <= 13, ""

    result = search_integer_boundary(
        probe, start=1, maximum=64, resolution=1, confirmations=3
    )

    assert result.max_passing == 13
    assert result.first_failing == 14
    assert result.confirmed is True
    assert {1, 2, 4, 8, 16}.issubset({value for value, _ in calls})
    assert sum(value == 13 for value, _ in calls) >= 3
    assert len(calls) < 16


def test_sustainable_rate_requires_confirmed_slo_boundary():
    def probe(value, attempt):
        return value <= 5.0, "latency SLO" if value > 5.0 else ""

    result = search_sustainable_rate(
        probe,
        start_rps=1.0,
        max_rps=16.0,
        relative_precision=0.05,
        confirmations=2,
    )

    assert result.confirmed is True
    assert result.max_passing is not None
    assert 4.75 <= result.max_passing <= 5.0
    assert result.first_failing is not None
    assert result.first_failing > result.max_passing


def test_relative_improvement_is_null_without_paired_baseline():
    assert relative_improvement(12.0, 10.0) == pytest.approx(0.2)
    assert relative_improvement(12.0, 0.0) is None
    assert relative_improvement(None, 10.0) is None


def test_vllm_command_fixes_trace_arrivals_and_generation(tmp_path):
    args = Namespace(
        served_model_name="model",
        model_path="/model",
        num_prefixes=8,
        context_len=2048,
        suffix_len=128,
        output_len=32,
        num_prompts=64,
        num_warmups=4,
        max_concurrency=16,
        seed=42,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
    )

    command = _build_vllm_bench_command(
        args,
        mode="saver-offload",
        offered_rps=2.5,
        attempt=1,
        port=19000,
        run_dir=Path(tmp_path),
        vllm_cli="vllm",
    )

    assert command.count("--request-rate") == 1
    assert command[command.index("--request-rate") + 1] == "2.5"
    assert command[command.index("--burstiness") + 1] == "1.0"
    assert command[command.index("--temperature") + 1] == "0"
    assert "--ignore-eos" in command
    assert command[command.index("--metric-percentiles") + 1] == "50,95,99"
