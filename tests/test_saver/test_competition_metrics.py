import json

import pytest
from argparse import Namespace
from pathlib import Path

from experiments.run_competition_metrics import (
    _build_capacity_command,
    _build_recompute_calibration_command,
    _build_vllm_bench_command,
    _capacity_reuse_source,
    _cleanup_point_ssd,
    _derive_recompute_profile,
    _ensure_point_disk_budget,
    _read_capacity_recovery_coverage,
    _server_args,
    _saver_physical_reuse_evidence,
    _validate_gate,
)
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
    assert sum(value == 13 for value, _ in calls) == 3
    assert len(calls) < 16


def test_integer_boundary_backs_off_when_edge_is_not_repeatable():
    attempts = {}

    def probe(value, attempt):
        attempts[value] = attempts.get(value, 0) + 1
        if value > 13:
            return False, "capacity"
        if value == 13 and attempts[value] > 1:
            return False, "unstable edge"
        return True, ""

    result = search_integer_boundary(
        probe, start=1, maximum=32, resolution=1, confirmations=3
    )

    assert result.max_passing == 12
    assert result.first_failing == 13
    assert result.confirmed is True
    assert attempts[13] == 2
    assert attempts[12] == 3


def test_one_confirmation_does_not_repeat_passing_exploration_point():
    calls = []

    def probe(value, attempt):
        calls.append((value, attempt))
        return True, ""

    result = search_integer_boundary(
        probe, start=8, maximum=8, confirmations=1
    )

    assert result.confirmed is True
    assert result.max_passing == 8
    assert calls == [(8, 1)]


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


def test_sustainable_rate_backs_off_from_unstable_edge():
    attempts = {}

    def probe(value, attempt):
        attempts[value] = attempts.get(value, 0) + 1
        if value > 5.0:
            return False, "SLO"
        if value == 5.0 and attempts[value] > 1:
            return False, "unstable edge"
        return True, ""

    result = search_sustainable_rate(
        probe,
        start_rps=1.0,
        max_rps=8.0,
        relative_precision=0.25,
        confirmations=2,
    )

    assert result.confirmed is True
    assert result.max_passing is not None
    assert result.max_passing < 5.0
    assert result.first_failing == 5.0
    assert attempts[5.0] == 2


def test_one_rate_confirmation_does_not_repeat_passing_exploration_point():
    calls = []

    def probe(value, attempt):
        calls.append((value, attempt))
        return True, ""

    result = search_sustainable_rate(
        probe,
        start_rps=1.0,
        max_rps=1.0,
        confirmations=1,
    )

    assert result.confirmed is True
    assert result.max_passing == 1.0
    assert calls == [(1.0, 1)]


def test_relative_improvement_is_null_without_paired_baseline():
    assert relative_improvement(12.0, 10.0) == pytest.approx(0.2)
    assert relative_improvement(12.0, 0.0) is None
    assert relative_improvement(None, 10.0) is None


def test_saver_goodput_accepts_physical_cpu_reuse_without_ssd_roundtrip():
    evidence = _saver_physical_reuse_evidence(
        {
            "save_count": 40,
            "external_hit_tokens": 2048,
            "demote_count": 0,
            "promote_count": 0,
        }
    )

    assert evidence["passed"] is True
    assert evidence["reuse_tier"] == "cpu"
    assert evidence["ssd_roundtrip_exercised"] is False


def test_saver_goodput_classifies_complete_ssd_roundtrip():
    evidence = _saver_physical_reuse_evidence(
        {
            "save_count": 40,
            "external_hit_tokens": 2048,
            "demote_count": 20,
            "promote_count": 4,
        }
    )

    assert evidence["passed"] is True
    assert evidence["reuse_tier"] == "ssd"
    assert evidence["ssd_roundtrip_exercised"] is True


def test_saver_goodput_accepts_restart_reuse_without_same_run_save():
    evidence = _saver_physical_reuse_evidence(
        {
            "save_count": 0,
            "external_hit_tokens": 2048,
            "demote_count": 0,
            "promote_count": 4,
        }
    )

    assert evidence["passed"] is True
    assert evidence["reuse_tier"] == "ssd"
    assert evidence["ssd_roundtrip_exercised"] is False


@pytest.mark.parametrize(
    "saver",
    [
        {"save_count": 0, "external_hit_tokens": 2048, "promote_count": 0},
        {"save_count": 40, "external_hit_tokens": 0},
    ],
)
def test_saver_goodput_rejects_metadata_only_or_unproduced_hits(saver):
    evidence = _saver_physical_reuse_evidence(saver)

    assert evidence["passed"] is False
    assert evidence["reuse_tier"] is None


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


def test_vllm_command_injects_measured_recompute_profile_only_for_saver(tmp_path):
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
        _saver_recompute_profile={
            "saver_recompute_cost_us": 123_000.0,
            "saver_recompute_tokens": 2048,
            "saver_recompute_source": "qualified_gate_cold_ttft",
        },
    )

    saver = _build_vllm_bench_command(
        args,
        mode="saver-offload",
        offered_rps=2.0,
        attempt=1,
        port=19000,
        run_dir=Path(tmp_path),
        vllm_cli="vllm",
    )
    native = _build_vllm_bench_command(
        args,
        mode="native",
        offered_rps=2.0,
        attempt=1,
        port=19001,
        run_dir=Path(tmp_path),
        vllm_cli="vllm",
    )

    body = json.loads(saver[saver.index("--extra-body") + 1])
    assert body["kv_transfer_params"]["saver_recompute_cost_us"] == 123_000.0
    assert "--extra-body" not in native


def test_recompute_calibration_command_is_same_context_sequential_native(tmp_path):
    args = Namespace(
        served_model_name="model",
        model_path="/model",
        context_len=4096,
        suffix_len=128,
        output_len=32,
        recompute_calibration_samples=5,
        recompute_calibration_rps=0.5,
        seed=42,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
    )

    command = _build_recompute_calibration_command(
        args, port=19000, run_dir=tmp_path, vllm_cli="vllm"
    )

    assert command[command.index("--prefix-repetition-prefix-len") + 1] == "3968"
    assert command[command.index("--prefix-repetition-suffix-len") + 1] == "128"
    assert command[command.index("--num-prompts") + 1] == "5"
    assert command[command.index("--num-warmups") + 1] == "0"
    assert command[command.index("--max-concurrency") + 1] == "1"
    assert command[command.index("--request-rate") + 1] == "0.5"
    assert command[command.index("--prefix-repetition-output-len") + 1] == "1"
    assert "--extra-body" not in command


def test_recompute_profile_uses_native_same_context_median():
    profile, evidence = _derive_recompute_profile(
        {
            "completed": 5,
            "failed": 0,
            "input_lens": [4096, 4096, 4097, 4096, 4096],
            "ttfts": [0.4, 0.5, 0.45, 0.55, 0.6],
        },
        target_tokens=3968,
        expected_samples=5,
    )

    assert profile["saver_recompute_tokens"] == 4096
    assert profile["saver_recompute_source"] == "native_no_apc_same_context_median"
    assert profile["saver_recompute_cost_us"] == pytest.approx(500_000.0)
    assert evidence["sample_count"] == 5


def test_recompute_profile_rejects_short_gate_like_prompts():
    with pytest.raises(RuntimeError, match="shorter than the reusable prefix"):
        _derive_recompute_profile(
            {
                "completed": 3,
                "failed": 0,
                "input_lens": [139, 139, 139],
                "ttfts": [0.1, 0.1, 0.1],
            },
            target_tokens=3968,
            expected_samples=3,
        )


def test_point_ssd_cleanup_preserves_marker_and_structured_results(tmp_path):
    ssd = tmp_path / "ssd" / "namespace"
    ssd.mkdir(parents=True)
    (ssd / "payload.bin").write_bytes(b"payload")
    runtime_ssd = tmp_path / "server-runtime" / "run-1" / "ssd" / "namespace"
    runtime_ssd.mkdir(parents=True)
    (runtime_ssd / "payload.bin").write_bytes(b"payload")
    result = tmp_path / "point_result.json"
    result.write_text("{}", encoding="utf-8")

    _cleanup_point_ssd(tmp_path, retain=False)

    assert not (tmp_path / "ssd").exists()
    assert not (tmp_path / "server-runtime" / "run-1" / "ssd").exists()
    assert result.is_file()
    marker = json.loads((tmp_path / "ssd_payload_cleanup.json").read_text())
    assert marker["removed"] is True
    assert marker["retained"] is False
    assert len(marker["paths"]) == 2


def test_point_disk_budget_fails_before_configured_ssd_can_fill_disk(
    tmp_path, monkeypatch
):
    usage = Namespace(total=100, used=90, free=10)
    monkeypatch.setattr(
        "experiments.run_competition_metrics.shutil.disk_usage",
        lambda _path: usage,
    )

    with pytest.raises(OSError, match="configured SSD capacity"):
        _ensure_point_disk_budget(tmp_path, 1.0)


def _competition_args(**overrides):
    values = {
        "config": "configs/benchmark.yaml",
        "model": "Qwen/Qwen3-4B",
        "model_path": "/models/qwen",
        "served_model_name": "qwen3-4b",
        "context_len": 2048,
        "output_len": 32,
        "context_margin": 256,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.4,
        "max_num_seqs": 16,
        "cpu_gb": 1.0,
        "ssd_gb": 4.0,
        "saver_persistence_mode": "run",
        "mlt_mode": "auto",
        "native_cpu_ops": "auto",
        "mlt_staging_pool_mb": 64.0,
        "saver_store_admission_mode": "adaptive",
        "saver_store_probation_tokens": 384,
        "saver_backing_max_active_requests": 0,
        "saver_backing_max_inflight_jobs": 1,
        "promotion_max_owners": 2,
        "promotion_reserve_ratio": 1.0,
        "seed": 42,
        "kv_cache_dtype": None,
        "wsl": False,
    }
    values.update(overrides)
    return Namespace(**values)


def test_capacity_command_uses_run_scoped_ssd_by_default(tmp_path):
    args = _competition_args()

    command = _build_capacity_command(
        args, "saver-offload", fillers=8, run_dir=tmp_path, port=19000
    )

    assert "--saver-ssd-root" not in command
    assert command[command.index("--runtime-parent") + 1] == str(
        tmp_path / "server-runtime"
    )
    assert command[command.index("--capacity-fillers") + 1] == "8"
    assert command[command.index("--saver-store-admission-mode") + 1] == "adaptive"
    assert command[command.index("--saver-store-probation-tokens") + 1] == "384"


def test_throughput_server_uses_run_scoped_ssd_by_default(tmp_path):
    args = _competition_args()

    server = _server_args(args, "saver-offload", tmp_path, 19000)

    assert server.saver_ssd_root is None
    assert server.runtime_parent == str(tmp_path / "server-runtime")
    assert server.saver_store_admission_mode == "adaptive"
    assert server.saver_store_probation_tokens == 384


def test_throughput_server_can_request_strict_restart_persistence(tmp_path):
    args = _competition_args(saver_persistence_mode="restart")

    server = _server_args(args, "saver-offload", tmp_path, 19000)

    assert server.saver_ssd_root == str(tmp_path / "ssd")


def test_capacity_command_scopes_restart_ssd_payload_to_point(tmp_path):
    args = _competition_args(saver_persistence_mode="restart")

    command = _build_capacity_command(
        args, "saver-offload", fillers=8, run_dir=tmp_path, port=19000
    )

    assert command[command.index("--saver-ssd-root") + 1] == str(tmp_path / "ssd")
    assert command[command.index("--capacity-fillers") + 1] == "8"


def test_capacity_reuse_is_monotonic_across_gpu_and_external_tiers():
    assert _capacity_reuse_source(recovery_cached=128, external=0) == "gpu-apc"
    assert _capacity_reuse_source(recovery_cached=0, external=128) == "external"
    assert _capacity_reuse_source(recovery_cached=128, external=128) == "external"
    assert _capacity_reuse_source(recovery_cached=0, external=0) is None


def test_capacity_coverage_uses_every_recovery_request(tmp_path):
    samples = [
        {"metric_role": "cold", "prompt_tokens": 100, "cached_tokens": 0},
        {"metric_role": "recovery", "prompt_tokens": 100, "cached_tokens": 96},
        {"metric_role": "recovery", "prompt_tokens": 200, "cached_tokens": 180},
    ]
    (tmp_path / "request_samples.jsonl").write_text(
        "".join(json.dumps(sample) + "\n" for sample in samples), encoding="utf-8"
    )

    coverage = _read_capacity_recovery_coverage(tmp_path)

    assert coverage["request_count"] == 2
    assert coverage["cached_tokens"] == 276
    assert coverage["prompt_tokens"] == 300
    assert coverage["mean_fraction"] == pytest.approx(0.93)
    assert coverage["min_fraction"] == pytest.approx(0.90)


def _gate_payload(mode: str, *, api_tokens: int = 0) -> dict:
    payload = {
        "config": {
            "connector_mode": mode,
            "metrics_git_commit": "abc123",
            "metrics_git_dirty": False,
            "model": "Qwen/Qwen3-4B",
            "model_path": "/models/qwen",
            "served_model_name": "qwen3-4b",
            "workload": "prefix_reuse",
            "context_len": 2048,
            "output_len": 16,
            "gpu_util": 0.4,
            "lmcache_cpu_gb": 4.0,
        },
        "phase": {"num_errors": 0},
        "validation": {"exact_match": True},
        "metrics": {
            "cache_hit_valid": True,
            "cache_eligible_tokens": 2048,
            "cache_hit_metric_source": "api_cached_tokens",
            "cache_hit_tokens": api_tokens,
            "api_cache_hit_tokens": api_tokens,
            "avg_ttft_cold_ms": 100.0,
            "avg_ttft_warm_ms": 50.0,
        },
        "saver": {
            "ssd_phase_latency_us": {
                "ssd_load_complete": {"read_us": {"mean": 42.0}}
            },
            "ssd_durability_counts": {"restart": 1},
        },
    }
    return payload


def test_native_gate_rejects_implicit_apc_hit(tmp_path):
    path = tmp_path / "native.json"
    path.write_text(json.dumps(_gate_payload("native", api_tokens=128)))

    with pytest.raises(RuntimeError, match="unexpectedly exercised APC"):
        _validate_gate("native", path)


def test_gate_preserves_mode_specific_qualification_config(tmp_path):
    path = tmp_path / "native.json"
    path.write_text(json.dumps(_gate_payload("native")))

    gate = _validate_gate("native", path)

    assert gate["model_identity"]["model"] == "Qwen/Qwen3-4B"
    assert gate["qualification_config"]["lmcache_cpu_gb"] == 4.0
    load_phase = gate["access_latency"]["ssd_phase_latency_us"]
    assert load_phase["ssd_load_complete"]["read_us"]["mean"] == 42.0
    assert gate["access_latency"]["ssd_durability_counts"] == {"restart": 1}
