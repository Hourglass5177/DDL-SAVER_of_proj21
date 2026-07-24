from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys

import pytest

from experiments.run_competition_metrics import (
    _analyze_trace_outputs,
    _abort_failed_formal_same_boundary_gate,
    _build_capacity_command,
    _build_recompute_calibration_command,
    _build_vllm_bench_command,
    _capacity_reuse_source,
    _cleanup_point_ssd,
    _derive_recompute_profile,
    _ensure_point_disk_budget,
    _exact_trace_replay_evidence,
    _parse_modes,
    _policy_attribution_evidence,
    _performance_claim_eligible_single_result,
    _prepare_trace,
    _qualified_commit_evidence,
    _read_capacity_recovery_coverage,
    _server_args,
    _saver_physical_reuse_evidence,
    _run_saver_policy_pair_connectivity,
    _same_boundary_correctness_gate,
    _system_overhead,
    _validate_gate,
    _validate_trace_contract,
    _vllm_cli_command,
    main,
)
from src.runtime.adaptive_trace import (
    FORMAL_MIXED_REQUEST_COUNT,
    FORMAL_V2_REQUEST_COUNT,
    FORMAL_V3_REQUEST_COUNT,
    build_manifest,
    generate_trace,
    load_trace,
)
from src.runtime.adaptive_metrics import (
    _apply_cross_mode_output_diagnostics,
    _build_reuse_ledger,
    _cross_mode_output_equivalence,
    _finalize_reuse_ledger,
    _pareto_relations,
    _policy_events_by_phase,
)
from src.runtime.competition_metrics import (
    build_competition_scorecard,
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


@pytest.mark.parametrize(
    "payload",
    [
        {"diagnostic_only": True, "performance_claim_eligible": False},
        {"diagnostic_only": True},
        {"performance_claim_eligible": False},
    ],
)
def test_formal_capacity_rejects_diagnostic_single_result(payload):
    assert _performance_claim_eligible_single_result(payload) is False


def test_formal_capacity_accepts_explicit_performance_result():
    assert _performance_claim_eligible_single_result(
        {"diagnostic_only": False, "performance_claim_eligible": True}
    ) is True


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


@pytest.mark.parametrize(
    ("actual", "dirty", "passed"),
    [
        ("qualified", False, True),
        ("other", False, False),
        ("qualified", True, False),
        ("", False, False),
    ],
)
def test_formal_points_bind_to_qualified_clean_commit(actual, dirty, passed):
    args = Namespace(
        diagnostic=False,
        connectivity_only=False,
        _qualified_git_commit="qualified",
    )

    evidence = _qualified_commit_evidence(
        args, git_commit=actual, git_dirty=dirty
    )

    assert evidence["passed"] is passed
    assert evidence["expected_commit"] == "qualified"


def test_formal_point_rejects_missing_qualification_binding():
    args = Namespace(
        diagnostic=False,
        connectivity_only=False,
        _qualified_git_commit=None,
    )

    evidence = _qualified_commit_evidence(
        args, git_commit="actual", git_dirty=False
    )

    assert evidence["passed"] is False
    assert "no qualified commit" in evidence["reason"]


def test_reuse_ledger_binds_only_real_aligned_apc_arrays():
    requests = [
        {
            "request_id": "r0",
            "expected_reuse_class": "cold",
        },
        {
            "request_id": "r1",
            "expected_reuse_class": "shared_prefix",
        },
    ]
    raw = {
        "input_lens": [128, 128],
        "errors": ["", ""],
        "cached_tokens": [0, 96],
    }

    ledger = _finalize_reuse_ledger(
        _build_reuse_ledger(raw, requests), "apc"
    )

    assert ledger["rows"][0]["eligible_tokens"] == 128
    assert ledger["rows"][1]["expected_reuse_class"] == "shared_prefix"
    assert ledger["rows"][1]["apc_api_cached_tokens"] == 96
    assert ledger["rows"][1]["physical_hit_tokens"] == 96
    aggregate = ledger["aggregate"]
    assert aggregate["eligible_tokens"] == 256
    assert aggregate["physical_hit_tokens"] == 96
    assert aggregate["physical_hit_rate"] == pytest.approx(0.375)
    assert aggregate["per_request_physical_attribution_available"] is True


def test_reuse_ledger_does_not_invent_missing_apc_or_external_request_ownership():
    requests = [
        {"request_id": "r0", "expected_reuse_class": "shared_prefix"},
        {"request_id": "r1", "expected_reuse_class": "shared_prefix"},
    ]
    base = _build_reuse_ledger(
        {"input_lens": [100, 100], "errors": ["", ""]}, requests
    )

    apc = _finalize_reuse_ledger(base, "apc")
    assert apc["aggregate"]["physical_hit_tokens_valid"] is False
    assert apc["aggregate"]["physical_hit_rate"] is None
    assert "cached_tokens" in apc["aggregate"][
        "physical_hit_tokens_unavailable_reason"
    ]

    saver = _finalize_reuse_ledger(
        base, "saver-offload", saver={"external_hit_tokens": 80}
    )
    assert saver["aggregate"]["physical_hit_tokens_valid"] is True
    assert saver["aggregate"]["physical_hit_rate"] == pytest.approx(0.4)
    assert saver["aggregate"]["per_request_physical_attribution_available"] is False
    assert all(row["physical_hit_tokens"] is None for row in saver["rows"])


def test_reuse_ledger_invalidates_incompatible_physical_denominator():
    base = _build_reuse_ledger(
        {"input_lens": [100], "errors": [""]},
        [{"request_id": "r0", "expected_reuse_class": "shared_prefix"}],
    )

    ledger = _finalize_reuse_ledger(
        base, "lmcache-cpu", lmcache={"available": True, "hit_tokens": 101}
    )

    assert ledger["aggregate"]["denominator_compatible"] is False
    assert ledger["aggregate"]["physical_hit_tokens_valid"] is False
    assert ledger["aggregate"]["physical_hit_tokens"] is None


def test_vllm_cpu_offload_mode_is_diagnostic_only():
    assert _parse_modes(
        "saver-offload,vllm-cpu-offload", diagnostic=True
    ) == ["saver-offload", "vllm-cpu-offload"]


def test_prepare_trace_infers_formal_request_count_from_manifest_bundle(
    tmp_path, monkeypatch
):
    trace_path = tmp_path / "requests.jsonl"
    trace_path.write_text("placeholder", encoding="utf-8")
    requests = [
        {
            "request_id": f"r{index}",
            "prompt_tokens": 2048,
            "prefix_tokens": 1920,
            "suffix_tokens": 128,
            "output_tokens": 32,
        }
        for index in range(480)
    ]
    monkeypatch.setattr(
        "experiments.run_competition_metrics.load_trace",
        lambda _path: (requests, {"trace_sha256": "a" * 64}),
    )
    args = Namespace(
        trace_path=str(trace_path),
        num_prompts=None,
        context_len=2048,
        suffix_len=128,
        output_len=32,
    )

    returned, _manifest = _prepare_trace(args, tmp_path / "out")

    assert returned == trace_path.resolve()
    assert args.num_prompts == 480


def test_prepare_trace_accepts_conservative_bpe_boundary_prefix(
    tmp_path, monkeypatch
):
    trace_path = tmp_path / "requests.jsonl"
    trace_path.write_text("placeholder", encoding="utf-8")
    requests = [
        {
            "request_id": "boundary",
            "prompt_tokens": 2048,
            "prefix_tokens": 1919,
            "suffix_tokens": 129,
            "output_tokens": 32,
        }
    ]
    monkeypatch.setattr(
        "experiments.run_competition_metrics.load_trace",
        lambda _path: (requests, {"trace_sha256": "a" * 64}),
    )
    args = Namespace(
        trace_path=str(trace_path),
        num_prompts=None,
        context_len=2048,
        suffix_len=128,
        output_len=32,
    )

    returned, _manifest = _prepare_trace(args, tmp_path / "out")

    assert returned == trace_path.resolve()
    assert args.num_prompts == 1


def test_exact_trace_replay_evidence_binds_schema_manifest_and_ids():
    trace = [
        {"request_id": "r0", "arrival_offset_ms": 0.0},
        {"request_id": "r1", "arrival_offset_ms": 500.0},
    ]
    manifest = {
        "trace_sha256": "a" * 64,
        "arrival_process": {"request_rate": 2.0},
    }
    offsets_sha = hashlib.sha256(b"[0.0,0.5]").hexdigest()
    raw = {
        "schema_version": "saver.exact-trace-replay.v1",
        "request_ids": ["r0", "r1"],
        "response_ids": ["r0", "r1"],
        "arrival_replay": {
            "trace_sha256": "a" * 64,
            "manifest_rate": 2.0,
            "offered_rate": 2.0,
            "scale": 1.0,
            "scaled_offsets_sha256": offsets_sha,
            "max_dispatch_lag_ms": 1.25,
        },
    }

    evidence = _exact_trace_replay_evidence(raw, manifest, trace)

    assert evidence["passed"] is True
    assert all(evidence["checks"].values())


@pytest.mark.parametrize(
    ("field", "value", "failed_check"),
    [
        ("schema_version", "vllm-benchmark-result", "schema"),
        ("response_ids", ["r1", "r0"], "response_ids"),
    ],
)
def test_exact_trace_replay_evidence_rejects_substituted_results(
    field, value, failed_check
):
    trace = [
        {"request_id": "r0", "arrival_offset_ms": 0.0},
        {"request_id": "r1", "arrival_offset_ms": 500.0},
    ]
    raw = {
        "schema_version": "saver.exact-trace-replay.v1",
        "request_ids": ["r0", "r1"],
        "response_ids": ["r0", "r1"],
        "arrival_replay": {
            "trace_sha256": "a" * 64,
            "manifest_rate": 2.0,
            "offered_rate": 2.0,
            "scale": 1.0,
            "scaled_offsets_sha256": hashlib.sha256(b"[0.0,0.5]").hexdigest(),
            "max_dispatch_lag_ms": 0.0,
        },
    }
    raw[field] = value

    evidence = _exact_trace_replay_evidence(
        raw,
        {
            "trace_sha256": "a" * 64,
            "arrival_process": {"request_rate": 2.0},
        },
        trace,
    )

    assert evidence["passed"] is False
    assert evidence["checks"][failed_check] is False


def test_exact_trace_replay_evidence_rejects_manifest_mismatch():
    evidence = _exact_trace_replay_evidence(
        {
            "schema_version": "saver.exact-trace-replay.v1",
            "request_ids": ["r0"],
            "response_ids": ["r0"],
            "arrival_replay": {
                "trace_sha256": "b" * 64,
                "manifest_rate": 2.0,
                "offered_rate": 2.0,
                "scale": 1.0,
                "scaled_offsets_sha256": hashlib.sha256(b"[0.0]").hexdigest(),
                "max_dispatch_lag_ms": 0.0,
            },
        },
        {
            "trace_sha256": "a" * 64,
            "arrival_process": {"request_rate": 2.0},
        },
        [{"request_id": "r0", "arrival_offset_ms": 0.0}],
    )

    assert evidence["passed"] is False
    assert evidence["checks"]["trace_sha256"] is False


def test_exact_trace_replay_evidence_rejects_forged_offsets_and_late_dispatch():
    trace = [{"request_id": "r0", "arrival_offset_ms": 0.0}]
    manifest = {
        "trace_sha256": "a" * 64,
        "arrival_process": {"request_rate": 2.0},
    }
    raw = {
        "schema_version": "saver.exact-trace-replay.v1",
        "request_ids": ["r0"],
        "response_ids": ["r0"],
        "arrival_replay": {
            "trace_sha256": "a" * 64,
            "manifest_rate": 2.0,
            "offered_rate": 2.0,
            "scale": 1.0,
            "scaled_offsets_sha256": "f" * 64,
            "max_dispatch_lag_ms": 251.0,
        },
    }

    evidence = _exact_trace_replay_evidence(
        raw,
        manifest,
        trace,
        expected_offered_rate=4.0,
        max_dispatch_lag_ms=250.0,
    )

    assert evidence["passed"] is False
    assert evidence["checks"]["arrival_rate_and_scale"] is False
    assert evidence["checks"]["scaled_offsets_sha256"] is False
    assert evidence["checks"]["dispatch_lag"] is False

    with pytest.raises(ValueError, match="diagnostic-only modes require --diagnostic"):
        _parse_modes("vllm-cpu-offload", diagnostic=False)


def test_formal_main_rejects_vllm_cpu_offload_before_trace_requirements(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(tmp_path / "result"),
            "--modes",
            "vllm-cpu-offload",
        ],
    )

    with pytest.raises(ValueError, match="diagnostic-only modes require --diagnostic"):
        main()


def test_formal_main_rejects_disable_chunked_prefill_before_trace_requirements(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(tmp_path / "result"),
            "--disable-chunked-prefill",
        ],
    )

    with pytest.raises(SystemExit, match="--disable-chunked-prefill is diagnostic-only"):
        main()


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--promotion-queue-hard-timeout-s", "0", "must be positive"),
        ("--promotion-queue-safety-factor", "0", "must be positive"),
        ("--promotion-max-waiters", "0", "must be positive"),
    ],
)
def test_main_rejects_nonpositive_promotion_queue_controls(
    monkeypatch, tmp_path, flag, value, message
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(tmp_path / "result"),
            "--diagnostic",
            "--modes",
            "native",
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit, match=message):
        main()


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
            "observed_window_tier_chain": {"ssd_to_gpu_completed_keys": 4},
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
            "observed_window_tier_chain": {"ssd_to_gpu_completed_keys": 4},
        }
    )

    assert evidence["passed"] is True
    assert evidence["reuse_tier"] == "ssd"
    assert evidence["ssd_roundtrip_exercised"] is False


def test_saver_goodput_does_not_infer_ssd_tier_from_unrelated_counts():
    evidence = _saver_physical_reuse_evidence(
        {
            "save_count": 40,
            "external_hit_tokens": 2048,
            "demote_count": 20,
            "promote_count": 4,
            "observed_window_tier_chain": {"ssd_to_gpu_completed_keys": 0},
        }
    )

    assert evidence["passed"] is True
    assert evidence["reuse_tier"] == "cpu_or_ssd_unattributed"
    assert evidence["ssd_roundtrip_exercised"] is True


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


def test_vllm_command_replays_one_custom_trace_without_shuffle(tmp_path):
    trace_path = tmp_path / "requests.jsonl"
    trace_path.write_text('{"prompt":"x","output_tokens":1}\n')
    (tmp_path / "manifest.json").write_text("{}")
    args = Namespace(
        served_model_name="model",
        model_path="/model",
        context_len=2048,
        suffix_len=128,
        output_len=32,
        num_prompts=1,
        num_warmups=0,
        max_concurrency=16,
        seed=42,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
        _trace_path=str(trace_path),
        _trace_manifest={"trace_sha256": "a" * 64},
    )

    command = _build_vllm_bench_command(
        args,
        mode="apc",
        offered_rps=2.0,
        attempt=1,
        port=19000,
        run_dir=tmp_path,
        vllm_cli="vllm",
    )

    assert command[1].endswith("experiments/replay_adaptive_trace.py")
    assert command[command.index("--trace-path") + 1] == str(trace_path)
    assert command[command.index("--manifest-path") + 1] == str(
        tmp_path / "manifest.json"
    )
    assert command[command.index("--output") + 1] == str(
        tmp_path / "vllm-result.json"
    )
    assert "--prefix-repetition-prefix-len" not in command


class _CharacterTokenizer:
    name_or_path = "test-character-tokenizer"
    vocab_size = 256

    def encode(self, text, *, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) for character in text]


def _formal_trace_contract_fixture():
    tokenizer = _CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=FORMAL_MIXED_REQUEST_COUNT,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=1.0,
        seed=42,
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario="mixed",
        request_rate=1.0,
        seed=42,
        generator_commit="abc123",
    )
    return [request.to_dict() for request in requests], manifest


def _formal_v2_trace_contract_fixture():
    tokenizer = _CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=FORMAL_V2_REQUEST_COUNT,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=1.0,
        seed=42,
        trace_version="v2",
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario="mixed",
        request_rate=1.0,
        seed=42,
        generator_commit="abc123",
        trace_version="v2",
    )
    return [request.to_dict() for request in requests], manifest


def _formal_v3_trace_contract_fixture():
    tokenizer = _CharacterTokenizer()
    requests = generate_trace(
        tokenizer,
        scenario="mixed",
        request_count=FORMAL_V3_REQUEST_COUNT,
        context_len=256,
        suffix_len=32,
        output_len=8,
        request_rate=1.0,
        seed=42,
        trace_version="v3",
    )
    manifest = build_manifest(
        requests,
        tokenizer=tokenizer,
        workload_scenario="mixed",
        request_rate=1.0,
        seed=42,
        generator_commit="abc123",
        trace_version="v3",
    )
    return [request.to_dict() for request in requests], manifest


def test_formal_mixed_runner_requires_verified_manifest_coverage():
    requests, manifest = _formal_trace_contract_fixture()
    args = Namespace(workload_scenario="mixed", diagnostic=False)

    _validate_trace_contract(args, requests, manifest)
    manifest["coverage"] = {"formal_mixed": True}
    with pytest.raises(RuntimeError, match="coverage"):
        _validate_trace_contract(args, requests, manifest)


def test_formal_v2_runner_requires_runtime_token_lcp_verification():
    requests, manifest = _formal_v2_trace_contract_fixture()
    args = Namespace(workload_scenario="mixed", diagnostic=False)

    with pytest.raises(RuntimeError, match="tokenizer-backed token-LCP"):
        _validate_trace_contract(args, requests, manifest)

    args._trace_token_lcp_verification = {"verified": True}
    _validate_trace_contract(args, requests, manifest)


def test_formal_v3_runner_requires_runtime_lcp_and_lineage_verification():
    requests, manifest = _formal_v3_trace_contract_fixture()
    args = Namespace(workload_scenario="mixed", diagnostic=False)

    with pytest.raises(RuntimeError, match="tokenizer-backed token-LCP"):
        _validate_trace_contract(args, requests, manifest)

    args._trace_token_lcp_verification = {
        "verified": True,
        "eligible_reuse_verified": True,
        "prefix_lineage_verified": True,
    }
    _validate_trace_contract(args, requests, manifest)

    rag_family = next(
        request["prefix_family"]
        for request in requests
        if request["scenario"] == "rag"
    )
    manifest["prefix_lineage"]["families"][rag_family]["shared_prefix_tokens"] = 0
    with pytest.raises(ValueError, match="lineage"):
        _validate_trace_contract(args, requests, manifest)


def test_formal_v3_loader_rejects_missing_state_machine_contract(tmp_path):
    requests, manifest = _formal_v3_trace_contract_fixture()
    payload = b"".join(
        (
            json.dumps(request, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for request in requests
    )
    trace_path = tmp_path / "requests.jsonl"
    manifest_path = tmp_path / "manifest.json"
    trace_path.write_bytes(payload)
    tampered = json.loads(json.dumps(manifest))
    tampered.pop("state_machine")
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="state[- ]machine"):
        load_trace(trace_path, manifest_path)


def test_formal_v3_runner_rejects_tampered_pressure_contract():
    requests, manifest = _formal_v3_trace_contract_fixture()
    manifest["pressure_contract"]["epochs"]["shift"]["pressure_class"] = (
        "tampered-pressure"
    )
    args = Namespace(
        workload_scenario="mixed",
        diagnostic=False,
        _trace_token_lcp_verification={
            "verified": True,
            "eligible_reuse_verified": True,
            "prefix_lineage_verified": True,
        },
    )

    with pytest.raises(RuntimeError, match="coverage|pressure contract"):
        _validate_trace_contract(args, requests, manifest)


def test_formal_mixed_runner_verifies_cataloged_prompt_prefixes():
    requests, manifest = _formal_trace_contract_fixture()
    shared_tail = next(
        request for request in requests if request["workload_role"] == "shared_tail"
    )
    shared_tail["prompt"] = "tampered shared-tail prompt"

    with pytest.raises(ValueError, match="does not begin with cataloged prefix"):
        _validate_trace_contract(
            Namespace(workload_scenario="mixed", diagnostic=False),
            requests,
            manifest,
        )

    requests, manifest = _formal_trace_contract_fixture()
    manifest.pop("prefix_catalog")
    with pytest.raises(ValueError, match="lacks a prefix catalog"):
        _validate_trace_contract(
            Namespace(workload_scenario="mixed", diagnostic=False),
            requests,
            manifest,
        )

    requests, manifest = _formal_trace_contract_fixture()
    manifest["prefix_catalog"] = []
    with pytest.raises(ValueError, match="prefix catalog must be a JSON object"):
        _validate_trace_contract(
            Namespace(workload_scenario="mixed", diagnostic=False),
            requests,
            manifest,
        )


def test_legacy_trace_without_workload_role_stays_diagnostic_only(tmp_path):
    requests, manifest = _formal_trace_contract_fixture()
    requests[0].pop("workload_role")
    payload = b"".join(
        (
            json.dumps(request, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for request in requests
    )
    trace_path = tmp_path / "requests.jsonl"
    manifest_path = tmp_path / "manifest.json"
    trace_path.write_bytes(payload)
    manifest["trace_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded, loaded_manifest = load_trace(trace_path, manifest_path)
    assert "workload_role" not in loaded[0]
    _validate_trace_contract(
        Namespace(workload_scenario="mixed", diagnostic=True),
        loaded,
        loaded_manifest,
    )
    with pytest.raises(ValueError, match="lacks required fields: workload_role"):
        _validate_trace_contract(
            Namespace(workload_scenario="mixed", diagnostic=False),
            loaded,
            loaded_manifest,
        )


def test_formal_mixed_runner_requires_prematerialized_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(tmp_path / "result"),
        ],
    )

    with pytest.raises(SystemExit, match="pre-materialized --trace-path"):
        main()


def _trace_result_fixture(outputs=("same", "same", "other", "other")):
    requests = [
        {
            "request_id": f"trace-{index:05d}",
            "scenario": "rag",
            "phase": ("cold_start", "learn", "shift", "adapt")[index],
            "prefix_group": "rag-a" if index < 2 else "rag-c",
            "expected_reuse_class": "cold" if index in {0, 2} else "shared_prefix",
            "validation_group": "g1" if index < 2 else "g2",
            "validation_role": (
                "first_observation" if index in {0, 2} else "repeat_observation"
            ),
            "prompt_tokens": 128,
            "output_tokens": 4,
        }
        for index in range(4)
    ]
    raw = {
        "input_lens": [128] * 4,
        "output_lens": [4] * 4,
        "ttfts": [0.1, 0.2, 0.3, 0.4],
        "itls": [[0.01, 0.01, 0.01]] * 4,
        "start_times": [1.0, 2.0, 3.0, 4.0],
        "generated_texts": list(outputs),
        "errors": [""] * 4,
    }
    return raw, requests


def test_trace_output_analysis_enforces_pairs_and_reports_phases():
    raw, requests = _trace_result_fixture()

    result = _analyze_trace_outputs(
        raw, requests, ttft_slo_ms=1000.0, e2e_slo_ms=2000.0
    )

    assert result["passed"] is True
    assert result["validation_pair_count"] == 2
    assert result["validation_mismatch_count"] == 0
    assert set(result["phase_summary"]) == {
        "cold_start",
        "learn",
        "shift",
        "adapt",
    }
    assert result["phase_summary"]["shift"]["ttft_ms"]["p95"] == 300.0


def test_trace_output_analysis_reports_v3_scenario_state_summary():
    raw, requests = _trace_result_fixture()
    for request in requests:
        request.update(
            {
                "state_id": f"rag:{request['phase']}:state",
                "scenario_mechanism": "hot_document_migration",
                "mechanism_role": f"probe:{request['phase']}",
                "prefix_family": "rag-corpus-a",
                "reuse_intent": "recall_probe",
                "eligible_reuse_tokens": 64,
                "reuse_source_request_id": "trace-00000",
                "reuse_lcp_token_ids_sha256": "a" * 64,
            }
        )

    result = _analyze_trace_outputs(
        raw, requests, ttft_slo_ms=1000.0, e2e_slo_ms=2000.0
    )

    key = "rag|rag:shift:state|recall_probe"
    assert result["scenario_state_summary"][key]["request_count"] == 1
    assert result["reuse_ledger"]["aggregate"][
        "logical_reuse_eligible_tokens"
    ] == 256


def test_trace_output_analysis_reports_cross_boundary_digest_mismatch():
    raw, requests = _trace_result_fixture(outputs=("same", "wrong", "other", "other"))

    result = _analyze_trace_outputs(
        raw, requests, ttft_slo_ms=1000.0, e2e_slo_ms=2000.0
    )

    assert result["passed"] is True
    assert result["integrity_passed"] is True
    assert result["validation_mismatch_request_ids"] == ["trace-00001"]
    diagnostic = result["numerical_path_diagnostic"]
    assert diagnostic["available"] is True
    assert diagnostic["mismatch_request_ids"] == ["trace-00001"]
    assert diagnostic["strict_output_match"] is False
    assert diagnostic["classification"] == "observed"


def test_trace_output_analysis_rejects_token_length_drift():
    raw, requests = _trace_result_fixture()
    raw["input_lens"][1] = 127
    raw["output_lens"][2] = 3

    result = _analyze_trace_outputs(
        raw, requests, ttft_slo_ms=1000.0, e2e_slo_ms=2000.0
    )

    assert result["passed"] is False
    assert result["integrity_passed"] is False
    assert result["input_length_mismatch_request_ids"] == ["trace-00001"]
    assert result["output_length_mismatch_request_ids"] == ["trace-00002"]


@pytest.mark.parametrize(
    ("same_boundary_correctness", "passed", "expected_reason"),
    [
        ({"available": True, "passed": True}, True, ""),
        (
            {"available": False, "passed": None},
            False,
            "same-boundary payload correctness evidence is unavailable",
        ),
        (
            {"available": 1, "passed": True},
            False,
            "same-boundary payload correctness evidence is unavailable",
        ),
        (
            {"available": True, "passed": False},
            False,
            "same-boundary payload correctness check failed",
        ),
        (
            {"available": True, "passed": 1},
            False,
            "same-boundary payload correctness check failed",
        ),
        (
            None,
            False,
            "same-boundary payload correctness evidence must be a dict",
        ),
    ],
)
def test_formal_same_boundary_correctness_gate_fails_closed(
    same_boundary_correctness,
    passed,
    expected_reason,
):
    evidence = _same_boundary_correctness_gate(
        same_boundary_correctness,
        required=True,
    )

    assert evidence["required"] is True
    assert evidence["passed"] is passed
    assert evidence["reason"] == expected_reason
    assert evidence["same_boundary_correctness"] is same_boundary_correctness


def test_connectivity_same_boundary_correctness_gate_allows_unavailable_evidence():
    same_boundary_correctness = {"available": False, "passed": None}

    evidence = _same_boundary_correctness_gate(
        same_boundary_correctness,
        required=False,
    )

    assert evidence == {
        "required": False,
        "same_boundary_correctness": same_boundary_correctness,
        "passed": True,
        "reason": (
            "same-boundary payload correctness is not required for "
            "connectivity-only or diagnostic point"
        ),
    }


def test_required_same_boundary_failure_aborts_throughput_search():
    with pytest.raises(
        RuntimeError,
        match="required same-boundary payload correctness gate: unavailable",
    ):
        _abort_failed_formal_same_boundary_gate(
            {"required": True, "passed": False, "reason": "unavailable"},
            required=True,
        )


@pytest.mark.parametrize(
    ("gate", "required"),
    [
        ({"required": True, "passed": True, "reason": ""}, True),
        ({"required": False, "passed": False, "reason": "diagnostic"}, False),
    ],
)
def test_passing_or_nonformal_same_boundary_gate_does_not_abort_throughput_search(
    gate,
    required,
):
    _abort_failed_formal_same_boundary_gate(gate, required=required)


@pytest.mark.parametrize(
    ("gate", "expected_reason"),
    [
        (None, "same-boundary correctness gate is missing from the point"),
        (
            {"required": False, "passed": True, "reason": ""},
            "formal point did not mark same-boundary correctness as required",
        ),
    ],
)
def test_formal_throughput_aborts_when_same_boundary_gate_is_missing_or_nonrequired(
    gate,
    expected_reason,
):
    with pytest.raises(RuntimeError, match=expected_reason):
        _abort_failed_formal_same_boundary_gate(gate, required=True)


def test_system_overhead_preserves_n_a_for_non_saver_movement():
    result = _system_overhead(
        {
            "valid": True,
            "cpu_core_seconds": 4.0,
            "process_read_delta_bytes": 200,
            "process_write_delta_bytes": 100,
        },
        {},
        4,
    )

    assert result["cpu_core_seconds_per_request"] == 1.0
    assert result["process_read_bytes_per_request"] == 50.0
    assert result["physical_movement_bytes"] is None
    assert result["movement_amplification_per_restore_byte"] is None


def test_system_overhead_reports_saver_movement_amplification():
    result = _system_overhead(
        {"valid": True, "cpu_core_seconds": 2.0},
        {
            "save_bytes": 100,
            "load_bytes": 50,
            "demote_bytes": 80,
            "promote_bytes": 40,
        },
        2,
    )

    assert result["physical_movement_bytes"] == 270
    assert result["physical_movement_bytes_per_request"] == 135
    assert result["movement_amplification_per_restore_byte"] == 5.4


def test_system_overhead_preserves_n_a_when_resource_sample_is_invalid():
    result = _system_overhead(
        {
            "valid": False,
            "invalid_reasons": ["GPU attribution unavailable"],
            "cpu_core_seconds": 0,
            "process_read_delta_bytes": 0,
        },
        {},
        4,
    )

    assert result["cpu_core_seconds_per_request"] is None
    assert result["process_read_bytes_per_request"] is None
    assert result["resource_unavailable_reasons"] == [
        "GPU attribution unavailable"
    ]


def _scorecard_point(mode, *, rate, hit_tokens, eligible_tokens=1000):
    tier_latency = {}
    if mode == "saver-offload":
        tier_latency = {
            event: {
                "count": 2,
                "mean": mean,
                "p50": mean,
                "p95": mean * 1.2,
                "p99": mean * 1.3,
            }
            for event, mean in (
                ("gpu_to_cpu_complete", 100.0),
                ("ssd_store_complete", 200.0),
                ("ssd_load_complete", 300.0),
                ("cpu_to_gpu_complete", 400.0),
            )
        }
    return {
        "passed": True,
        "offered_rps": rate,
        "trace": {
            "latency": {
                "ttft_ms": {"count": 10, "mean": 120.0, "p50": 100.0, "p95": 180.0, "p99": 190.0},
                "e2e_ms": {"count": 10, "mean": 180.0, "p50": 160.0, "p95": 240.0, "p99": 250.0},
            },
            "reuse_ledger": {
                "aggregate": {
                    "eligible_tokens": eligible_tokens,
                    "physical_hit_tokens": hit_tokens,
                    "physical_hit_rate": hit_tokens / eligible_tokens,
                    "physical_hit_source": {
                        "saver-offload": "saver_run_scoped_external_hit_tokens",
                        "lmcache-cpu": "lmcache_run_scoped_physical_hit_tokens",
                        "apc": "vllm_detailed_cached_tokens_array",
                        "native": "vllm_detailed_cached_tokens_array_native_no_apc",
                    }[mode],
                    "physical_hit_tokens_valid": True,
                    "per_request_physical_attribution_available": mode in {"apc", "native"},
                    "denominator_compatible": True,
                }
            },
        },
        "saver": {"tier_latency_us": tier_latency},
        "resource": {
            "valid": True,
            "cpu_pct_normalized": 0.5,
            "cpu_rss_delta_mb": 100.0,
            "gpu_mem_delta_mb": 20.0,
            "sampler_duty_fraction": 0.01,
            "startup_s": 2.0,
        },
        "system_overhead": {
            "cpu_core_seconds_per_request": 0.2,
            "process_read_bytes_per_request": 10.0,
            "process_write_bytes_per_request": 20.0,
            "physical_movement_bytes_per_request": (
                100.0 if mode == "saver-offload" else None
            ),
        },
    }


def _scorecard_report():
    modes = ["saver-offload", "lmcache-cpu", "apc", "native"]
    goodput = {
        "saver-offload": 4.0,
        "lmcache-cpu": 3.0,
        "apc": 2.5,
        "native": 2.0,
    }
    hit_tokens = {
        "saver-offload": 600,
        "lmcache-cpu": 500,
        "apc": 400,
        "native": 0,
    }
    return {
        "gates": {},
        "throughput": {
            "modes": {
                mode: {
                    "max_sustainable_rps": goodput[mode],
                    "request_goodput_rps": goodput[mode],
                    "evidence_valid": True,
                }
                for mode in modes
            },
            "points": {
                mode: [
                    _scorecard_point(
                        mode, rate=goodput[mode], hit_tokens=hit_tokens[mode]
                    )
                ]
                for mode in modes
            },
        },
        "effective_context": {
            "modes": {
                "saver-offload": {
                    "boundary_censored": False,
                    "effective_context_tokens": 20000,
                    "effective_context_tokens_lower_bound": 20000,
                    "context_extension_factor": 2.0,
                    "semantic_scope": "reusable_completed-prefix_kv_working_set",
                },
                "lmcache-cpu": {
                    "boundary_censored": False,
                    "effective_context_tokens": 15000,
                    "effective_context_tokens_lower_bound": 15000,
                    "context_extension_factor": 1.5,
                    "semantic_scope": "reusable_completed-prefix_kv_working_set",
                },
                "apc": {
                    "boundary_censored": False,
                    "effective_context_tokens": 10000,
                    "effective_context_tokens_lower_bound": 10000,
                    "context_extension_factor": 1.0,
                    "semantic_scope": "reusable_completed-prefix_kv_working_set",
                },
            },
            "unavailable": {"native": "native mode has no KV reuse capacity"},
        },
    }


def test_scorecard_directly_reports_four_metrics_for_all_baselines():
    scorecard = build_competition_scorecard(
        _scorecard_report(),
        modes=["saver-offload"],
        throughput_baseline="native",
        capacity_baseline="apc",
    )

    assert scorecard["mode_order"] == [
        "saver-offload",
        "lmcache-cpu",
        "apc",
        "native",
    ]
    saver = scorecard["modes"]["saver-offload"]
    assert saver["kv_cache_hit_rate"]["value"] == pytest.approx(0.6)
    assert saver["average_access_latency"]["value"] == 120.0
    assert saver["effective_context_extension_factor"]["value"] == 2.0
    assert saver["throughput_improvement"]["value"] == pytest.approx(100.0)
    assert saver["system_overhead"]["valid"] is True
    migration = saver["average_access_latency"]["details"]["migration_latency"]
    assert migration["gpu_to_cpu"]["value"] == 100.0
    assert migration["cpu_to_ssd"]["value"] == 200.0
    assert migration["ssd_to_cpu"]["value"] == 300.0
    assert migration["cpu_to_gpu"]["value"] == 400.0

    native = scorecard["modes"]["native"]
    assert native["kv_cache_hit_rate"]["value"] == 0.0
    assert native["throughput_improvement"]["value"] == 0.0
    assert native["effective_context_extension_factor"]["valid"] is False
    assert native["effective_context_extension_factor"]["value"] is None
    assert native["effective_context_extension_factor"]["unavailable_reason"]


def test_scorecard_preserves_n_a_for_missing_or_inconsistent_evidence():
    report = {
        "gates": {
            "apc": {
                "kv_cache_hit": {
                    "rate": 0.9,
                    "tokens": 20,
                    "eligible_tokens": 100,
                    "source": "api_cached_tokens",
                    "valid": True,
                },
                "access_latency": {},
            }
        }
    }

    scorecard = build_competition_scorecard(
        report,
        modes=["apc"],
        throughput_baseline="native",
        capacity_baseline="apc",
    )

    apc = scorecard["modes"]["apc"]
    assert apc["kv_cache_hit_rate"]["valid"] is False
    assert apc["kv_cache_hit_rate"]["value"] is None
    assert apc["average_access_latency"]["value"] is None
    assert apc["throughput_improvement"]["value"] is None
    assert apc["system_overhead"]["value"] is None
    for metric in apc.values():
        assert {"value", "unit", "source", "valid", "unavailable_reason"} <= set(metric)


def test_scorecard_rejects_untrusted_physical_counter_source():
    report = _scorecard_report()
    aggregate = report["throughput"]["points"]["saver-offload"][0]["trace"][
        "reuse_ledger"
    ]["aggregate"]
    aggregate["physical_hit_source"] = "user_supplied_hit_estimate"

    scorecard = build_competition_scorecard(
        report,
        modes=["saver-offload"],
        throughput_baseline="native",
        capacity_baseline="apc",
    )

    metric = scorecard["modes"]["saver-offload"]["kv_cache_hit_rate"]
    assert metric["valid"] is False
    assert metric["value"] is None


def _boundary_point(outputs):
    return {
        "passed": True,
        "offered_rps": 2.0,
        "trace": {"request_output_sha256": outputs},
    }


def test_cross_mode_output_equivalence_requires_identical_request_sets():
    summaries = {
        "native": {"max_sustainable_rps": 2.0},
        "saver-offload": {"max_sustainable_rps": 2.0},
    }
    points = {
        "native": [_boundary_point({"r0": "a", "r1": "b"})],
        "saver-offload": [_boundary_point({"r0": "a"})],
    }

    result = _cross_mode_output_equivalence(summaries, points, "native")

    saver = result["modes"]["saver-offload"]
    assert saver["passed"] is False
    assert saver["comparison_complete"] is False
    assert saver["missing_request_ids"] == ["r1"]


def test_cross_mode_digest_difference_is_diagnostic_when_request_sets_align():
    summaries = {
        "native": {"max_sustainable_rps": 2.0},
        "saver-offload": {"max_sustainable_rps": 1.0},
    }
    points = {
        "native": [_boundary_point({"r0": "a", "r1": "b"})],
        "saver-offload": [
            {
                **_boundary_point({"r0": "a", "r1": "different"}),
                "offered_rps": 1.0,
            }
        ],
    }

    result = _cross_mode_output_equivalence(summaries, points, "native")
    saver = result["modes"]["saver-offload"]

    assert result["diagnostic_only"] is True
    assert saver["comparison_complete"] is True
    assert saver["strict_output_match"] is False
    assert saver["mismatch_request_ids"] == ["r1"]

    _apply_cross_mode_output_diagnostics(summaries, result)

    assert summaries["saver-offload"]["evidence_valid"] is True
    assert summaries["saver-offload"]["headline_improvement_valid"] is True
    assert (
        summaries["saver-offload"]["cross_mode_output_digest_diagnostic"]
        ["diagnostic_only"]
        is True
    )


def test_cross_mode_missing_request_set_invalidates_headline_evidence():
    summaries = {
        "native": {"max_sustainable_rps": 2.0},
        "saver-offload": {"max_sustainable_rps": 2.0},
    }
    points = {
        "native": [_boundary_point({"r0": "a", "r1": "b"})],
        "saver-offload": [_boundary_point({"r0": "a"})],
    }

    result = _cross_mode_output_equivalence(summaries, points, "native")
    _apply_cross_mode_output_diagnostics(summaries, result)

    assert summaries["saver-offload"]["evidence_valid"] is False


def test_pareto_relations_distinguishes_equal_and_dominated_modes():
    common = {
        "request_goodput_rps": 2.0,
        "max_sustainable_rps": 2.0,
        "system_overhead_at_boundary": {
            "cpu_core_seconds_per_request": 1.0,
            "process_read_bytes_per_request": 10.0,
            "process_write_bytes_per_request": 10.0,
        },
        "resource_at_boundary": {
            "cpu_rss_delta_mb": 100.0,
            "gpu_mem_delta_mb": 20.0,
        },
    }
    worse = {
        **common,
        "request_goodput_rps": 1.0,
        "max_sustainable_rps": 1.0,
    }

    result = _pareto_relations({"baseline": common, "equal": common, "worse": worse})

    assert result["equal"]["baseline"]["relation"] == "equivalent"
    assert result["worse"]["baseline"]["relation"] == "dominated"


def test_policy_events_are_attributed_only_with_stable_trace_request_ids(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    events = [
        {
            "run_id": "run",
            "event": "backing_admission",
            "request_id": "trace-hash-1",
            "reason": "cost-aware",
            "accepted": True,
        },
        {
            "run_id": "run",
            "event": "policy_decision",
            "request_id": "legacy-request",
            "action": "store",
        },
    ]
    metrics_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    requests = [
        {"request_id": "trace-hash-0", "phase": "cold_start"},
        {"request_id": "trace-hash-1", "phase": "shift"},
    ]

    result = _policy_events_by_phase(str(tmp_path), "run", requests)

    assert result["available"] is True
    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 1
    assert result["unassigned_event_count"] == 1
    assert result["resolution_counts"] == {"direct": 1, "unmatched": 1}
    assert result["by_phase"]["shift"]["accepted"] == 1
    assert result["by_phase"]["shift"]["reason_counts"] == {"cost-aware": 1}


def test_policy_and_physical_events_are_attributed_to_v3_scenario_state(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    events = [
        {
            "run_id": "run",
            "event": "policy_decision",
            "request_id": "trace-v3-0",
            "action": "load",
            "accepted": True,
        },
        {
            "run_id": "run",
            "event": "promotion_gpu_load_completed",
            "request_id": "trace-v3-0",
            "completed_key_ids": ["key-0"],
            "completed_logical_positions": [0],
            "tokens": 128,
            "success": True,
        },
    ]
    metrics_path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    requests = [
        {
            "request_id": "trace-v3-0",
            "phase": "recall",
            "scenario": "rag",
            "state_id": "rag:recall:probe",
            "reuse_intent": "recall_probe",
        }
    ]

    result = _policy_events_by_phase(str(tmp_path), "run", requests)

    key = "rag|rag:recall:probe|recall_probe"
    assert result["assigned_event_count"] == 2
    assert result["request_scoped_action_event_count"] == 1
    assert result["by_scenario_state"][key]["event_counts"] == {
        "policy_decision": 1,
        "promotion_gpu_load_completed": 1,
    }
    assert result["by_scenario_state"][key]["promotion_completed_key_ids"] == [
        "key-0"
    ]
    assert result["by_scenario_state"][key][
        "promotion_completed_logical_positions"
    ] == [0]
    assert result["by_scenario_state"][key]["promotion_completed_tokens"] == 128


def test_promotion_physical_event_cannot_satisfy_policy_attribution_gate(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "promotion_gpu_load_completed",
                "request_id": "trace-v3-0",
                "completed_key_ids": ["key-0"],
                "completed_logical_positions": [0],
                "tokens": 128,
                "success": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    trace = [
        {
            "request_id": "trace-v3-0",
            "phase": "recall",
            "scenario": "rag",
            "state_id": "rag:recall:probe",
            "reuse_intent": "recall_probe",
        }
    ]

    result = _policy_events_by_phase(str(tmp_path), "run", trace)
    evidence = _policy_attribution_evidence("saver-offload", result, trace)

    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 0
    assert result["by_phase"]["recall"]["promotion_completed_tokens"] == 128
    assert evidence["passed"] is False
    assert evidence["reason"] in {
        "SAVER policy telemetry is unavailable",
        "SAVER policy telemetry has no request-attributed action events",
    }


def test_unconfirmed_promotion_events_do_not_create_physical_completion(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        "".join(
            json.dumps(event) + "\n"
            for event in (
                {
                    "run_id": "run",
                    "event": "promotion_gpu_load_completed",
                    "request_id": "trace-v3-0",
                    "completed_key_ids": ["failed-key"],
                    "completed_logical_positions": [0],
                    "tokens": 128,
                    "success": False,
                },
                {
                    "run_id": "run",
                    "event": "promotion_gpu_load_completed",
                    "request_id": "trace-v3-0",
                    "completed_key_ids": ["unknown-key"],
                    "completed_logical_positions": [1],
                    "tokens": 256,
                },
            )
        ),
        encoding="utf-8",
    )
    trace = [{"request_id": "trace-v3-0", "phase": "recall"}]

    result = _policy_events_by_phase(str(tmp_path), "run", trace)

    assert result["available"] is False
    assert result["request_scoped_action_event_count"] == 0
    assert result["by_phase"] == {}


def test_policy_phase_summary_expands_batched_decision_counts(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "trace-hash-0",
                "action": "store",
                "accepted": False,
                "reason": "first_request_probation_limit",
                "decision_count": 31,
                "batched": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [{"request_id": "trace-hash-0", "phase": "cold_start"}],
    )

    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 31
    phase = result["by_phase"]["cold_start"]
    assert phase["event_counts"] == {"policy_decision": 31}
    assert phase["reason_counts"] == {"first_request_probation_limit": 31}
    assert phase["action_counts"] == {"store": 31}
    assert phase["rejected"] == 31


def test_policy_events_accept_vllm_completion_envelope_around_client_id(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "cmpl-trace-00001-0-deadbeef",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [
            {"request_id": "trace-00000", "phase": "cold_start"},
            {"request_id": "trace-00001", "phase": "adapt"},
        ],
    )

    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 1
    assert result["resolution_counts"] == {"cmpl_envelope": 1}
    assert result["by_phase"]["adapt"]["event_counts"] == {"policy_decision": 1}


def test_policy_events_accept_exact_vllm_completion_prefix(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "cmpl-trace-00001",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [{"request_id": "trace-00001", "phase": "adapt"}],
    )

    assert result["assigned_event_count"] == 1
    assert result["resolution_counts"] == {"cmpl_exact": 1}


@pytest.mark.parametrize(
    "request_id",
    [
        "cmpl-trace-10-0-deadbee",
        "cmpl-trace-10-1-deadbeef",
        "prefix-cmpl-trace-10-0-deadbeef",
        "cmpl-trace-1-0-deadbeef-suffix",
    ],
)
def test_policy_events_reject_noncanonical_vllm_envelopes(tmp_path, request_id):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": request_id,
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [
            {"request_id": "trace-1", "phase": "learn"},
            {"request_id": "trace-10", "phase": "adapt"},
        ],
    )

    assert result["assigned_event_count"] == 0
    assert result["unassigned_event_count"] == 1
    assert result["resolution_counts"] == {"unmatched": 1}


def test_policy_events_do_not_prefix_match_neighboring_trace_ids(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "cmpl-trace-10-0-deadbeef",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [
            {"request_id": "trace-1", "phase": "learn"},
            {"request_id": "trace-10", "phase": "adapt"},
        ],
    )

    assert result["assigned_event_count"] == 1
    assert result["by_phase"]["adapt"]["event_counts"] == {"policy_decision": 1}
    assert "learn" not in result["by_phase"]


def test_policy_events_reject_ambiguous_repeated_trace_marker(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "cmpl-trace-hash-0-trace-hash-1-0-deadbeef",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [
            {"request_id": "trace-hash-0", "phase": "learn"},
            {"request_id": "trace-hash-1", "phase": "adapt"},
        ],
    )

    assert result["assigned_event_count"] == 0
    assert result["request_scoped_action_event_count"] == 0
    assert result["unassigned_event_count"] == 1


def test_policy_events_reject_malformed_jsonl_instead_of_partial_attribution(
    tmp_path,
):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "trace-hash-0",
                "action": "store",
            }
        )
        + "\n{truncated\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [{"request_id": "trace-hash-0", "phase": "learn"}],
    )

    assert result["available"] is False
    assert result["parse_error_count"] == 1
    assert result["assigned_event_count"] == 0


def test_policy_attribution_requires_one_stable_saver_event_for_a_trace():
    no_owner = {
        "available": True,
        "assigned_event_count": 0,
        "request_scoped_action_event_count": 0,
        "unassigned_event_count": 4,
    }
    attributed = {
        **no_owner,
        "assigned_event_count": 1,
        "request_scoped_action_event_count": 1,
    }
    trace = [{"phase": "learn"}]

    assert not _policy_attribution_evidence(
        "saver-offload", no_owner, trace
    )["passed"]
    assert _policy_attribution_evidence("saver-offload", attributed, trace)["passed"]
    assert _policy_attribution_evidence("native", no_owner, trace)["passed"]
    assert _policy_attribution_evidence("saver-offload", no_owner, [])["passed"]


def test_recompute_profile_event_cannot_satisfy_policy_action_attribution(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "recompute_profile_observed",
                "request_id": "trace-hash-0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [{"request_id": "trace-hash-0", "phase": "learn"}],
    )

    assert result["assigned_event_count"] == 1
    assert result["request_scoped_action_event_count"] == 0
    assert not _policy_attribution_evidence("saver-offload", result, [{"phase": "learn"}])["passed"]


def test_policy_events_reject_ambiguous_vllm_envelope(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "run",
                "event": "policy_decision",
                "request_id": "cmpl-trace-00000-0-deadbeef",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    requests = [
        {"request_id": "trace-00000", "phase": "cold_start"},
        {"request_id": "trace-00000-0-deadbeef", "phase": "shift"},
    ]

    result = _policy_events_by_phase(str(tmp_path), "run", requests)

    assert result["assigned_event_count"] == 0
    assert result["request_scoped_action_event_count"] == 0
    assert result["unassigned_event_count"] == 1


def test_policy_events_ignore_cross_run_records_in_current_shard(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        json.dumps(
            {
                "run_id": "other-run",
                "event": "policy_decision",
                "request_id": "trace-00000",
                "action": "store",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _policy_events_by_phase(
        str(tmp_path),
        "run",
        [{"request_id": "trace-00000", "phase": "cold_start"}],
    )

    assert result["available"] is False
    assert result["assigned_event_count"] == 0
    assert result["request_scoped_action_event_count"] == 0
    assert result["foreign_run_event_count"] == 1


def test_policy_attribution_fails_closed_for_mixed_run_shard(tmp_path):
    metrics_path = tmp_path / "run.worker.p1.jsonl"
    metrics_path.write_text(
        "".join(
            json.dumps(event) + "\n"
            for event in [
                {
                    "run_id": "run",
                    "event": "policy_decision",
                    "request_id": "trace-00000",
                    "action": "store",
                },
                {
                    "run_id": "other-run",
                    "event": "policy_decision",
                    "request_id": "trace-00000",
                    "action": "store",
                },
            ]
        ),
        encoding="utf-8",
    )
    requests = [{"request_id": "trace-00000", "phase": "learn"}]

    result = _policy_events_by_phase(str(tmp_path), "run", requests)
    evidence = _policy_attribution_evidence("saver-offload", result, requests)

    assert result["available"] is True
    assert result["request_scoped_action_event_count"] == 1
    assert result["foreign_run_event_count"] == 1
    assert evidence["passed"] is False
    assert evidence["reason"] == "SAVER policy telemetry contains foreign-run records"


@pytest.mark.parametrize(
    ("requests", "invalid_count", "duplicate_ids"),
    [
        ([{"request_id": "", "phase": "learn"}], 1, []),
        (
            [
                {"request_id": "trace-00000", "phase": "learn"},
                {"request_id": "trace-00000", "phase": "adapt"},
            ],
            0,
            ["trace-00000"],
        ),
    ],
)
def test_policy_events_fail_closed_for_invalid_trace_ids(
    tmp_path, requests, invalid_count, duplicate_ids
):
    result = _policy_events_by_phase(str(tmp_path), "run", requests)

    assert result["available"] is False
    assert result["reason"] == "trace request IDs must be non-empty and globally unique"
    assert result["invalid_request_id_count"] == invalid_count
    assert result["duplicate_request_ids"] == duplicate_ids
    assert result["assigned_event_count"] == 0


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


def test_vllm_cli_command_falls_back_to_active_interpreter_cli(monkeypatch):
    monkeypatch.setattr(
        "experiments.run_competition_metrics.shutil.which", lambda _: None
    )
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    monkeypatch.setattr(
        "experiments.run_competition_metrics.os.access", lambda *_: True
    )

    assert _vllm_cli_command() == [str(Path(sys.executable).with_name("vllm"))]


def test_vllm_cli_command_falls_back_to_module_entry(monkeypatch):
    monkeypatch.setattr(
        "experiments.run_competition_metrics.shutil.which", lambda _: None
    )
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    monkeypatch.setattr(
        "experiments.run_competition_metrics.os.access", lambda *_: False
    )

    assert _vllm_cli_command() == [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
    ]


def test_vllm_bench_command_preserves_multi_argument_cli_prefix(tmp_path):
    args = Namespace(
        served_model_name="model",
        model_path="/model",
        num_prefixes=1,
        context_len=2048,
        suffix_len=128,
        output_len=1,
        num_prompts=1,
        num_warmups=0,
        max_concurrency=1,
        seed=42,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
    )

    command = _build_vllm_bench_command(
        args,
        mode="native",
        offered_rps=1.0,
        attempt=0,
        port=19000,
        run_dir=tmp_path,
        vllm_cli=[sys.executable, "-m", "vllm.entrypoints.cli.main"],
    )

    assert command[:5] == [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
    ]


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
        "promotion_queue_hard_timeout_s": 1.0,
        "promotion_queue_safety_factor": 2.0,
        "promotion_max_waiters": 64,
        "seed": 42,
        "kv_cache_dtype": None,
        "wsl": False,
    }
    values.update(overrides)
    return Namespace(**values)


def _saver_policy_pair_args():
    return _competition_args(
        saver_policy_pair=True,
        _trace_manifest={
            "trace_sha256": "a" * 64,
            "trace_schema_version": "saver.adaptive-trace.v2",
            "arrival_profile": {
                "id": "low_pressure",
                "type": "fixed",
                "request_rate": 0.5,
            },
            "arrival_process": {
                "type": "fixed",
                "request_rate": 0.5,
                "burstiness": 1.0,
                "profile_id": "low_pressure",
            },
        },
        max_dispatch_lag_ms=250.0,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
        slo_success_fraction=0.99,
        min_achieved_fraction=0.90,
        suffix_len=128,
        max_concurrency=16,
        port_base=19100,
    )


def _pair_connectivity_fixture(
    policy_args,
    mode,
    root,
    *,
    passed=True,
    reason="",
):
    identity = {
        "connector_mode": mode,
        "policy_mode": policy_args._saver_policy_mode,
        "ablation": policy_args._saver_policy_ablation,
        "saver_policy_pair": True,
        "pair_contract_sha256": policy_args._saver_policy_pair_contract_sha256,
    }
    command_path = root / mode / "point" / "command.json"
    command_path.parent.mkdir(parents=True)
    command_path.write_text(
        json.dumps({"policy_identity": identity}), encoding="utf-8"
    )
    return {
        "passed": passed,
        "reason": reason,
        "mode": mode,
        "point_count": 1,
        "offered_rps": 0.5,
        "performance_claim_eligible": False,
        "point": {
            "passed": passed,
            "git_commit": "abc123",
            "git_dirty": False,
            "policy_identity": identity,
        },
    }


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
    assert command[command.index("--promotion-queue-hard-timeout-s") + 1] == "1.0"
    assert command[command.index("--promotion-queue-safety-factor") + 1] == "2.0"
    assert command[command.index("--promotion-max-waiters") + 1] == "64"


def test_throughput_server_uses_run_scoped_ssd_by_default(tmp_path):
    args = _competition_args()

    server = _server_args(args, "saver-offload", tmp_path, 19000)

    assert server.saver_ssd_root is None
    assert server.runtime_parent == str(tmp_path / "server-runtime")
    assert server.saver_store_admission_mode == "adaptive"
    assert server.saver_store_probation_tokens == 384
    assert server.promotion_queue_hard_timeout_s == 1.0
    assert server.promotion_queue_safety_factor == 2.0
    assert server.promotion_max_waiters == 64
    assert server.disable_chunked_prefill is False


def test_throughput_server_forwards_controlled_lru_policy_ablation(tmp_path):
    server = _server_args(
        _competition_args(
            _saver_policy_mode="lru",
            _saver_policy_ablation="no_ghost_ftrl",
        ),
        "saver-offload",
        tmp_path,
        19000,
    )

    assert server.ablation == "no_ghost_ftrl"


def test_saver_policy_pair_runs_only_policy_variants_on_one_contract(
    monkeypatch, tmp_path
):
    args = _saver_policy_pair_args()
    calls = []

    def fake_run_connectivity(policy_args, mode, root):
        calls.append((policy_args, mode, root))
        return _pair_connectivity_fixture(policy_args, mode, root)

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_connectivity",
        fake_run_connectivity,
    )

    result = _run_saver_policy_pair_connectivity(args, tmp_path / "connectivity")

    assert result["passed"] is True
    assert result["schema_version"] == "saver.saver-policy-pair-connectivity-run.v1"
    assert result["performance_claim_eligible"] is False
    assert result["cross_connector_comparison_performed"] is False
    assert list(result["policies"]) == ["saver", "lru"]
    assert [mode for _args, mode, _root in calls] == [
        "saver-offload",
        "saver-offload",
    ]
    assert [
        call_args._saver_policy_ablation for call_args, _mode, _root in calls
    ] == [None, "no_ghost_ftrl"]
    assert [
        call_args._saver_policy_mode for call_args, _mode, _root in calls
    ] == ["saver", "lru"]
    assert result["policies"]["saver"]["policy_identity"] == {
        "connector_mode": "saver-offload",
        "policy_mode": "saver",
        "ablation": None,
        "saver_policy_pair": True,
        "pair_contract_sha256": result["policy_pair"]["shared_contract_sha256"],
    }
    assert result["policies"]["lru"]["policy_identity"]["policy_mode"] == "lru"
    assert result["policies"]["lru"]["policy_identity"]["ablation"] == (
        "no_ghost_ftrl"
    )
    assert result["policy_pair"]["pairing_checks"] == {
        "exact_policy_variants": True,
        "same_connector_mode": True,
        "same_pair_contract": True,
        "all_points_performance_claim_ineligible": True,
        "same_clean_point_commit": True,
        "point_policy_identity_matches_selector": True,
        "command_policy_identity_matches_selector": True,
        "policy_selector_only_difference": True,
        "no_cross_connector_comparison": True,
        "performance_claim_ineligible": True,
    }
    assert result["policy_pair"]["shared_contract"]["arrival"] == {
        "offered_rps": 0.5,
        "offsets_rescaled": False,
        "max_dispatch_lag_ms": 250.0,
    }
    assert result["policy_pair"]["shared_contract"]["slo"] == {
        "ttft_slo_ms": 1000.0,
        "e2e_slo_ms": 5000.0,
        "slo_success_fraction": 0.99,
        "min_achieved_fraction": 0.90,
    }
    assert result["policy_pair"]["actual_commit_evidence"] == {
        "common_git_commit": "abc123",
        "by_policy": {
            "saver": {"git_commit": "abc123", "git_dirty": False},
            "lru": {"git_commit": "abc123", "git_dirty": False},
        },
    }


def test_saver_policy_pair_preserves_lru_result_after_saver_point_failure(
    monkeypatch, tmp_path
):
    args = _saver_policy_pair_args()
    calls = []

    def fake_run_connectivity(policy_args, mode, root):
        calls.append(policy_args._saver_policy_mode)
        if policy_args._saver_policy_mode == "saver":
            return _pair_connectivity_fixture(
                policy_args,
                mode,
                root,
                passed=False,
                reason="SAVER point failed",
            )
        return _pair_connectivity_fixture(policy_args, mode, root)

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_connectivity",
        fake_run_connectivity,
    )

    result = _run_saver_policy_pair_connectivity(args, tmp_path / "connectivity")

    assert calls == ["saver", "lru"]
    assert result["passed"] is False
    assert "saver: SAVER point failed" in result["reason"]
    assert result["policies"]["saver"]["connectivity"]["passed"] is False
    assert result["policies"]["lru"]["connectivity"]["passed"] is True
    assert result["policies"]["lru"]["actual_point_evidence"][
        "policy_identity"
    ]["policy_mode"] == "lru"


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (
            [],
            "--saver-policy-pair requires --connectivity-only",
        ),
        (
            [
                "--connectivity-only",
                "--phase",
                "throughput",
                "--modes",
                "native",
            ],
            "requires exactly --modes saver-offload",
        ),
        (
            ["--connectivity-only", "--diagnostic", "--modes", "saver-offload"],
            "--connectivity-only cannot be combined with --diagnostic",
        ),
    ],
)
def test_saver_policy_pair_rejects_any_nonpaired_benchmark_shape(
    monkeypatch, tmp_path, extra_args, message
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(tmp_path / "result"),
            "--saver-policy-pair",
            "--trace-path",
            str(tmp_path / "locked-v2.jsonl"),
            *extra_args,
        ],
    )

    with pytest.raises(SystemExit, match=message):
        main()


def test_main_writes_a_nonperformance_saver_policy_pair_report(
    monkeypatch, tmp_path
):
    trace_path = tmp_path / "locked-v2.jsonl"
    trace_path.write_text("{}\n", encoding="utf-8")
    manifest = {
        "trace_schema_version": "saver.adaptive-trace.v2",
        "arrival_profile": {"id": "low_pressure"},
    }
    requests = [{"request_id": "locked-0"}]
    observed = {}

    monkeypatch.setattr(
        "experiments.run_competition_metrics._prepare_trace",
        lambda _args, _root: (trace_path, manifest),
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.load_trace",
        lambda _path: (requests, manifest),
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics._validate_trace_contract",
        lambda *_args: None,
    )

    def fake_pair(args, root):
        observed["mode"] = args._mode_execution_order
        observed["root"] = root
        return {
            "passed": True,
            "reason": "",
            "point_count": 2,
            "performance_claim_eligible": False,
            "policy_pair": {"kind": "same-saver-data-plane-policy-pair"},
        }

    monkeypatch.setattr(
        "experiments.run_competition_metrics._run_saver_policy_pair_connectivity",
        fake_pair,
    )
    output_root = tmp_path / "result"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_competition_metrics.py",
            "--model-path",
            "/model",
            "--output-root",
            str(output_root),
            "--phase",
            "throughput",
            "--connectivity-only",
            "--saver-policy-pair",
            "--modes",
            "saver-offload",
            "--trace-path",
            str(trace_path),
        ],
    )

    main()

    report = json.loads((output_root / "competition_metrics.json").read_text())
    assert observed["mode"] == ["saver-offload"]
    assert observed["root"] == output_root / "connectivity"
    assert report["schema_version"] == "saver.saver-policy-pair-connectivity.v1"
    assert report["method"]["cross_connector_comparison_performed"] is False
    assert report["method"]["performance_claim_eligible"] is False
    assert report["evidence_status"]["performance_claim_eligible"] is False
    assert report["policy_pair"] == {"kind": "same-saver-data-plane-policy-pair"}


def test_throughput_server_forwards_diagnostic_chunked_prefill_override(tmp_path):
    server = _server_args(
        _competition_args(disable_chunked_prefill=True),
        "saver-offload",
        tmp_path,
        19000,
    )

    assert server.disable_chunked_prefill is True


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


def test_capacity_coverage_rejects_malformed_request_samples(tmp_path):
    (tmp_path / "request_samples.jsonl").write_text(
        '{"metric_role":"recovery","prompt_tokens":100,"cached_tokens":96}\n'
        "{truncated\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="malformed records"):
        _read_capacity_recovery_coverage(tmp_path)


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
            "external_cache_hit_tokens": 0,
            "cache_hit_rate": api_tokens / 2048,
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


def test_apc_gate_rejects_disagreement_between_selected_and_api_counter(tmp_path):
    payload = _gate_payload("apc", api_tokens=128)
    payload["metrics"]["cache_hit_tokens"] = 64
    payload["metrics"]["cache_hit_rate"] = 64 / 2048
    path = tmp_path / "apc-inconsistent.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="consistent physical cached-token"):
        _validate_gate("apc", path)


def test_apc_gate_rejects_external_counter_pollution(tmp_path):
    payload = _gate_payload("apc", api_tokens=128)
    payload["metrics"]["external_cache_hit_tokens"] = 1
    path = tmp_path / "apc-external.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="consistent physical cached-token"):
        _validate_gate("apc", path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cache_hit_rate", float("nan"), "ratio is internally inconsistent"),
        ("avg_ttft_cold_ms", float("nan"), "finite positive"),
        ("cache_hit_tokens", -1, "non-negative"),
        ("cache_hit_tokens", 4096, "exceed denominator"),
    ],
)
def test_gate_rejects_nonfinite_negative_and_out_of_range_metrics(
    tmp_path, field, value, message
):
    payload = _gate_payload("native")
    payload["metrics"][field] = value
    path = tmp_path / f"invalid-{field}.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match=message):
        _validate_gate("native", path)


def test_saver_gate_rejects_disagreement_with_external_counter(tmp_path):
    payload = _gate_payload("saver-offload")
    payload["metrics"].update(
        {
            "cache_hit_metric_source": "saver_external_hit_tokens",
            "cache_hit_tokens": 128,
            "external_cache_hit_tokens": 128,
            "cache_hit_rate": 128 / 2048,
        }
    )
    payload["functional_evidence_gate"] = {"passed": True}
    payload["saver"].update(
        {
            "external_hit_tokens": 64,
            "tier_latency_us": {
                "ssd_load_complete": {"count": 1},
                "cpu_to_gpu_complete": {"count": 1},
            },
        }
    )
    path = tmp_path / "saver-inconsistent.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="counters disagree"):
        _validate_gate("saver-offload", path)


@pytest.mark.parametrize("invalid_count", [float("nan"), 0.5])
def test_saver_gate_rejects_non_integral_tier_latency_count(
    tmp_path, invalid_count
):
    payload = _gate_payload("saver-offload")
    payload["metrics"].update(
        {
            "cache_hit_metric_source": "saver_external_hit_tokens",
            "cache_hit_tokens": 128,
            "external_cache_hit_tokens": 128,
            "cache_hit_rate": 128 / 2048,
        }
    )
    payload["functional_evidence_gate"] = {"passed": True}
    payload["saver"].update(
        {
            "external_hit_tokens": 128,
            "tier_latency_us": {
                "ssd_load_complete": {"count": invalid_count},
                "cpu_to_gpu_complete": {"count": 1},
            },
        }
    )
    path = tmp_path / "saver-invalid-tier-count.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="lacks ssd_load_complete"):
        _validate_gate("saver-offload", path)


def test_lmcache_gate_rejects_disagreement_with_physical_counter(tmp_path):
    payload = _gate_payload("lmcache-cpu")
    payload["metrics"].update(
        {
            "cache_hit_metric_source": "lmcache_physical_retrieved_tokens",
            "cache_hit_tokens": 128,
            "external_cache_hit_tokens": 128,
            "cache_hit_rate": 128 / 2048,
        }
    )
    payload["lmcache"] = {"hit_tokens": 64, "retrieve_count": 1}
    path = tmp_path / "lmcache-inconsistent.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="physical retrieve evidence"):
        _validate_gate("lmcache-cpu", path)


def test_lmcache_gate_rejects_fractional_retrieve_count(tmp_path):
    payload = _gate_payload("lmcache-cpu")
    payload["metrics"].update(
        {
            "cache_hit_metric_source": "lmcache_physical_retrieved_tokens",
            "cache_hit_tokens": 128,
            "external_cache_hit_tokens": 128,
            "cache_hit_rate": 128 / 2048,
        }
    )
    payload["lmcache"] = {"hit_tokens": 128, "retrieve_count": 0.5}
    path = tmp_path / "lmcache-fractional-retrieve.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="finite integer"):
        _validate_gate("lmcache-cpu", path)
