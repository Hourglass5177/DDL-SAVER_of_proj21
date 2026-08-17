from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.workload_generation import (
    build_business_workload,
    build_canonical_manifest,
    materialize_canonical_rows,
)
from src.runtime.adaptive_trace import build_execution_schedule
from src.runtime.benchmark_arms import arm_by_id
from src.runtime.native_profile import (
    NativeModelRoute,
    NativeRunProfile,
    registered_runtime_geometry,
    runtime_environment,
    validate_native_server_process_identity,
)
from src.runtime.native_runner import (
    _bind_formal_runtime_args,
    _copy_stable_metric_cut,
    _scored_request_ids,
    build_common_execution_contract,
    build_run_contract,
    build_server_command,
    native_result_succeeded,
    parse_args,
    validate_native_geometry,
    wait_for_native_event_barrier,
)


class _CharacterTokenizer:
    name_or_path = "native-runner-character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(value) % 256 for value in text]


def _profile(*, streaming: bool = False) -> NativeRunProfile:
    return NativeRunProfile(
        model_path="/models/test",
        repo_path="/repo",
        git_commit="fixture",
        git_dirty=False,
        vllm_version="0.23.0",
        gpu_blocks=160,
        cpu_bytes=192 * 256,
        ssd_bytes=224 * 256,
        logical_block_bytes=256,
        block_tokens=16,
        max_model_len=8192,
        max_concurrency=32,
        worker_world_size=1,
        gpu_memory_utilization=0.9,
        resource_sample_interval_s=1.0,
        request_timeout_s=600.0,
        served_model_name="saver-model",
        model_routes=(
            NativeModelRoute(
                route="model-a",
                served_model_name="saver-model",
                engine_id="engine:model-a:test",
            ),
        ),
        store_admission_mode="adaptive",
        ssd_persistence_mode="run",
        ssd_backing_mode="deferred",
        ssd_last_copy_admission=True,
        promotion_destructive_threshold_blocks=0,
        active_kv_streaming=streaming,
        active_kv_scratch_blocks=64 if streaming else 0,
        allow_gpu_capacity_failure=False,
        regret2_hot_path_profiling=False,
    )


def _manifest() -> dict:
    point = build_business_workload("longdoc", trace_request_count=160)
    rows = materialize_canonical_rows(point, _CharacterTokenizer())
    return build_canonical_manifest(point, rows, _CharacterTokenizer())


def test_formal_cli_accepts_only_registered_arm_and_common_profile_fields(tmp_path):
    base = [
        "--model-path",
        str(tmp_path / "model"),
        "--trace",
        str(tmp_path / "requests.jsonl"),
        "--output-dir",
        str(tmp_path / "result"),
        "--logical-block-bytes",
        "256",
    ]
    args = parse_args([*base, "--arm", "regret2_two"])
    assert args.arm == "regret2_two"
    assert args.logical_block_bytes == 256
    assert args.enable_streaming is False

    candidate_args = parse_args([*base, "--arm", "regret2_preemption"])
    assert candidate_args.arm == "regret2_preemption"

    streaming_args = parse_args(
        [*base, "--arm", "regret2_two", "--enable-streaming"]
    )
    assert streaming_args.enable_streaming is True

    with pytest.raises(SystemExit):
        parse_args([*base, "--policy", "regret2"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--arm", "regret2_two", "--server-arg=--enforce-eager"])


def test_registered_geometry_converts_exact_logical_blocks_to_bytes():
    manifest = _manifest()
    geometry = registered_runtime_geometry(manifest, logical_block_bytes=256)

    assert geometry.gpu_blocks == 160
    assert geometry.cpu_blocks == 192
    assert geometry.ssd_blocks == 224
    assert geometry.cpu_bytes == 192 * 256
    assert geometry.ssd_bytes == 224 * 256
    assert geometry.block_tokens == 16
    assert geometry.max_model_len == manifest["business_workload"][
        "actual_geometry"
    ]["max_request_tokens"]
    assert geometry.max_model_len <= geometry.gpu_blocks * geometry.block_tokens


def test_runtime_environment_records_cuda_toolchain_evidence(monkeypatch):
    monkeypatch.setenv("CUDA_HOME", "/conda/cuda")
    monkeypatch.setenv("PATH", "/conda/cuda/bin:/usr/bin")
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setattr(
        "src.runtime.native_profile.shutil.which",
        lambda name: "/conda/cuda/bin/nvcc" if name == "nvcc" else None,
    )
    monkeypatch.setattr(
        "src.runtime.native_profile._runtime_module_paths",
        lambda _repo: {"saver_repo_path": "/repo"},
    )

    def fake_run(command, **_kwargs):
        if command[0] == "/conda/cuda/bin/nvcc":
            return SimpleNamespace(
                returncode=0,
                stdout="Cuda compilation tools, release 13.2",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="5090D", stderr="")

    monkeypatch.setattr("src.runtime.native_profile.subprocess.run", fake_run)

    evidence = runtime_environment(repo=Path("/repo"))

    assert evidence["cuda_home"] == "/conda/cuda"
    assert evidence["path_first"] == "/conda/cuda/bin"
    assert evidence["nvcc_path"] == "/conda/cuda/bin/nvcc"
    assert evidence["nvcc_version"] == "Cuda compilation tools, release 13.2"
    assert evidence["vllm_use_flashinfer_sampler"] == "0"


def test_common_execution_contract_ignores_commit_and_policy_arm():
    manifest = _manifest()
    geometry = registered_runtime_geometry(manifest, logical_block_bytes=256)
    snapshot = SimpleNamespace(
        rows=({"request_id": "one", "prompt": "same"},),
        events=({"event": "request"},),
        measurement=SimpleNamespace(as_dict=lambda: {"prompt_tokens": 16}),
    )
    first = build_common_execution_contract(
        profile=replace(_profile(), git_commit="first", git_dirty=False),
        geometry=geometry,
        snapshot=snapshot,
        manifest=manifest,
    )
    second = build_common_execution_contract(
        profile=replace(_profile(), git_commit="second", git_dirty=True),
        geometry=geometry,
        snapshot=snapshot,
        manifest=manifest,
    )

    assert first == second
    assert "benchmark_arms" not in first["manifest"]["business_workload"]


@pytest.mark.parametrize(
    ("tier_profile", "context_limit", "working_set_blocks", "gpu_blocks"),
    (
        ("tier-b16-g160-c192-s224", 2048, 576, 160),
        ("tier-b16-g160-c192-s224", 8192, 704, 160),
        ("tier-b16-g512-c1024-s2048", 8192, 3840, 512),
        ("tier-b16-g512-c1024-s2048", 16384, 3840, 512),
    ),
)
def test_registered_profiles_fit_real_requests_not_the_model_ceiling(
    tier_profile: str,
    context_limit: int,
    working_set_blocks: int,
    gpu_blocks: int,
) -> None:
    point = build_business_workload(
        "longdoc",
        tier_profile_id=tier_profile,
        context_limit=context_limit,
        working_set_blocks=working_set_blocks,
        trace_request_count=160,
    )
    rows = materialize_canonical_rows(point, _CharacterTokenizer())
    args = argparse.Namespace(
        max_model_len=point.business_workload.tier_profile.max_model_len,
        gpu_blocks=gpu_blocks,
        block_size=16,
        active_kv_streaming=False,
        active_kv_scratch_blocks=0,
        allow_gpu_capacity_failure=False,
    )

    validate_native_geometry(args, rows)
    assert max(row["prompt_tokens"] + row["output_tokens"] for row in rows) <= (
        gpu_blocks * 16
    )


@pytest.mark.parametrize("arm_id", ["lru", "regret2_two", "regret2_preemption"])
def test_server_command_receives_the_exact_registered_arm(
    tmp_path: Path,
    arm_id: str,
):
    args = argparse.Namespace(
        model_path=tmp_path / "model",
        host="127.0.0.1",
        port=8000,
    )
    arm = arm_by_id(arm_id)
    profile = _profile()
    _bind_formal_runtime_args(
        args,
        arm=arm,
        profile=profile,
        ssd_root=tmp_path / "ssd",
    )
    command = build_server_command(args, metrics_dir=tmp_path / "events", run_id="r1")
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    extra = transfer["kv_connector_extra_config"]

    assert extra["policy_mode"] == arm.policy
    assert extra["request_preemption_policy"] == arm.request_preemption_policy
    assert extra["regret2_selection_semantics"] == arm.regret2_selection_semantics
    assert extra["regret2_loss_semantics"] == arm.regret2_loss_semantics
    assert extra["regret2_third_expert_prior"] == arm.regret2_third_expert_prior
    assert extra["regret2_experts"] == list(arm.expert_roster)
    assert extra["expected_recovery_mode"] == arm.expected_recovery_mode
    assert extra["expected_recovery_online_risk_budget"] == (
        arm.expected_recovery_online_risk_budget
    )
    assert extra["prefix_closure_mode"] == arm.prefix_closure_mode
    assert extra["cpu_bytes_to_use"] == profile.cpu_bytes
    assert extra["ssd_bytes_to_use"] == profile.ssd_bytes
    assert command[command.index("--tensor-parallel-size") + 1] == str(
        profile.worker_world_size
    )


def test_global_streaming_option_reaches_connector_config(tmp_path: Path):
    args = argparse.Namespace(
        model_path=tmp_path / "model",
        host="127.0.0.1",
        port=8000,
    )
    _bind_formal_runtime_args(
        args,
        arm=arm_by_id("lru"),
        profile=_profile(streaming=True),
        ssd_root=tmp_path / "ssd",
    )

    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="streaming"
    )
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    extra = transfer["kv_connector_extra_config"]

    assert extra["active_kv_streaming"] is True
    assert extra["active_kv_scratch_blocks"] == 64


def test_run_contract_binds_arm_profile_and_workload_without_paths():
    arm = arm_by_id("regret2_two")
    profile = _profile()
    manifest = _manifest()
    snapshot = argparse.Namespace(
        arm_id=arm.arm_id,
        point_id=str(manifest["point_id"]),
        scenario_id="longdoc",
    )

    contract = build_run_contract(
        arm=arm,
        profile=profile,
        snapshot=snapshot,
        manifest=manifest,
    )

    assert contract["benchmark_arm_id"] == "regret2_two"
    assert contract["run_profile"] == profile.as_dict()
    assert contract["expert_roster"] == ["lru", "reuse_prefix"]
    assert contract["expected_recovery_mode"] == "off"
    assert contract["prefix_closure_mode"] == "online"
    assert contract["request_preemption_policy"] == "sql"
    assert "trace_path" not in contract
    assert "request_rate" not in contract


def test_preemption_candidate_run_contract_is_reachable():
    arm = arm_by_id("regret2_preemption")
    profile = _profile()
    manifest = _manifest()
    snapshot = argparse.Namespace(
        arm_id=arm.arm_id,
        point_id=str(manifest["point_id"]),
        scenario_id="longdoc",
    )

    contract = build_run_contract(
        arm=arm,
        profile=profile,
        snapshot=snapshot,
        manifest=manifest,
    )

    assert contract["benchmark_arm_id"] == "regret2_preemption"
    assert contract["request_preemption_policy"] == "preemption"
    assert contract["policy"] == "regret2"
    assert contract["expert_roster"] == ["lru", "reuse_prefix"]


def test_scored_request_ids_come_only_from_frozen_schedule():
    point = build_business_workload("longdoc", trace_request_count=160)
    tokenizer = _CharacterTokenizer()
    rows = materialize_canonical_rows(point, tokenizer)
    manifest = build_canonical_manifest(point, rows, tokenizer)
    schedule = build_execution_schedule(rows, manifest)

    scored = _scored_request_ids(schedule)

    assert tuple(scored) == tuple(
        window["window_id"]
        for window in manifest["business_workload"]["windows"]
        if window["score"] is True
    )
    assert sum(map(len, scored.values())) == sum(
        window["request_count"]
        for window in manifest["business_workload"]["windows"]
        if window["score"] is True
    )


def test_native_success_requires_scored_metric_and_process_fields():
    result = {
        "requests": {"failed": 0},
        "physical_prefix_reuse": {"valid": True},
        "scored_physical_prefix_reuse": {"valid": True},
        "event_barrier": {"valid": True},
        "server_process_identity": {"valid": True},
        "output_qualification": {"required": False, "valid": True},
    }
    assert native_result_succeeded(result) is True
    assert native_result_succeeded(
        {**result, "physical_prefix_reuse": {"valid": False}}
    ) is True
    assert native_result_succeeded(
        {**result, "scored_physical_prefix_reuse": {"valid": False}}
    ) is False
    assert native_result_succeeded(
        {**result, "server_process_identity": {"valid": False}}
    ) is False


def test_server_process_identity_binds_actual_module_origins(monkeypatch, tmp_path):
    paths = {
        "python_executable": "/env/python",
        "saver_metrics_module_path": "/repo/src/metrics.py",
        "saver_repo_path": "/repo",
        "vllm_module_path": "/env/vllm/__init__.py",
    }
    monkeypatch.setattr(
        "src.runtime.native_profile._runtime_module_paths", lambda _repo: paths
    )
    expected = {
        "commit": "abc",
        "dirty": False,
        "model_id": str((tmp_path / "model").resolve()),
        "server_port": 8123,
        **paths,
    }
    observed = {
        **expected,
        "valid": True,
        "process_start_event_count": 3,
        "variant_count": 1,
        "process_coverage": {"valid": True},
    }

    verification = validate_native_server_process_identity(
        observed,
        model_path=tmp_path / "model",
        repo=tmp_path,
        server_port=8123,
        git={"commit": "abc", "dirty": False},
    )
    assert verification["valid"] is True
    assert verification["observed"] == observed

    with pytest.raises(RuntimeError, match="process fields differ"):
        validate_native_server_process_identity(
            {**observed, "vllm_module_path": "/other/vllm.py"},
            model_path=tmp_path / "model",
            repo=tmp_path,
            server_port=8123,
            git={"commit": "abc", "dirty": False},
        )


def test_native_event_barrier_waits_for_flushed_terminal_callbacks(monkeypatch):
    calls = 0

    class _Process:
        @staticmethod
        def poll():
            return None

    def aggregate(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        request_ids = [] if calls <= 2 else [
            "cmpl-one-0-random",
            "cmpl-two-0-random",
        ]
        quiescent = calls >= 5
        return {
            "parse_errors": [],
            "native_request_terminals": {
                "available": bool(request_ids),
                "valid": bool(request_ids),
                "request_ids": request_ids,
                "duplicate_request_ids": [],
                "last_timestamp_ns": 10 if request_ids else None,
            },
            "native_run_quiescence": {
                "available": quiescent,
                "valid": quiescent,
                "event_count": int(quiescent),
                "last_timestamp_ns": 11 if quiescent else None,
            },
        }

    monkeypatch.setattr("src.runtime.native_runner.time.sleep", lambda _seconds: None)
    summary = wait_for_native_event_barrier(
        _Process(),
        Path("unused"),
        "run",
        ("one", "two"),
        aggregate,
        scored_request_ids={"two"},
    )

    assert calls == 5
    assert summary["native_request_terminals"]["request_ids"] == [
        "cmpl-one-0-random",
        "cmpl-two-0-random",
    ]


def test_native_event_barrier_rejects_two_raw_ids_for_one_canonical_id(monkeypatch):
    class _Process:
        @staticmethod
        def poll():
            return None

    def aggregate(*_args, **_kwargs):
        return {
            "parse_errors": [],
            "native_request_terminals": {
                "available": True,
                "valid": True,
                "request_ids": ["cmpl-one-0-a", "cmpl-one-0-b"],
                "duplicate_request_ids": [],
                "last_timestamp_ns": 10,
            },
            "native_run_quiescence": {
                "available": True,
                "valid": True,
                "event_count": 1,
                "last_timestamp_ns": 11,
            },
        }

    monkeypatch.setattr("src.runtime.native_runner.time.sleep", lambda _seconds: None)
    with pytest.raises(TimeoutError, match="missing=.*two"):
        wait_for_native_event_barrier(
            _Process(),
            Path("unused"),
            "run",
            ("one", "two"),
            aggregate,
            scored_request_ids={"two"},
            timeout_s=0.0,
        )


def test_formal_metric_cut_is_immutable_when_probe_events_arrive(tmp_path: Path):
    runtime = tmp_path / "runtime-events"
    formal = tmp_path / "events"
    runtime.mkdir()
    source = runtime / "run.scheduler.p1.jsonl"
    source.write_text('{"event":"native_request_terminal"}\n', encoding="utf-8")

    _copy_stable_metric_cut(runtime, formal)
    source.write_text(
        source.read_text(encoding="utf-8") + '{"event":"probe"}\n',
        encoding="utf-8",
    )

    assert (formal / source.name).read_text(encoding="utf-8") == (
        '{"event":"native_request_terminal"}\n'
    )
    assert '"probe"' in source.read_text(encoding="utf-8")
