import asyncio
import json
import multiprocessing
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.runtime.saver_bench as saver_bench
import src.integration.vllm.saver_workload as saver_workload
from src.runtime.saver_bench import (
    _build_server_cmd,
    _finalize_run_artifacts,
    _load_config,
    _model_params,
    _prepare_single_result_dir,
    _resolve_model_path,
    _required_active_gpu_blocks,
    _resolve_run_git_identity,
    _run_workload_phases,
    _served_model_name,
    _single_result_dir,
    _validate_functional_evidence,
    _write_single_result,
)
from src.integration.vllm.saver_workload import (
    SAVERWorkload,
    WorkloadPhase,
    build_multi_round_workload,
    build_load_cancel_recovery_workload,
    build_partial_prefix_workload,
    build_prefix_reuse_workload,
    build_shared_flight_workload,
    build_tier_stress_workload,
    build_working_set_reuse_workload,
)


def _concurrent_owned_server_register_worker(
    registry_path: str,
    start_event,
    ready_queue,
    result_queue,
    *,
    pid: int,
    delay_s: float,
) -> None:
    """Exercise the public registration path from a separate process."""
    original_registry = saver_bench._OWNED_SERVER_REGISTRY
    original_getpgid = saver_bench.os.getpgid
    original_save = saver_bench._save_owned_servers_unlocked
    original_psutil = sys.modules.get("psutil")

    class FakeProcess:
        def __init__(self, process_id: int):
            self.pid = process_id

        def cmdline(self) -> list[str]:
            return [
                "python",
                "-m",
                "vllm.entrypoints",
                "--port",
                str(19000 + self.pid),
            ]

        def create_time(self) -> float:
            return float(self.pid)

    try:
        saver_bench._OWNED_SERVER_REGISTRY = Path(registry_path)
        saver_bench.os.getpgid = lambda process_id: int(process_id)
        sys.modules["psutil"] = SimpleNamespace(Process=FakeProcess)

        def delayed_save(entries):
            time.sleep(delay_s)
            return original_save(entries)

        saver_bench._save_owned_servers_unlocked = delayed_save
        ready_queue.put(("ready", pid))
        if not start_event.wait(timeout=10):
            raise RuntimeError("concurrent registration start timed out")
        proc = SimpleNamespace(pid=pid)
        saver_bench._register_owned_server(proc, port=19000 + pid)
        result_queue.put(("ok", pid))
    except BaseException as exc:
        result_queue.put(("error", pid, type(exc).__name__, str(exc)))
    finally:
        saver_bench._OWNED_SERVER_REGISTRY = original_registry
        saver_bench.os.getpgid = original_getpgid
        saver_bench._save_owned_servers_unlocked = original_save
        if original_psutil is None:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = original_psutil


def _concurrent_owned_server_unregister_worker(
    registry_path: str,
    start_event,
    ready_queue,
    result_queue,
    *,
    pid: int,
    delay_s: float,
) -> None:
    """Exercise the public unregister path from a separate process."""
    original_registry = saver_bench._OWNED_SERVER_REGISTRY
    original_save = saver_bench._save_owned_servers_unlocked
    try:
        saver_bench._OWNED_SERVER_REGISTRY = Path(registry_path)

        def delayed_save(entries):
            time.sleep(delay_s)
            return original_save(entries)

        saver_bench._save_owned_servers_unlocked = delayed_save
        ready_queue.put(("ready", pid))
        if not start_event.wait(timeout=10):
            raise RuntimeError("concurrent unregistration start timed out")
        saver_bench._unregister_owned_server(pid)
        result_queue.put(("ok", pid))
    except BaseException as exc:
        result_queue.put(("error", pid, type(exc).__name__, str(exc)))
    finally:
        saver_bench._OWNED_SERVER_REGISTRY = original_registry
        saver_bench._save_owned_servers_unlocked = original_save


def _run_owned_server_registry_workers(
    workers,
    *,
    start_event,
    ready_queue,
    result_queue,
):
    """Run spawned registry workers without leaking them when setup fails."""
    try:
        for worker in workers:
            worker.start()
        for _ in workers:
            assert ready_queue.get(timeout=15)[0] == "ready"
        start_event.set()
        for worker in workers:
            worker.join(timeout=20)
            assert not worker.is_alive(), "owned-server registry worker did not finish"
            assert worker.exitcode == 0
        results = [result_queue.get(timeout=5) for _ in workers]
        assert all(result[0] == "ok" for result in results), results
    finally:
        start_event.set()
        for worker in workers:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.terminate()
                worker.join(timeout=5)
        for queue in (ready_queue, result_queue):
            queue.close()
            queue.join_thread()


class _RegistryNoSuchProcess(Exception):
    pass


class _RegistryAccessDenied(Exception):
    pass


class _RegistryTimeoutExpired(Exception):
    pass


class _FakeRegistryProcess:
    def __init__(self, *, pid: int, created_at: float, command: list[str]):
        self.pid = pid
        self._created_at = created_at
        self._command = command

    def create_time(self) -> float:
        return self._created_at

    def cmdline(self) -> list[str]:
        return list(self._command)

    def children(self, *, recursive: bool) -> list[object]:
        assert recursive is True
        return []

    def open_files(self) -> list[object]:
        return []

    def wait(self, *, timeout: float) -> None:
        del timeout


def _owned_server_registry_entry(
    *,
    pid: int,
    command_port: int = 19000,
    stored_port: int = 19000,
    process_group: int | None = None,
    command_sha256: str | None = None,
) -> tuple[dict, _FakeRegistryProcess]:
    command = [
        "python",
        "-m",
        "vllm.entrypoints",
        "--port",
        str(command_port),
    ]
    created_at = 1234.5
    process = _FakeRegistryProcess(
        pid=pid,
        created_at=created_at,
        command=command,
    )
    digest = saver_bench.hashlib.sha256(
        json.dumps(command, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return (
        {
            "pid": pid,
            "create_time": created_at,
            "process_group": pid if process_group is None else process_group,
            "port": stored_port,
            "command_sha256": digest if command_sha256 is None else command_sha256,
            "repo_root": str(saver_bench._REPO_ROOT),
            "owner_pid": saver_bench.os.getpid(),
            "owner_create_time": created_at,
        },
        process,
    )


def _fake_registry_psutil(process_lookup):
    return SimpleNamespace(
        Process=process_lookup,
        NoSuchProcess=_RegistryNoSuchProcess,
        AccessDenied=_RegistryAccessDenied,
        TimeoutExpired=_RegistryTimeoutExpired,
    )


def test_baseline_run_uses_runner_git_identity_without_connector_metrics():
    args = SimpleNamespace(_git_commit="abc123", _git_dirty=False)

    assert _resolve_run_git_identity(
        {"metrics_run_id": "", "metrics_git_commit": "", "metrics_git_dirty": True},
        args,
    ) == ("abc123", False)


def test_runner_cleans_only_run_owned_shared_offload_mmap(tmp_path, monkeypatch):
    monkeypatch.setattr(saver_bench, "_SHM_ROOT", tmp_path)
    existing = tmp_path / "vllm_offload_existing.mmap"
    owned = tmp_path / "vllm_offload_owned.mmap"
    existing.write_bytes(b"existing")
    owned.write_bytes(b"owned")
    log = tmp_path / "server.log"
    log.write_text(f"Created mmap file {owned}\n", encoding="utf-8")
    process = SimpleNamespace(
        pid=2**30,
        _saver_shm_before={existing},
        _saver_server_log_path=str(log),
    )

    paths = saver_bench._owned_offload_mmaps(process)
    assert paths == {owned}

    marker = tmp_path / "cleanup.json"
    saver_bench._cleanup_owned_offload_mmaps(paths, marker)

    assert existing.read_bytes() == b"existing"
    assert not owned.exists()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["removed"] == [str(owned)]
    assert payload["errors"] == []


def test_workload_validation_records_both_cached_boundaries(monkeypatch):
    workload = SAVERWorkload(
        name="reference-test",
        target_prompt="target",
        phases=[
            WorkloadPhase("warmup", ["target"], [0]),
            WorkloadPhase("reference", ["target"], [1]),
            WorkloadPhase("recovery", ["target"], [1], validate_output=True),
        ],
    )
    responses = iter(
        [
            {"success": True, "output_text": "cold", "cached_tokens": 0},
            {"success": True, "output_text": "cached", "cached_tokens": 128},
            {"success": True, "output_text": "cached", "cached_tokens": 128},
        ]
    )

    async def fake_send_request(*_args, **_kwargs):
        response = next(responses)
        return {
            "prompt_tokens": 139,
            "output_tokens": 16,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
            **response,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(None, "http://unused", workload, "model", 16, Metrics())
    )

    assert result["validation"]["exact_match"] is True
    assert result["validation"]["reference_cached_tokens"] == 128
    assert result["validation"]["recovery_cached_tokens"] == 128
    assert result["validation"]["cold_matches_reference"] is False


def test_workload_passes_measured_cold_ttft_to_later_saver_requests(monkeypatch):
    workload = SAVERWorkload(
        name="recompute-calibration",
        target_prompt="target",
        phases=[
            WorkloadPhase("warmup", ["target"], [0]),
            WorkloadPhase("recovery", ["target"], [1], validate_output=True),
        ],
    )
    received = []

    async def fake_send_request(*_args, **kwargs):
        received.append(kwargs.get("kv_transfer_params"))
        return {
            "success": True,
            "output_text": "answer",
            "cached_tokens": 0 if len(received) == 1 else 96,
            "prompt_tokens": 100,
            "output_tokens": 8,
            "ttft_s": 0.02,
            "e2el_s": 0.03,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(
            None,
            "http://unused",
            workload,
            "model",
            8,
            Metrics(),
            enable_recompute_profile=True,
        )
    )

    assert received[0] is None
    assert received[1]["saver_recompute_cost_us"] == pytest.approx(20_000.0)
    assert received[1]["saver_recompute_tokens"] == 100
    assert result["recompute_calibration_samples"] == 1


def test_service_gate_concurrent_phase_waits_for_both_requests_and_records_identity(
    monkeypatch,
):
    workload = SAVERWorkload(
        name="shared-flight",
        target_prompt="target",
        phases=[
            WorkloadPhase("reference", ["target"], [1]),
            WorkloadPhase(
                "shared_recovery",
                ["target", "target"],
                [0, 0],
                validate_output=True,
                concurrent=True,
            ),
        ],
    )
    recovery_started: list[str] = []
    both_recoveries_started = asyncio.Event()

    async def fake_send_request(*_args, request_id=None, **_kwargs):
        if request_id and request_id.startswith("shared_recovery"):
            recovery_started.append(request_id)
            if len(recovery_started) == 2:
                both_recoveries_started.set()
            await asyncio.wait_for(both_recoveries_started.wait(), timeout=0.2)
        return {
            "success": True,
            "output_text": "same answer",
            "cached_tokens": 32,
            "prompt_tokens": 48,
            "output_tokens": 8,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
            "request_id": request_id,
            "response_request_id": request_id,
            "request_id_match": request_id is not None,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(
            None,
            "http://unused",
            workload,
            "model",
            8,
            Metrics(),
            service_gate_evidence=True,
        )
    )

    evidence = result["service_gate_evidence"]
    assert recovery_started == ["shared_recovery-0", "shared_recovery-1"]
    assert result["validation"]["exact_match"] is True
    assert evidence["same_boundary_exact"] is True
    assert evidence["schema_version"] == 2
    assert evidence["concurrent_request_count"] == 2
    assert evidence["reference_cached_tokens"] == 32
    assert evidence["reference_request_id"] == "reference-0"
    assert evidence["recovery_request_ids"] == [
        "shared_recovery-0",
        "shared_recovery-1",
    ]
    assert "reference" not in evidence
    assert "recovery" not in evidence
    assert all(
        item["request_id_match"] is True
        for item in evidence["request_identity"]
    )


def test_send_request_rejects_mismatched_response_request_id():
    class Response:
        status = 200
        headers = {"x-request-id": "wrong"}

        def __init__(self):
            self.content = self._lines()

        async def _lines(self):
            yield b"data: [DONE]\\n"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class Session:
        def post(self, *_args, **_kwargs):
            return Response()

    result = asyncio.run(
        saver_bench._send_request(
            Session(),
            "http://unused",
            "target",
            8,
            "model",
            request_id="expected",
        )
    )

    assert result["success"] is False
    assert result["request_id"] == "expected"
    assert result["response_request_id"] == "wrong"
    assert result["request_id_match"] is False


def test_service_gate_validation_is_diagnostic_saver_only():
    args = SimpleNamespace(
        service_gate_evidence=True,
        connector_mode="saver-offload",
        metrics_mode="diagnostic",
        workload="shared_flight",
        output_dir="/tmp/service-gate",
        require_offload_roundtrip=True,
        max_num_seqs=2,
        smoke=False,
        expansion_sweep=False,
        trace_pair_diagnostic=False,
        ablation=None,
    )

    assert saver_bench._validate_service_gate_evidence_args(args) is True

    args.metrics_mode = "summary"
    with pytest.raises(SystemExit, match="--metrics-mode diagnostic"):
        saver_bench._validate_service_gate_evidence_args(args)


@pytest.mark.parametrize(
    ("workload", "ablation"),
    [
        ("shared_flight", None),
        ("partial_prefix", "no_ghost_ftrl"),
    ],
)
def test_service_gate_requires_its_controlled_policy_mode(workload, ablation):
    args = SimpleNamespace(
        service_gate_evidence=True,
        connector_mode="saver-offload",
        metrics_mode="diagnostic",
        workload=workload,
        output_dir="/tmp/service-gate",
        require_offload_roundtrip=True,
        max_num_seqs=2,
        smoke=False,
        expansion_sweep=False,
        trace_pair_diagnostic=False,
        ablation=ablation,
    )

    assert saver_bench._validate_service_gate_evidence_args(args) is True


@pytest.mark.parametrize(
    ("workload", "ablation", "message"),
    [
        ("partial_prefix", None, "partial_prefix requires.*no_ghost_ftrl"),
        ("partial_prefix", "no_admission", "partial_prefix requires.*no_ghost_ftrl"),
        ("shared_flight", "no_ghost_ftrl", "shared_flight requires no --ablation"),
    ],
)
def test_service_gate_rejects_an_uncontrolled_policy_mode(
    workload, ablation, message
):
    args = SimpleNamespace(
        service_gate_evidence=True,
        connector_mode="saver-offload",
        metrics_mode="diagnostic",
        workload=workload,
        output_dir="/tmp/service-gate",
        require_offload_roundtrip=True,
        max_num_seqs=2,
        smoke=False,
        expansion_sweep=False,
        trace_pair_diagnostic=False,
        ablation=ablation,
    )

    with pytest.raises(SystemExit, match=message):
        saver_bench._validate_service_gate_evidence_args(args)


@pytest.mark.parametrize(
    ("connector_mode", "ablation", "expected"),
    [
        ("saver-offload", None, "saver"),
        ("saver-offload", "no_ghost_ftrl", "lru"),
        ("lmcache-cpu", None, None),
    ],
)
def test_effective_policy_mode_is_explicit_and_saver_offload_only(
    connector_mode, ablation, expected
):
    assert saver_bench._effective_policy_mode(connector_mode, ablation) == expected


def test_single_result_config_records_ablation_and_effective_policy_mode():
    assert saver_bench._single_result_policy_config(
        SimpleNamespace(connector_mode="saver-offload", ablation="no_ghost_ftrl")
    ) == {
        "ablation": "no_ghost_ftrl",
        "effective_policy_mode": "lru",
    }
    assert saver_bench._single_result_policy_config(
        SimpleNamespace(connector_mode="lmcache-cpu", ablation=None)
    ) == {
        "ablation": None,
        "effective_policy_mode": None,
    }


def test_partial_prefix_service_gate_reserves_exact_reference_cpu_blocks():
    args = SimpleNamespace(
        service_gate_evidence=True,
        workload="partial_prefix",
        service_gate_block_tokens=16,
        context_len=2048,
        lmcache_cpu_gb=0.25,
    )
    # Qwen3-4B BF16 is 2.25 MiB per 16-token logical block.
    bytes_per_token = 147456
    geometry = {
        "bytes_per_token": bytes_per_token,
        "geometry_source": "local_huggingface_config",
        "geometry_dtype": "bfloat16",
    }

    budget = saver_bench._configure_partial_prefix_cpu_pool(
        args, geometry
    )

    assert budget is not None
    assert budget["reference_blocks"] == 127
    assert budget["reserved_blocks"] == 140
    assert budget["requested_gib"] == 0.25
    assert budget["minimum_gib"] > budget["requested_gib"]
    assert args.lmcache_cpu_gb == budget["effective_gib"]
    assert args._partial_prefix_cpu_pool == budget
    assert saver_bench._single_result_partial_prefix_cpu_config(args) == {
        "service_gate_cpu_pool_requested_gib": 0.25,
        "service_gate_cpu_pool_effective_gib": budget["effective_gib"],
        "service_gate_cpu_pool_minimum_gib": budget["minimum_gib"],
        "service_gate_cpu_pool_reference_blocks": 127,
        "service_gate_cpu_pool_reserved_blocks": 140,
        "service_gate_cpu_pool_geometry_source": "local_huggingface_config",
        "service_gate_cpu_pool_geometry_dtype": "bfloat16",
        "service_gate_cpu_pool_geometry_bytes_per_token": bytes_per_token,
        "service_gate_cpu_pool_geometry_block_tokens": 16,
    }
    # Repeated setup must preserve the CLI request, not relabel effective as it.
    assert saver_bench._configure_partial_prefix_cpu_pool(args, geometry) == budget
    assert args._partial_prefix_cpu_pool["requested_gib"] == 0.25


def test_partial_prefix_service_geometry_ignores_stale_yaml_override(monkeypatch):
    parsed = {
        "model_mib": 0,
        "num_layers": 40,
        "num_kv_heads": 8,
        "head_dim": 96,
        "bytes_per_token": 40 * 8 * 96 * 2 * 2,
        "kv_dtype": "bfloat16",
        "kv_element_bytes": 2,
    }
    monkeypatch.setattr(
        saver_bench, "_infer_model_params_from_config", lambda _path: parsed
    )

    geometry = saver_bench._partial_prefix_service_kv_geometry(
        "/models/served-qwen"
    )

    assert geometry["geometry_source"] == "local_huggingface_config"
    assert geometry["bytes_per_token"] == parsed["bytes_per_token"]
    assert geometry["bytes_per_token"] != 36 * 8 * 80 * 2 * 2


@pytest.mark.parametrize(
    "parsed",
    [
        None,
        {
            "num_layers": 36,
            "num_kv_heads": 8,
            "head_dim": 80,
            "bytes_per_token": 1,
            "kv_dtype": "bfloat16",
            "kv_element_bytes": 2,
        },
    ],
)
def test_partial_prefix_service_geometry_fails_closed_when_unreliable(
    monkeypatch, parsed
):
    monkeypatch.setattr(
        saver_bench, "_infer_model_params_from_config", lambda _path: parsed
    )

    with pytest.raises(ValueError, match="KV geometry"):
        saver_bench._partial_prefix_service_kv_geometry("/models/missing")


@pytest.mark.parametrize(
    ("service_gate_evidence", "workload"),
    [
        (False, "partial_prefix"),
        (True, "shared_flight"),
        (False, "prefix_reuse"),
    ],
)
def test_only_partial_prefix_service_gate_can_adjust_cpu_pool(
    service_gate_evidence, workload
):
    args = SimpleNamespace(
        service_gate_evidence=service_gate_evidence,
        workload=workload,
        service_gate_block_tokens=16,
        context_len=2048,
        lmcache_cpu_gb=0.25,
    )

    assert saver_bench._configure_partial_prefix_cpu_pool(
        args,
        {
            "bytes_per_token": 1_000_000,
            "geometry_source": "local_huggingface_config",
            "geometry_dtype": "bfloat16",
        },
    ) is None
    assert args.lmcache_cpu_gb == 0.25
    assert not hasattr(args, "_partial_prefix_cpu_pool")
    assert saver_bench._single_result_partial_prefix_cpu_config(args) == {
        "service_gate_cpu_pool_requested_gib": None,
        "service_gate_cpu_pool_effective_gib": None,
        "service_gate_cpu_pool_minimum_gib": None,
        "service_gate_cpu_pool_reference_blocks": None,
        "service_gate_cpu_pool_reserved_blocks": None,
        "service_gate_cpu_pool_geometry_source": None,
        "service_gate_cpu_pool_geometry_dtype": None,
        "service_gate_cpu_pool_geometry_bytes_per_token": None,
        "service_gate_cpu_pool_geometry_block_tokens": None,
    }


def test_service_gate_single_result_is_never_performance_eligible():
    assert saver_bench._single_result_claim_status(
        SimpleNamespace(service_gate_evidence=True)
    ) == {
        "diagnostic_only": True,
        "performance_claim_eligible": False,
        "performance_claim_ineligible_reason": (
            "service-gate evidence workload is diagnostic-only"
        ),
    }
    assert saver_bench._single_result_claim_status(
        SimpleNamespace(service_gate_evidence=False)
    )["performance_claim_eligible"] is True


def _load_cancel_diagnostic_args(**overrides):
    values = {
        "service_gate_evidence": False,
        "service_gate_block_tokens": 16,
        "connector_mode": "saver-offload",
        "metrics_mode": "diagnostic",
        "workload": "load_cancel_recovery",
        "saver_ssd_fault_mode": "cancel_before_load_commit",
        "output_dir": "/tmp/load-cancel",
        "require_offload_roundtrip": True,
        "require_mlt_roundtrip": False,
        "smoke": False,
        "expansion_sweep": False,
        "trace_pair_diagnostic": False,
        "cpu_pressure": False,
        "ablation": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_load_cancel_diagnostic_is_bounded_and_not_performance_eligible():
    args = _load_cancel_diagnostic_args()

    assert saver_bench._validate_service_gate_evidence_args(args) is False
    claim = saver_bench._single_result_claim_status(args)
    assert claim["diagnostic_only"] is True
    assert claim["performance_claim_eligible"] is False
    assert "load-cancel recovery" in claim["performance_claim_ineligible_reason"]
    assert "fault-injection" in claim["performance_claim_ineligible_reason"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"saver_ssd_fault_mode": "none"}, "must be used together"),
        ({"workload": "tier_stress"}, "must be used together"),
        ({"connector_mode": "native"}, "connector-mode saver-offload"),
        ({"metrics_mode": "summary"}, "metrics-mode diagnostic"),
        ({"output_dir": ""}, "run-scoped --output-dir"),
        ({"require_offload_roundtrip": False}, "require-offload-roundtrip"),
        ({"service_gate_evidence": True}, "cannot use --service-gate-evidence"),
        ({"smoke": True}, "cannot be combined"),
        ({"trace_pair_diagnostic": True}, "cannot be combined"),
        ({"ablation": "no_policy"}, "cannot be combined"),
    ],
)
def test_load_cancel_diagnostic_rejects_unqualified_combinations(
    overrides, message
):
    with pytest.raises(SystemExit, match=message):
        saver_bench._validate_service_gate_evidence_args(
            _load_cancel_diagnostic_args(**overrides)
        )


def test_all_ssd_fault_injection_results_are_diagnostic_only():
    claim = saver_bench._single_result_claim_status(
        SimpleNamespace(
            service_gate_evidence=False,
            workload="tier_stress",
            saver_ssd_fault_mode="enospc_before_write",
        )
    )

    assert claim["diagnostic_only"] is True
    assert claim["performance_claim_eligible"] is False
    assert "fault-injection" in claim["performance_claim_ineligible_reason"]


@pytest.mark.parametrize(
    "fault_mode", ["short_write_after_partial", "queue_saturation"]
)
def test_cli_accepts_new_service_safe_ssd_fault_modes(monkeypatch, fault_mode):
    monkeypatch.setattr(
        saver_bench.sys,
        "argv",
        [
            "saver_bench.py",
            "--config",
            "configs/benchmark.yaml",
            "--saver-ssd-fault-mode",
            fault_mode,
        ],
    )

    args = saver_bench._parse_args()

    assert args.saver_ssd_fault_mode == fault_mode


@pytest.mark.parametrize(
    "fault_mode",
    [
        "enospc_before_write",
        "short_write_after_partial",
        "error_after_publish",
        "queue_saturation",
    ],
)
def test_store_fault_diagnostic_requires_the_qualified_tier_stress_gate(
    fault_mode,
):
    args = _load_cancel_diagnostic_args(
        workload="tier_stress",
        saver_ssd_fault_mode=fault_mode,
    )

    assert saver_bench._validate_service_gate_evidence_args(args) is False
    args.metrics_mode = "summary"
    with pytest.raises(SystemExit, match="metrics-mode diagnostic"):
        saver_bench._validate_service_gate_evidence_args(args)
    args.metrics_mode = "diagnostic"
    args.trace_pair_diagnostic = True
    with pytest.raises(SystemExit, match="cannot be combined"):
        saver_bench._validate_service_gate_evidence_args(args)


@pytest.mark.parametrize("workload", ["shared_flight", "partial_prefix"])
def test_service_gate_workloads_cannot_enter_normal_measurement(workload):
    args = SimpleNamespace(
        service_gate_evidence=False,
        service_gate_block_tokens=16,
        workload=workload,
    )

    with pytest.raises(SystemExit, match="requires --service-gate-evidence"):
        saver_bench._validate_service_gate_evidence_args(args)


def test_partial_prefix_service_evidence_binds_exact_token_boundary(monkeypatch):
    workload = SAVERWorkload(
        name="partial-prefix",
        target_prompt=[1, 2, 3, 4, 5],
        phases=[
            WorkloadPhase("primer", [[1, 2]], [0]),
            WorkloadPhase("reference", [[1, 2, 3, 4, 5]], [1]),
            WorkloadPhase(
                "partial_recovery",
                [[1, 2, 3, 4, 5]],
                [1],
                validate_output=True,
            ),
        ],
    )

    async def fake_send_request(*_args, prompt=None, request_id=None, **_kwargs):
        # prompt is positional in the real call.
        prompt_value = _args[2]
        return {
            "success": True,
            "output_text": "same answer",
            "cached_tokens": 0 if request_id == "primer-0" else 2,
            "prompt_tokens": len(prompt_value),
            "output_tokens": 2,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
            "request_id": request_id,
            "response_request_id": request_id,
            "request_id_match": True,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(
            None,
            "http://unused",
            workload,
            "model",
            2,
            Metrics(),
            service_gate_evidence=True,
            service_gate_block_tokens=2,
        )
    )

    evidence = result["service_gate_evidence"]
    boundary = evidence["token_boundary"]
    assert evidence["primer_request_id"] == "primer-0"
    assert boundary["block_tokens"] == 2
    assert boundary["primer_token_count"] == 2
    assert boundary["primer_token_ids_sha256"] == (
        boundary["reference_prefix_token_ids_sha256"]
    )
    assert boundary["recovery_prefix_token_ids_sha256"] == [
        boundary["primer_token_ids_sha256"]
    ]


def test_service_gate_server_uses_explicit_block_geometry():
    command = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path="/models/qwen3-1.7b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="saver-offload",
        lmcache_cpu_gb=1.5,
        wsl=False,
        runtime_root="/tmp/service-gate",
        block_size=16,
    )

    assert command[command.index("--block-size") + 1] == "16"


def test_service_gate_rejects_normal_workload_or_missing_roundtrip():
    args = SimpleNamespace(
        service_gate_evidence=True,
        connector_mode="saver-offload",
        metrics_mode="diagnostic",
        workload="tier_stress",
        output_dir="/tmp/service-gate",
        require_offload_roundtrip=True,
        max_num_seqs=2,
        smoke=False,
        expansion_sweep=False,
        trace_pair_diagnostic=False,
        ablation=None,
    )

    with pytest.raises(SystemExit, match="shared_flight"):
        saver_bench._validate_service_gate_evidence_args(args)

    args.workload = "partial_prefix"
    args.ablation = "no_ghost_ftrl"
    args.require_offload_roundtrip = False
    with pytest.raises(SystemExit, match="require-offload-roundtrip"):
        saver_bench._validate_service_gate_evidence_args(args)


def test_working_set_validation_checks_every_replayed_prefix(monkeypatch):
    workload = SAVERWorkload(
        name="working-set-reuse",
        target_prompt="a",
        phases=[
            WorkloadPhase("capacity_warmup", ["a", "b"], [0, 0]),
            WorkloadPhase("reference", ["a", "b"], [1, 1]),
            WorkloadPhase(
                "capacity_recovery", ["a", "b"], [1, 1], validate_output=True
            ),
        ],
    )
    responses = iter(
        [
            ("cold-a", 0),
            ("cold-b", 0),
            ("answer-a", 120),
            ("answer-b", 120),
            ("answer-a", 120),
            ("wrong-b", 120),
        ]
    )

    async def fake_send_request(*_args, **_kwargs):
        output, cached = next(responses)
        return {
            "success": True,
            "output_text": output,
            "cached_tokens": cached,
            "prompt_tokens": 128,
            "output_tokens": 16,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(None, "http://unused", workload, "model", 16, Metrics())
    )

    assert result["validation"]["exact_match"] is False
    assert result["validation"]["exact_match_count"] == 1
    assert result["validation"]["mismatch_indices"] == [1]
    assert result["validation"]["recovery_cached_tokens"] == 240


def test_working_set_workload_replays_the_complete_prefix_set():
    workload = build_working_set_reuse_workload(
        context_tokens=256, num_prefixes=3, seed=41
    )

    assert workload.name == "working-set-reuse"
    assert [phase.name for phase in workload.phases] == [
        "capacity_warmup_0",
        "reference_0",
        "capacity_warmup_1",
        "reference_1",
        "capacity_warmup_2",
        "reference_2",
        "capacity_recovery",
    ]
    warmups = [phase.prompts[0] for phase in workload.phases[0:-1:2]]
    references = [phase.prompts[0] for phase in workload.phases[1:-1:2]]
    assert warmups == references == workload.phases[-1].prompts
    assert len(set(warmups)) == 3


def test_working_set_validation_requires_matching_cache_boundaries(monkeypatch):
    workload = SAVERWorkload(
        name="working-set-reuse",
        target_prompt="a",
        phases=[
            WorkloadPhase("capacity_warmup_0", ["a"], [0]),
            WorkloadPhase("reference_0", ["a"], [1]),
            WorkloadPhase("capacity_recovery", ["a"], [1], validate_output=True),
        ],
    )
    responses = iter([("cold", 0), ("answer", 112), ("answer", 128)])

    async def fake_send_request(*_args, **_kwargs):
        output, cached = next(responses)
        return {
            "success": True,
            "output_text": output,
            "cached_tokens": cached,
            "prompt_tokens": 139,
            "output_tokens": 16,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(None, "http://unused", workload, "model", 16, Metrics())
    )

    assert result["validation"]["exact_match"] is False
    assert result["validation"]["cache_boundary_match"] is False
    assert result["validation"]["cache_boundary_mismatch_indices"] == [0]


def test_default_benchmark_config_uses_primary_offload_path():
    config = _load_config("configs/benchmark.yaml")

    assert config["defaults"]["connector_mode"] == "saver-offload"
    assert "matrix" not in config
    assert "final_matrix" not in config
    assert "quick" not in config


@pytest.mark.parametrize(
    "retired_flag",
    [
        "--matrix",
        "--final-matrix",
        "--compression-matrix",
        "--quick",
        "--tag",
        "--compression",
        "--compression-config",
    ],
)
def test_runner_rejects_retired_batch_or_tag_flags(monkeypatch, retired_flag):
    argv = ["saver_bench.py", retired_flag]
    if retired_flag in {"--tag", "--compression-config"}:
        argv.append("legacy")
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as error:
        saver_bench._parse_args()

    assert error.value.code == 2


def test_external_reuse_still_requires_full_active_gpu_context():
    assert _required_active_gpu_blocks(1024, 16) == 67
    assert _required_active_gpu_blocks(1025, 1) == 67


def test_pressure_workload_can_use_explicit_cross_mode_gpu_budget():
    workload_a = build_tier_stress_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.40,
        context_len=1024,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=512,
    )
    workload_b = build_tier_stress_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.65,
        context_len=1024,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=512,
    )

    assert [len(p.prompts) for p in workload_a.phases] == [
        len(p.prompts) for p in workload_b.phases
    ]


def test_resolve_model_path_prefers_cli_path():
    args = SimpleNamespace(
        model="Meta/Llama-3-8B",
        model_path="/models/llama3",
        _cfg={"model": "Qwen/Qwen3-4B", "model_path": "/models/qwen"},
    )

    assert _resolve_model_path(args) == "/models/llama3"


def test_resolve_model_path_supports_config_mapping():
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path=None,
        _cfg={
            "model": "Qwen/Qwen3-4B",
            "model_paths": {"Qwen/Qwen3-4B": "/models/qwen3-4b"},
        },
    )

    assert _resolve_model_path(args) == "/models/qwen3-4b"


def test_served_model_name_defaults_to_safe_model_basename():
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3",
        served_model_name=None,
        _cfg={},
    )

    assert _served_model_name(args) == "qwen3-4b"


def test_model_params_match_hf_cache_snapshot_path():
    params = _model_params(
        "Qwen/Qwen3-4B",
        model_path="/cache/models--Qwen--Qwen3-4B/snapshots/abc123",
    )

    assert params["model_mib"] == 8192
    assert params["head_dim"] == 128
    assert params["bytes_per_token"] == 147456
    assert params["geometry_source"] == "builtin_fallback"


def test_model_params_prefers_served_local_geometry_over_stale_yaml(monkeypatch):
    local = {
        "model_mib": 0,
        "num_layers": 36,
        "num_kv_heads": 8,
        "head_dim": 128,
        "bytes_per_token": 147456,
        "kv_dtype": "bfloat16",
        "kv_element_bytes": 2,
        "geometry_source": "local_huggingface_config",
        "geometry_dtype": "bfloat16",
        "model_size_source": "unknown",
    }
    monkeypatch.setattr(
        saver_bench,
        "_infer_model_params_from_config",
        lambda ref: local.copy() if ref == "/models/qwen3-4b" else None,
    )

    params = _model_params(
        "Qwen/Qwen3-4B",
        {
            "Qwen/Qwen3-4B": {
                "model_mib": 8192,
                "num_layers": 36,
                "num_kv_heads": 8,
                "head_dim": 80,
                "bytes_per_token": 92160,
            }
        },
        model_path="/models/qwen3-4b",
    )

    assert params["head_dim"] == 128
    assert params["bytes_per_token"] == 147456
    assert params["geometry_source"] == "local_huggingface_config"
    assert params["model_mib"] == 8192
    assert params["model_size_source"] == "benchmark_yaml_estimate"


def test_unknown_model_geometry_fails_instead_of_using_unrelated_fallback():
    with pytest.raises(ValueError, match="Unknown model geometry"):
        _model_params("unknown/vendor-model-without-local-config")


def test_server_command_uses_load_path_and_served_name():
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )

    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "/models/qwen3-4b"
    assert cmd[cmd.index("--served-model-name") + 1] == "qwen-local"
    assert "--enable-prefix-caching" not in cmd
    assert "--no-enable-prefix-caching" in cmd


def test_server_command_disables_chunked_prefill_only_when_requested():
    common = dict(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )

    default = _build_server_cmd(**common)
    diagnostic = _build_server_cmd(**common, disable_chunked_prefill=True)

    assert "--no-enable-chunked-prefill" not in default
    assert "--no-enable-chunked-prefill" in diagnostic


def test_server_command_enables_request_id_headers_only_for_diagnostic():
    common = dict(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )

    normal = _build_server_cmd(**common)
    diagnostic = _build_server_cmd(**common, enable_request_id_headers=True)

    assert "--enable-request-id-headers" not in normal
    assert "--enable-request-id-headers" in diagnostic


def test_server_command_passes_attention_backend_only_when_requested():
    common = dict(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )

    normal = _build_server_cmd(**common)
    diagnostic = _build_server_cmd(
        **common, diagnostic_attention_backend="TRITON_ATTN"
    )

    assert "--attention-backend" not in normal
    assert diagnostic[diagnostic.index("--attention-backend") + 1] == "TRITON_ATTN"


def test_lmcache_command_enables_run_scoped_internal_metrics_ports():
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="lmcache-cpu",
        lmcache_cpu_gb=1.5,
        wsl=False,
    )
    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]

    assert extra["lmcache.internal_api_server_enabled"] is True
    assert extra["lmcache.internal_api_server_host"] == "127.0.0.1"
    assert extra["lmcache.internal_api_server_port_start"] == 19910


@pytest.mark.parametrize("legacy_alias", ["saver", "saver-v2", "saver-v2-legacy"])
def test_ambiguous_legacy_connector_aliases_are_not_public_cli(
    monkeypatch, legacy_alias
):
    monkeypatch.setattr(
        saver_bench.sys,
        "argv",
        ["saver_bench.py", "--connector-mode", legacy_alias],
    )

    with pytest.raises(SystemExit) as error:
        saver_bench._parse_args()

    assert error.value.code == 2

def test_offload_mode_uses_out_of_tree_spec_and_auto_mlt(tmp_path):
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path=None,
        served_model_name="qwen3-1.7b",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="saver-offload",
        lmcache_cpu_gb=0.25,
        wsl=True,
        runtime_root=str(tmp_path),
        saver_ssd_root=str(tmp_path / "persistent-ssd"),
        saver_model_fingerprint="weights-v1",
        saver_ssd_fault_mode="error_after_publish",
    )

    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert config["kv_connector"] == "OffloadingConnector"
    assert extra["spec_name"] == "SAVEROffloadingSpec"
    assert extra["mlt_mode"] == "auto"
    assert extra["native_cpu_ops"] == "auto"
    assert extra["mlt_staging_pool_bytes"] == 64 * 1024 * 1024
    assert extra["cpu_bytes_to_use"] == 256 * 1024 * 1024
    assert extra["ssd_bytes_to_use"] == 512 * 1024 * 1024
    assert extra["policy_mode"] == "saver"
    assert extra["ssd_root"] == str(tmp_path / "persistent-ssd")
    assert extra["ssd_persistence_mode"] == "restart"
    assert extra["ssd_backing_mode"] == "eager"
    assert extra["store_admission_mode"] == "all"
    assert extra["promotion_queue_hard_timeout_s"] == 1.0
    assert extra["promotion_queue_safety_factor"] == 2.0
    assert extra["promotion_max_waiters"] == 64
    assert extra["metrics_mode"] == "diagnostic"
    assert extra["model_fingerprint"] == "weights-v1"
    assert extra["ssd_fault_mode"] == "error_after_publish"


def test_same_boundary_diagnostic_server_uses_public_adapter_and_gate_config(tmp_path):
    diagnostic_config = {
        "diagnostic_gate_mode": "same-boundary-v1",
        "diagnostic_probe_nonce": "probe-nonce",
        "diagnostic_pair_nonce": "pair-nonce",
        "diagnostic_pair_index": 0,
        "diagnostic_expected_gpu_local_tokens": 0,
    }
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path=None,
        served_model_name="qwen3-1.7b",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="saver-offload",
        lmcache_cpu_gb=0.25,
        wsl=False,
        runtime_root=str(tmp_path),
        saver_same_boundary_diagnostic=diagnostic_config,
    )

    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert config["kv_connector"] == "SaverSameBoundaryOffloadingConnector"
    assert config["kv_connector_module_path"] == (
        "src.integration.vllm.offloading.diagnostic_connector"
    )
    assert {key: extra[key] for key in diagnostic_config} == diagnostic_config
    assert extra["ssd_persistence_mode"] == "run"
    assert extra["policy_mode"] == "lru"


def test_start_server_registers_resolved_model_geometry_before_pressure(
    tmp_path, monkeypatch
):
    geometry = {
        "bytes_per_token": 147456,
        "model_mib": 7600,
        "geometry_source": "test",
    }
    registered = []
    monkeypatch.setattr(saver_bench, "_cleanup_gpu", lambda: None)
    monkeypatch.setattr(
        saver_bench, "_model_params", lambda *_args, **_kwargs: geometry
    )
    monkeypatch.setattr(
        saver_bench,
        "set_model_params",
        lambda model, params: registered.append((model, dict(params))),
    )
    monkeypatch.setattr(
        saver_bench, "_capture_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        saver_bench, "_build_server_cmd", lambda **_kwargs: ["fake-server"]
    )
    monkeypatch.setattr(
        saver_bench.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("stop-before-launch")
        ),
    )
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen3-4b",
        port=18910,
        max_model_len=4096,
        gpu_memory_utilization=0.65,
        max_num_seqs=1,
        connector_mode="saver-offload",
        lmcache_cpu_gb=1.5,
        wsl=False,
        enable_prefix_caching=True,
        runtime_parent=str(tmp_path),
        _cfg={},
    )

    with pytest.raises(RuntimeError, match="stop-before-launch"):
        saver_bench._start_server(args)

    assert registered == [("Qwen/Qwen3-4B", geometry)]
    assert args._resolved_model_params == geometry


def test_start_server_registration_failure_reaps_fresh_process_group(
    tmp_path, monkeypatch
):
    command = [
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        "vllm.entrypoints",
        "--port",
        "18910",
    ]
    spawned = []
    real_popen = saver_bench.subprocess.Popen
    monkeypatch.setattr(saver_bench, "_cleanup_gpu", lambda: None)
    monkeypatch.setattr(
        saver_bench,
        "_model_params",
        lambda *_args, **_kwargs: {
            "bytes_per_token": 147456,
            "model_mib": 7600,
        },
    )
    monkeypatch.setattr(saver_bench, "set_model_params", lambda *_args: None)
    monkeypatch.setattr(
        saver_bench, "_capture_environment", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        saver_bench, "_build_server_cmd", lambda **_kwargs: command
    )

    def launch(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(saver_bench.subprocess, "Popen", launch)
    monkeypatch.setattr(
        saver_bench,
        "_register_owned_server",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("registry unavailable")
        ),
    )
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen3-4b",
        served_model_name="qwen3-4b",
        port=18910,
        max_model_len=4096,
        gpu_memory_utilization=0.65,
        max_num_seqs=1,
        connector_mode="saver-offload",
        lmcache_cpu_gb=1.5,
        wsl=False,
        enable_prefix_caching=True,
        runtime_parent=str(tmp_path),
        _cfg={},
    )

    with pytest.raises(OSError, match="registry unavailable"):
        saver_bench._start_server(args)

    server_processes = [
        proc for proc in spawned if list(proc.args) == command
    ]
    assert len(server_processes) == 1
    assert server_processes[0].poll() is not None


def test_offload_run_scoped_ssd_and_kv_dtype_forwarding(tmp_path):
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path=None,
        served_model_name="qwen3-1.7b",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="saver-offload",
        lmcache_cpu_gb=0.25,
        wsl=False,
        runtime_root=str(tmp_path),
        kv_cache_dtype="bfloat16",
        promotion_queue_hard_timeout_s=1.5,
        promotion_queue_safety_factor=3.0,
        promotion_max_waiters=32,
    )

    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert extra["ssd_persistence_mode"] == "run"
    assert extra["ssd_backing_mode"] == "deferred"
    assert extra["store_admission_mode"] == "adaptive"
    assert extra["ssd_backing_max_active_requests"] == 0
    assert extra["ssd_backing_max_inflight_jobs"] == 1
    assert extra["promotion_queue_hard_timeout_s"] == 1.5
    assert extra["promotion_queue_safety_factor"] == 3.0
    assert extra["promotion_max_waiters"] == 32
    assert extra["metrics_mode"] == "summary"
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "bfloat16"


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("promotion_queue_hard_timeout_s", "--promotion-queue-hard-timeout-s"),
        ("promotion_queue_safety_factor", "--promotion-queue-safety-factor"),
        ("promotion_max_waiters", "--promotion-max-waiters"),
    ],
)
def test_saver_bench_rejects_nonpositive_promotion_queue_controls(field, message):
    args = SimpleNamespace(
        promotion_queue_hard_timeout_s=1.0,
        promotion_queue_safety_factor=2.0,
        promotion_max_waiters=64,
    )
    setattr(args, field, 0)

    with pytest.raises(SystemExit, match=message):
        saver_bench._validate_promotion_queue_args(args)


def test_offload_mlt_alias_forces_on_and_ablation_forces_off(tmp_path):
    common = dict(
        model="Qwen/Qwen3-1.7B",
        model_path=None,
        served_model_name="qwen3-1.7b",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="saver-offload",
        lmcache_cpu_gb=0.25,
        wsl=False,
        runtime_root=str(tmp_path),
    )
    enabled = _build_server_cmd(**common, enable_mlt=True)
    config = json.loads(enabled[enabled.index("--kv-transfer-config") + 1])
    assert config["kv_connector_extra_config"]["mlt_mode"] == "on"

    disabled = _build_server_cmd(**common, enable_mlt=True, ablation="no_mlt")
    config = json.loads(disabled[disabled.index("--kv-transfer-config") + 1])
    assert config["kv_connector_extra_config"]["mlt_mode"] == "off"


def test_vllm_cpu_offload_baseline_uses_upstream_spec():
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path=None,
        served_model_name="qwen3-1.7b",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="vllm-cpu-offload",
        lmcache_cpu_gb=0.25,
        wsl=True,
    )

    config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]
    assert "--enable-prefix-caching" in cmd
    assert config["kv_connector"] == "OffloadingConnector"
    assert extra == {
        "spec_name": "CPUOffloadingSpec",
        "spec_module_path": "vllm.v1.kv_offload.cpu.spec",
        "cpu_bytes_to_use": 256 * 1024 * 1024,
        "eviction_policy": "lru",
    }


def test_tier_stress_has_gpu_resident_reference_before_pressure():
    workload = build_tier_stress_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.55,
        context_len=1024,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=256,
    )

    names = [phase.name for phase in workload.phases]
    assert names[:3] == ["warmup", "reference", "gpu_fill"]
    assert workload.phases[1].prompts == workload.phases[0].prompts
    assert names.index("reference") < names.index("gpu_fill")
    assert names.index("reference") < names.index("recovery")


def test_load_cancel_recovery_replays_bounded_pressure_and_exact_retries():
    workload = build_load_cancel_recovery_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.55,
        context_len=1024,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=256,
    )

    assert workload.name == "load-cancel-recovery"
    assert [phase.name for phase in workload.phases] == [
        "warmup",
        "reference",
        "cancel_gpu_fill",
        "cancel_cpu_fill",
        "cancel_ssd_fill",
        "cancel_recovery",
        "retry_gpu_fill",
        "retry_cpu_fill",
        "retry_ssd_fill",
        "retry_recovery",
    ]
    assert workload.phases[1].prompts == workload.phases[0].prompts
    cancel_recovery = workload.phases[5]
    retry_recovery = workload.phases[-1]
    assert cancel_recovery.prompts == retry_recovery.prompts == [workload.target_prompt]
    assert cancel_recovery.validate_output is True
    assert retry_recovery.validate_output is True
    assert workload.phases[2].prompts == workload.phases[6].prompts
    assert workload.phases[3].prompts == workload.phases[7].prompts
    assert workload.phases[4].prompts == workload.phases[8].prompts


def test_load_cancel_recovery_requires_both_fail_open_and_retry_outputs(monkeypatch):
    workload = SAVERWorkload(
        name="load-cancel-recovery",
        target_prompt="target",
        phases=[
            WorkloadPhase("warmup", ["target"], [0]),
            WorkloadPhase("reference", ["target"], [1]),
            WorkloadPhase("cancel_recovery", ["target"], [0], validate_output=True),
            WorkloadPhase("retry_recovery", ["target"], [0], validate_output=True),
        ],
    )
    responses = iter(["cold", "reference", "wrong", "reference"])

    async def fake_send_request(*_args, **_kwargs):
        return {
            "success": True,
            "output_text": next(responses),
            "cached_tokens": 0,
            "prompt_tokens": 48,
            "output_tokens": 8,
            "ttft_s": 0.01,
            "e2el_s": 0.02,
        }

    class Metrics:
        def record_request(self, **_kwargs):
            return None

    monkeypatch.setattr(saver_bench, "_send_request", fake_send_request)
    result = asyncio.run(
        _run_workload_phases(None, "http://unused", workload, "model", 8, Metrics())
    )

    validation = result["validation"]
    assert validation["exact_match"] is False
    assert validation["all_recovery_phases_exact"] is False
    assert validation["recovery_phase_validation"]["cancel_recovery"]["exact_match"] is False
    assert validation["recovery_phase_validation"]["retry_recovery"]["exact_match"] is True


def test_cli_accepts_load_cancel_recovery_workload(monkeypatch):
    monkeypatch.setattr(
        saver_bench.sys,
        "argv",
        ["saver_bench.py", "--workload", "load_cancel_recovery"],
    )

    args = saver_bench._parse_args()

    assert args.workload == "load_cancel_recovery"


def test_shared_flight_reuses_tier_pressure_and_only_final_phase_is_concurrent():
    workload = build_shared_flight_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.55,
        context_len=1024,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=256,
    )

    assert workload.name == "shared-flight"
    assert [phase.name for phase in workload.phases[:-1]] == [
        "warmup", "reference", "gpu_fill", "cpu_fill", "ssd_fill"
    ]
    recovery = workload.phases[-1]
    assert recovery.name == "shared_recovery"
    assert recovery.concurrent is True
    assert recovery.validate_output is True
    assert recovery.prompts == [workload.target_prompt, workload.target_prompt]


def test_partial_prefix_uses_exact_token_ids_and_keeps_a_nonzero_tail(monkeypatch):
    monkeypatch.setattr(
        saver_workload,
        "_require_exact_token_ids",
        lambda _text: list(range(10_000)),
    )
    workload = build_partial_prefix_workload(
        model_id="Qwen/Qwen3-1.7B",
        gpu_util=0.55,
        context_len=65,
        cpu_capacity_gb=0.05,
        seed=41,
        gpu_blocks=256,
    )

    primer = workload.phases[0]
    reference = workload.phases[1]
    recovery = workload.phases[-1]
    assert workload.name == "partial-prefix"
    assert primer.name == "primer"
    assert reference.name == "reference"
    assert recovery.name == "partial_recovery"
    assert isinstance(primer.prompts[0], list)
    assert isinstance(reference.prompts[0], list)
    assert reference.prompts[0] == recovery.prompts[0]
    assert reference.prompts[0][:len(primer.prompts[0])] == primer.prompts[0]
    assert len(primer.prompts[0]) % 16 == 0
    assert len(reference.prompts[0]) % 16 != 0
    assert len(primer.prompts[0]) < len(reference.prompts[0])


@pytest.mark.parametrize(
    "workload",
    [
        build_prefix_reuse_workload(filler_tokens=1024, num_fillers=2, seed=41),
        build_multi_round_workload(
            model_id="Qwen/Qwen3-1.7B",
            gpu_util=0.55,
            context_len=1024,
            cpu_capacity_gb=0.05,
            num_rounds=2,
            seed=41,
            gpu_blocks=256,
        ),
    ],
)
def test_recovery_workloads_reference_gpu_replay_before_pressure(workload):
    names = [phase.name for phase in workload.phases]
    assert names[1] == "reference"
    assert workload.phases[1].prompts == workload.phases[0].prompts
    assert names.index("reference") < next(
        i for i, phase in enumerate(workload.phases) if phase.validate_output
    )


def test_wsl_server_command_passes_model_explicitly():
    cmd = _build_server_cmd(
        model="Qwen/Qwen3-1.7B",
        model_path="/models/qwen3-1.7b",
        served_model_name="qwen-local",
        port=18910,
        max_model_len=1536,
        gpu_util=0.65,
        max_num_seqs=4,
        connector_mode="native",
        lmcache_cpu_gb=1.5,
        wsl=True,
    )

    assert cmd[cmd.index("--model") + 1] == "/models/qwen3-1.7b"


def test_single_result_uses_explicit_output_dir_and_writes_json(tmp_path):
    args = SimpleNamespace(
        output_dir=str(tmp_path / "smoke-artifacts"),
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
    )
    result = {"validation": {"exact_match": True}, "phase": {"num_success": 2}}

    assert _single_result_dir(args) == tmp_path / "smoke-artifacts"
    result_path = _write_single_result(args, result)

    assert result_path == tmp_path / "smoke-artifacts" / "single_result.json"
    assert json.loads(result_path.read_text(encoding="utf-8")) == result


def test_failed_run_artifact_includes_raw_metrics_and_portable_manifest(tmp_path):
    runtime = tmp_path / "runtime"
    metrics = runtime / "metrics"
    metrics.mkdir(parents=True)
    (runtime / "server.log").write_text("failed\n", encoding="utf-8")
    (runtime / "command.json").write_text("{}\n", encoding="utf-8")
    (metrics / "run.scheduler.p1.jsonl").write_text("{}\n", encoding="utf-8")
    args = SimpleNamespace(
        output_dir=str(tmp_path / "artifacts"),
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
        _runtime_root=str(runtime),
        _trace_pair_diagnostic_status={
            "schema": "saver.same-boundary-correctness-probe.v1",
            "diagnostic_mode": "saver-same-boundary",
            "passed": False,
            "first_failed_pair": {
                "pair_index": 0,
                "failure_code": "not_ssd_only_same_boundary",
            },
        },
    )

    manifest = _finalize_run_artifacts(
        args, status="failed", error=RuntimeError("qualification failed")
    )

    status = json.loads((manifest.parent / "run_status.json").read_text())
    assert status["status"] == "failed"
    assert status["error_type"] == "RuntimeError"
    assert status["trace_pair_diagnostic"]["first_failed_pair"] == {
        "pair_index": 0,
        "failure_code": "not_ssd_only_same_boundary",
    }
    assert (manifest.parent / "raw_metrics" / "run.scheduler.p1.jsonl").is_file()
    entries = manifest.read_text(encoding="utf-8")
    assert "server.log" in entries
    assert "raw_metrics/run.scheduler.p1.jsonl" in entries


def test_owned_server_teardown_reports_clean_and_forced_process_groups(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        saver_bench,
        "_OWNED_SERVER_REGISTRY",
        tmp_path / "owned-servers.json",
    )
    unregistered = saver_bench.subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    rejected = saver_bench._terminate_owned_server(
        unregistered, timeout_s=0.01
    )
    try:
        assert rejected["failure_code"] == "ownership_identity_unverified"
        assert rejected["sigterm_sent"] is False
        assert unregistered.poll() is None
    finally:
        unregistered.terminate()
        unregistered.wait(timeout=2)

    clean_command = [
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        "vllm.entrypoints",
        "--port",
        "18910",
    ]
    clean_proc = saver_bench.subprocess.Popen(
        clean_command,
        start_new_session=True,
    )
    registered = saver_bench._register_owned_server(
        clean_proc, port=18910
    )
    assert saver_bench._validated_owned_server_identity(clean_proc) == registered
    clean = saver_bench._terminate_owned_server(clean_proc, timeout_s=1.0)

    assert clean["group_absent"] is True
    assert clean["forced_kill"] is False
    assert clean["clean"] is True

    stubborn_command = [
        sys.executable,
        "-c",
        (
            "import signal,time;"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
            "print('ready', flush=True);"
            "time.sleep(60)"
        ),
        "vllm.entrypoints",
        "--port",
        "18911",
    ]
    stubborn_proc = saver_bench.subprocess.Popen(
        stubborn_command,
        stdout=saver_bench.subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert stubborn_proc.stdout.readline().strip() == "ready"
    saver_bench._register_owned_server(stubborn_proc, port=18911)
    forced = saver_bench._terminate_owned_server(
        stubborn_proc, timeout_s=0.05
    )

    assert forced["group_absent"] is True
    assert forced["forced_kill"] is True
    assert forced["clean"] is False


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's cross-process registry lock is Linux-only",
)
def test_owned_server_registry_concurrent_registrations_keep_both_entries(
    tmp_path,
):
    registry = tmp_path / "owned-servers.json"
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    ready_queue = context.Queue()
    result_queue = context.Queue()
    workers = [
        context.Process(
            target=_concurrent_owned_server_register_worker,
            args=(
                str(registry),
                start_event,
                ready_queue,
                result_queue,
            ),
            kwargs={"pid": pid, "delay_s": 0.2},
        )
        for pid in (31001, 31002)
    ]
    _run_owned_server_registry_workers(
        workers,
        start_event=start_event,
        ready_queue=ready_queue,
        result_queue=result_queue,
    )

    entries = json.loads(registry.read_text(encoding="utf-8"))
    assert sorted(entry["pid"] for entry in entries) == [31001, 31002]


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's cross-process registry lock is Linux-only",
)
def test_owned_server_registry_unregister_keeps_concurrently_registered_entry(
    tmp_path,
):
    registry = tmp_path / "owned-servers.json"
    registry.write_text(
        json.dumps(
            [
                {"pid": 32001, "generation": "remove-me"},
                {"pid": 32002, "generation": "keep-me"},
            ]
        ),
        encoding="utf-8",
    )
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    ready_queue = context.Queue()
    result_queue = context.Queue()
    workers = [
        context.Process(
            target=_concurrent_owned_server_unregister_worker,
            args=(
                str(registry),
                start_event,
                ready_queue,
                result_queue,
            ),
            kwargs={"pid": 32001, "delay_s": 0.2},
        ),
        context.Process(
            target=_concurrent_owned_server_register_worker,
            args=(
                str(registry),
                start_event,
                ready_queue,
                result_queue,
            ),
            kwargs={"pid": 32003, "delay_s": 0.2},
        ),
    ]
    _run_owned_server_registry_workers(
        workers,
        start_event=start_event,
        ready_queue=ready_queue,
        result_queue=result_queue,
    )

    entries = json.loads(registry.read_text(encoding="utf-8"))
    assert sorted(entry["pid"] for entry in entries) == [32002, 32003]


def test_owned_server_registry_failed_atomic_write_removes_temporary(
    tmp_path, monkeypatch
):
    registry = tmp_path / "owned-servers.json"
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setattr(
        saver_bench.os,
        "replace",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("simulated registry replace failure")
        ),
    )

    with pytest.raises(OSError, match="simulated registry replace failure"):
        saver_bench._save_owned_servers([{"pid": 33001}])

    assert not list(tmp_path.glob(f".{registry.name}.*.tmp"))
    assert not registry.exists()


def test_owned_server_registry_missing_file_is_an_empty_ledger(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        saver_bench, "_OWNED_SERVER_REGISTRY", tmp_path / "owned-servers.json"
    )

    assert saver_bench._load_owned_servers() == []


@pytest.mark.parametrize(
    "contents", ["{not-json", json.dumps({"pid": 1}), json.dumps([1])]
)
def test_owned_server_registry_corruption_fails_closed_without_overwrite(
    tmp_path, monkeypatch, contents
):
    registry = tmp_path / "owned-servers.json"
    registry.write_text(contents, encoding="utf-8")
    original = registry.read_bytes()
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setattr(
        saver_bench.os,
        "killpg",
        lambda *args: killpg_calls.append(args),
    )

    with pytest.raises((json.JSONDecodeError, ValueError)):
        saver_bench._cleanup_gpu()
    with pytest.raises((json.JSONDecodeError, ValueError)):
        saver_bench._unregister_owned_server(1)

    assert registry.read_bytes() == original
    assert killpg_calls == []


@pytest.mark.parametrize(
    "contents", ["{not-json", json.dumps({"pid": 1}), json.dumps([1])]
)
def test_owned_server_registry_corruption_refuses_registration_without_overwrite(
    tmp_path, monkeypatch, contents
):
    registry = tmp_path / "owned-servers.json"
    registry.write_text(contents, encoding="utf-8")
    original = registry.read_bytes()
    _entry, process = _owned_server_registry_entry(pid=33501)
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda process_id: process_id)

    with pytest.raises((json.JSONDecodeError, ValueError)):
        saver_bench._register_owned_server(
            SimpleNamespace(pid=33501), port=19000
        )

    assert registry.read_bytes() == original


def test_owned_server_registry_read_permission_error_fails_closed(
    tmp_path, monkeypatch
):
    registry = tmp_path / "owned-servers.json"
    original = b"[]"
    registry.write_bytes(original)
    original_read_text = Path.read_text
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)

    def deny_registry_read(path, *args, **kwargs):
        if path == registry:
            raise PermissionError("simulated registry read denial")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_registry_read)
    monkeypatch.setattr(
        saver_bench.os,
        "killpg",
        lambda *args: killpg_calls.append(args),
    )

    with pytest.raises(PermissionError, match="simulated registry read denial"):
        saver_bench._cleanup_gpu()
    with pytest.raises(PermissionError, match="simulated registry read denial"):
        saver_bench._unregister_owned_server(1)

    assert registry.read_bytes() == original
    assert killpg_calls == []


@pytest.mark.parametrize("fault", ["digest", "port", "process_group"])
def test_cleanup_gpu_retains_unverified_identity_without_signalling(
    tmp_path, monkeypatch, fault
):
    options = {
        "command_sha256": "not-the-live-command" if fault == "digest" else None,
        "command_port": 19001 if fault == "port" else 19000,
        "process_group": 34002 if fault == "process_group" else None,
    }
    entry, process = _owned_server_registry_entry(pid=34001, **options)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda _pid: 34001)
    monkeypatch.setattr(
        saver_bench.os,
        "killpg",
        lambda *args: killpg_calls.append(args),
    )

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == [entry]
    assert killpg_calls == []


def test_cleanup_gpu_retains_malformed_owner_without_signalling(
    tmp_path, monkeypatch
):
    entry, process = _owned_server_registry_entry(pid=34501)
    entry["owner_pid"] = 0
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda _pid: 34501)
    monkeypatch.setattr(
        saver_bench.os,
        "killpg",
        lambda *args: killpg_calls.append(args),
    )

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == [entry]
    assert killpg_calls == []


def test_cleanup_gpu_retains_missing_leader_with_live_process_group(
    tmp_path, monkeypatch
):
    entry, _process = _owned_server_registry_entry(pid=35001)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)

    def missing_process(_pid):
        raise _RegistryNoSuchProcess("gone")

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(missing_process),
    )
    monkeypatch.setattr(
        saver_bench.os,
        "killpg",
        lambda *args: killpg_calls.append(args),
    )

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == [entry]
    assert killpg_calls == [(35001, 0)]


def test_cleanup_gpu_removes_missing_leader_only_after_group_is_absent(
    tmp_path, monkeypatch
):
    entry, _process = _owned_server_registry_entry(pid=35501)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)

    def missing_process(_pid):
        raise _RegistryNoSuchProcess("gone")

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(missing_process),
    )

    def absent_group(process_group, signal_number):
        killpg_calls.append((process_group, signal_number))
        assert signal_number == 0
        raise ProcessLookupError()

    monkeypatch.setattr(saver_bench.os, "killpg", absent_group)

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == []
    assert killpg_calls == [(35501, 0)]


def test_cleanup_gpu_removes_only_verified_absent_process_group(
    tmp_path, monkeypatch
):
    entry, process = _owned_server_registry_entry(pid=36001)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda _pid: 36001)

    def group_signal(process_group, signal_number):
        killpg_calls.append((process_group, signal_number))
        if signal_number == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(saver_bench.os, "killpg", group_signal)
    monkeypatch.setattr(
        saver_bench,
        "_cleanup_owned_offload_mmaps",
        lambda *_args, **_kwargs: None,
    )

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == []
    assert killpg_calls == [(36001, saver_bench.signal.SIGTERM), (36001, 0)]


def test_cleanup_gpu_retains_verified_entry_when_process_group_stays_alive(
    tmp_path, monkeypatch
):
    entry, process = _owned_server_registry_entry(pid=37001)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([entry]), encoding="utf-8")
    killpg_calls = []
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda _pid: 37001)

    def group_signal(process_group, signal_number):
        killpg_calls.append((process_group, signal_number))
        if signal_number == saver_bench.signal.SIGKILL:
            raise PermissionError("simulated kill failure")

    monkeypatch.setattr(saver_bench.os, "killpg", group_signal)

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == [entry]
    assert killpg_calls == [
        (37001, saver_bench.signal.SIGTERM),
        (37001, 0),
        (37001, saver_bench.signal.SIGKILL),
    ]


def test_cleanup_gpu_preserves_concurrent_same_pid_reregistration(
    tmp_path, monkeypatch
):
    old_entry, process = _owned_server_registry_entry(pid=38001)
    new_entry = dict(old_entry, create_time=9876.5, command_sha256="a" * 64)
    registry = tmp_path / "owned-servers.json"
    registry.write_text(json.dumps([old_entry]), encoding="utf-8")
    monkeypatch.setattr(saver_bench, "_OWNED_SERVER_REGISTRY", registry)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        _fake_registry_psutil(lambda process_id: process),
    )
    monkeypatch.setattr(saver_bench.os, "getpgid", lambda _pid: 38001)

    def group_signal(_process_group, signal_number):
        if signal_number == 0:
            saver_bench._save_owned_servers([old_entry, new_entry])
            raise ProcessLookupError()

    monkeypatch.setattr(saver_bench.os, "killpg", group_signal)
    monkeypatch.setattr(
        saver_bench,
        "_cleanup_owned_offload_mmaps",
        lambda *_args, **_kwargs: None,
    )

    saver_bench._cleanup_gpu()

    assert json.loads(registry.read_text(encoding="utf-8")) == [new_entry]


def test_finalize_moves_large_metrics_within_same_filesystem(tmp_path):
    runtime = tmp_path / "runtime-move"
    metrics = runtime / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "events.jsonl").write_text("event\n", encoding="utf-8")
    args = SimpleNamespace(
        output_dir=str(tmp_path / "artifacts-move"),
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
        _runtime_root=str(runtime),
    )

    manifest = _finalize_run_artifacts(args, status="passed")

    assert not metrics.exists()
    assert (manifest.parent / "raw_metrics" / "events.jsonl").is_file()


def test_single_result_default_path_is_model_and_config_specific():
    args = SimpleNamespace(
        output_dir="",
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
    )

    first = _single_result_dir(args)
    second = _single_result_dir(args)
    other = _single_result_dir(
        SimpleNamespace(
            output_dir="",
            model="Qwen/Qwen3-1.7B",
            context_len=1024,
            gpu_memory_utilization=0.65,
        )
    )

    assert first.as_posix().startswith(
        "experiments/results/Qwen-Qwen3-1.7B_1024_0.65_"
    )
    assert first == second
    assert first != other


def test_prepare_output_dir_rejects_existing_artifacts_without_modifying_them(
    tmp_path,
):
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.jsonl"
    sentinel.write_bytes(b"immutable\n")
    args = SimpleNamespace(
        output_dir=str(output_dir),
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
    )

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        _prepare_single_result_dir(args)

    assert sentinel.read_bytes() == b"immutable\n"


def test_prepare_output_dir_has_single_atomic_owner(tmp_path):
    import threading

    output_dir = tmp_path / "contended"
    barrier = threading.Barrier(3)
    outcomes = []

    def claim(owner):
        args = SimpleNamespace(
            output_dir=str(output_dir),
            model="Qwen/Qwen3-1.7B",
            context_len=1024,
            gpu_memory_utilization=0.65,
            _artifact_owner_token=owner,
        )
        barrier.wait()
        try:
            _prepare_single_result_dir(args)
        except SystemExit:
            outcomes.append("rejected")
        else:
            outcomes.append("accepted")

    threads = [
        threading.Thread(target=claim, args=("owner-a",)),
        threading.Thread(target=claim, args=("owner-b",)),
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=2)

    assert outcomes.count("accepted") == 1
    assert outcomes.count("rejected") == 1
    owner = json.loads(
        (output_dir / ".saver-artifact-owner.json").read_text(encoding="utf-8")
    )
    assert owner["owner_token"] in {"owner-a", "owner-b"}


def test_finalize_refuses_to_replace_existing_raw_metrics(tmp_path):
    runtime = tmp_path / "runtime-collision"
    metrics = runtime / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "new.jsonl").write_bytes(b"new\n")
    output_dir = tmp_path / "artifacts-collision"
    existing = output_dir / "raw_metrics"
    sentinel = existing / "old.jsonl"
    args = SimpleNamespace(
        output_dir=str(output_dir),
        model="Qwen/Qwen3-1.7B",
        context_len=1024,
        gpu_memory_utilization=0.65,
        _runtime_root=str(runtime),
    )
    _prepare_single_result_dir(args)
    existing.mkdir(parents=True)
    sentinel.write_bytes(b"old\n")

    with pytest.raises(FileExistsError, match="existing raw metrics"):
        _finalize_run_artifacts(args, status="failed")

    assert sentinel.read_bytes() == b"old\n"
    assert (metrics / "new.jsonl").read_bytes() == b"new\n"


def _functional_result(*, external_tokens=128, h2d_engine="mlt"):
    return {
        "phase": {"num_errors": 0},
        "validation": {
            "exact_match": True,
            "reference_cached_tokens": 128,
            "recovery_cached_tokens": 128,
        },
        "system": {"ssd_read_bytes": 1024, "ssd_write_bytes": 2048},
        "saver": {
            "mlt_effective": "mlt",
            "save_count": 8,
            "demote_count": 8,
            "promote_count": 2,
            "ssd_gpu_load_prepared_blocks": 2,
            "ssd_gpu_load_completed_blocks": 2,
            "load_count": 2 if external_tokens else 0,
            "external_hit_tokens": external_tokens,
            "observed_window_backing_utility": {"later_loaded_keys": 2},
            "observed_window_tier_chain": {
                "ssd_to_gpu_completed_keys": 2,
                "same_run_roundtrip_completed_keys": 2,
            },
            "transfer_engine_blocks": {
                "gpu_to_cpu": {"mlt": 8},
                "cpu_to_gpu": {h2d_engine: 2},
            },
        },
    }


def test_offload_evidence_gate_accepts_physical_roundtrip():
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=True,
        require_mlt_roundtrip=False,
    )

    result = _functional_result()

    _validate_functional_evidence(args, result)

    assert result["functional_evidence_gate"]["passed"] is True


@pytest.mark.parametrize(
    ("event", "predicate"),
    [
        ("ssd_store_complete", "ssd_store_failures=0"),
        ("ssd_load_complete", "ssd_load_failures=0"),
    ],
)
def test_offload_evidence_gate_rejects_partial_ssd_job_failure(
    event, predicate
):
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=True,
        require_mlt_roundtrip=False,
    )
    result = _functional_result()
    result["saver"]["event_failures"] = {event: 1}

    with pytest.raises(RuntimeError, match=predicate):
        _validate_functional_evidence(args, result)

    assert predicate in result["functional_evidence_gate"][
        "failed_predicates"
    ]


def test_offload_evidence_gate_rejects_exact_recompute_without_gpu_restore():
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=True,
        require_mlt_roundtrip=False,
    )

    result = _functional_result(external_tokens=0)

    with pytest.raises(RuntimeError, match="cpu_to_gpu_blocks>0"):
        _validate_functional_evidence(args, result)

    assert result["functional_evidence_gate"]["passed"] is False
    assert "cpu_to_gpu_blocks>0" in result["functional_evidence_gate"][
        "failed_predicates"
    ]


@pytest.mark.parametrize(
    ("field", "failed_predicate"),
    [
        ("ssd_gpu_load_completed_blocks", "ssd_gpu_load_completed_blocks>0"),
        ("observed_window_tier_chain", "same_key_three_tier_roundtrip>0"),
    ],
)
def test_offload_evidence_gate_rejects_unattributed_three_tier_counts(
    field, failed_predicate
):
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=True,
        require_mlt_roundtrip=False,
    )
    result = _functional_result()
    result["saver"][field] = (
        {"ssd_to_gpu_completed_keys": 0, "same_run_roundtrip_completed_keys": 0}
        if field == "observed_window_tier_chain"
        else 0
    )

    with pytest.raises(RuntimeError, match=failed_predicate):
        _validate_functional_evidence(args, result)

    assert failed_predicate in result["functional_evidence_gate"][
        "failed_predicates"
    ]


def test_mlt_evidence_gate_requires_both_transfer_directions():
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=False,
        require_mlt_roundtrip=True,
    )

    with pytest.raises(RuntimeError, match="mlt_cpu_to_gpu_blocks>0"):
        _validate_functional_evidence(
            args, _functional_result(h2d_engine="native")
        )


@pytest.mark.parametrize("direction", ["gpu_to_cpu", "cpu_to_gpu"])
def test_mlt_evidence_gate_rejects_mixed_transfer_engines(direction):
    args = SimpleNamespace(
        connector_mode="saver-offload",
        require_offload_roundtrip=False,
        require_mlt_roundtrip=True,
    )
    result = _functional_result()
    expected = (
        "mlt_gpu_to_cpu_all_successful_blocks"
        if direction == "gpu_to_cpu"
        else "mlt_cpu_to_gpu_all_successful_blocks"
    )
    result["saver"]["transfer_engine_blocks"][direction]["native"] = 1

    with pytest.raises(RuntimeError, match=expected):
        _validate_functional_evidence(args, result)

    assert expected in result["functional_evidence_gate"]["failed_predicates"]
