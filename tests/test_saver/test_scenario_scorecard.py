from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.integration.vllm.offloading.metrics import aggregate_metrics
from src.runtime.adaptive_metrics import (
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
    select_physical_prefix_reuse,
)
from src.runtime.benchmark_arms import (
    ARM_RUN_FIELDS,
    arm_by_id,
    benchmark_arm_registry_payload,
)
from src.runtime.scenario_scorecard import (
    EXPECTED_SCENARIOS,
    NativeResult,
    build_business_scorecard,
)
from src.runtime.system_metrics import summarize_resource_samples

_SWEEP = (144, 160, 176, 336, 352, 368, 560, 576, 592, 704)
_ARMS = ("lru", "regret2_two")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _resource_samples() -> list[dict]:
    shared_storage = {
        "available": True,
        "complete": True,
        "source": "recursive-lstat-st_blocks",
        "root": "/fixture/ssd",
        "mount_point": "/fixture",
        "filesystem_type": "fixturefs",
        "filesystem_source": "fixture",
        "device_id": 1,
        "filesystem_block_size": 4096,
        "apparent_bytes": 4096,
        "file_count": 1,
        "directory_count": 1,
        "symlink_count": 0,
        "error_count": 0,
    }
    return [
        {
            "monotonic_s": 1.0,
            "collection_s": 0.01,
            "process_tree": {
                "available": True,
                "process_count": 1,
                "cpu_time_s": 1.0,
                "rss_bytes": 512,
                "read_bytes": 10,
                "write_bytes": 20,
            },
            "gpu_process_memory": {
                "available": True,
                "source": "nvidia-smi-process-tree",
                "memory_bytes": 1024,
                "process_count": 1,
            },
            "storage_footprint": {
                **shared_storage,
                "allocated_bytes": 3584,
            },
        },
        {
            "monotonic_s": 2.0,
            "collection_s": 0.02,
            "process_tree": {
                "available": True,
                "process_count": 2,
                "cpu_time_s": 3.0,
                "rss_bytes": 1024,
                "read_bytes": 110,
                "write_bytes": 220,
            },
            "gpu_process_memory": {
                "available": True,
                "source": "nvidia-smi-process-tree",
                "memory_bytes": 2048,
                "process_count": 1,
            },
            "storage_footprint": {
                **shared_storage,
                "allocated_bytes": 4096,
            },
        },
    ]


def _native_run(
    root: Path,
    *,
    scenario: str,
    working_set: int,
    arm_id: str,
    hit_rate: float | None,
    throughput: float,
    latency_us: float | None,
) -> NativeResult:
    output = root / scenario / str(working_set) / arm_id
    events = output / "events"
    events.mkdir(parents=True)
    point_id = f"{scenario}-w{working_set}"
    run_id = f"fixture-{scenario}-{working_set}-{arm_id}"
    duration = 100.0 / throughput
    cached_tokens = 0 if hit_rate is None else round(hit_rate * 32)
    request_rows = [
        {
            "request_id": "warmup",
            "success": True,
            "error": "",
            "prompt_tokens": 40,
            "output_tokens": 10,
            "cached_tokens": 0,
            "slo_ttft_s": 0.01,
            "started": 0.0,
            "finished": duration / 2,
        },
        {
            "request_id": "score",
            "success": True,
            "error": "",
            "prompt_tokens": 40,
            "output_tokens": 10,
            "cached_tokens": cached_tokens,
            "slo_ttft_s": 0.01,
            "started": 0.0,
            "finished": duration,
        },
    ]
    _write_jsonl(output / "requests.jsonl", request_rows)
    (output / "server.log").write_text("server stopped\n", encoding="utf-8")
    inputs = output / "inputs"
    inputs.mkdir()
    input_rows = [
        {
            "request_id": "warmup",
            "prompt": "warmup",
            "prompt_tokens": 40,
            "output_tokens": 10,
            "block_tokens": 16,
            "eligible_reuse_tokens": 0,
            "phase": "warmup",
        },
        {
            "request_id": "score",
            "prompt": "score",
            "prompt_tokens": 40,
            "output_tokens": 10,
            "block_tokens": 16,
            "eligible_reuse_tokens": 0 if hit_rate is None else 32,
            "phase": "score",
        },
    ]
    _write_jsonl(inputs / "requests.jsonl", input_rows)
    input_manifest = {
        "point_id": point_id,
        "business_workload": {"catalog_id": scenario},
    }
    (inputs / "manifest.json").write_text(
        json.dumps(input_manifest, sort_keys=True),
        encoding="utf-8",
    )
    input_events = [{"event_id": "complete", "request_id": "score"}]
    _write_jsonl(inputs / "events.jsonl", input_events)
    process_identity = {
        "git_commit": "fixture",
        "git_dirty": False,
        "model_id": "shared-model",
        "server_port": 8000,
        "python_executable": "/fixture/python",
        "saver_metrics_module_path": "/fixture/saver/metrics.py",
        "saver_spec_module_path": "/fixture/saver/spec.py",
        "saver_manager_module_path": "/fixture/saver/manager.py",
        "saver_policy_module_path": "/fixture/saver/policy.py",
        "saver_repo_path": "/fixture/saver",
        "vllm_module_path": "/fixture/vllm/__init__.py",
        "vllm_offloading_scheduler_module_path": (
            "/fixture/vllm/offloading/scheduler.py"
        ),
        "vllm_offloading_worker_module_path": "/fixture/vllm/offloading/worker.py",
    }
    metric_events = [
        {
            "run_id": run_id,
            "role": "server",
            "pid": 1,
            "timestamp_ns": 1,
            "event": "process_start",
            **process_identity,
            "process_role": "scheduler",
            "process_rank": None,
            "process_world_size": None,
        },
        {
            "run_id": run_id,
            "role": "worker-r0",
            "pid": 2,
            "timestamp_ns": 1,
            "event": "process_start",
            **process_identity,
            "process_role": "worker",
            "process_rank": 0,
            "process_world_size": 1,
        },
        {
            "run_id": run_id,
            "role": "server",
            "pid": 1,
            "timestamp_ns": 2,
            "event": "native_request_terminal",
            "request_id": "warmup",
            "success": True,
        },
        {
            "run_id": run_id,
            "role": "server",
            "pid": 1,
            "timestamp_ns": 3,
            "event": "native_request_terminal",
            "request_id": "score",
            "success": True,
        },
    ]
    if latency_us is not None:
        key_sources = [
            {
                "key_id": "score:0",
                "logical_position": 0,
                "group_index": 0,
                "source": "cpu_primary",
                "external_kv_access_latency_us": latency_us,
            },
        ]
        if cached_tokens == 32:
            key_sources.append(
                {
                    "key_id": "score:1",
                    "logical_position": 1,
                    "group_index": 0,
                    "source": "cpu_primary",
                    "external_kv_access_latency_us": latency_us,
                }
            )
        physical_blocks = len(key_sources)
        physical_tokens = physical_blocks * 16
        metric_events.append(
            {
                "run_id": run_id,
                "role": "server",
                "pid": 1,
                "timestamp_ns": 4,
                "event": "external_gpu_load_completed",
                "request_id": "score",
                "success": True,
                "prefill_scope": "initial",
                "position_basis": "promotion_plan_prefix",
                "block_tokens": 16,
                "expected_kv_groups": 1,
                "key_source_classes": key_sources,
                "external_kv_access_batch_latency_us": latency_us
                * physical_blocks,
                "external_kv_access_latency_us": latency_us,
                "physical_key_blocks": physical_blocks,
                "physical_key_tokens": physical_tokens,
                "cpu_primary_physical_key_blocks": physical_blocks,
                "cpu_primary_physical_key_tokens": physical_tokens,
                "ssd_promotion_physical_key_blocks": 0,
                "ssd_promotion_physical_key_tokens": 0,
            }
        )
    metric_events.append(
        {
            "run_id": run_id,
            "role": "server",
            "pid": 1,
            "timestamp_ns": 5,
            "event": "native_run_quiescent",
            "success": True,
            "active_requests": 0,
            "transfer_jobs": 0,
            "tier_pending_jobs": 0,
            "primary_inflight_blocks": 0,
            "promotion_work": 0,
        }
    )
    _write_jsonl(events / f"{run_id}.scheduler.jsonl", metric_events)
    saver = aggregate_metrics(
        events,
        run_id,
        expected_recovery_scored_request_ids={"score"},
    )

    physical = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [row["cached_tokens"] for row in request_rows],
            "errors": [row["error"] for row in request_rows],
            "input_lens": [row["prompt_tokens"] for row in request_rows],
            "output_lens": [row["output_tokens"] for row in request_rows],
        },
        input_rows,
        saver,
    )
    scored = select_physical_prefix_reuse(
        physical, ("score",), window_id="all-scored-windows"
    )
    window_physical = select_physical_prefix_reuse(
        physical, ("score",), window_id="w01"
    )
    latency = build_native_external_kv_access_latency(
        input_rows, saver, request_ids=("score",)
    )
    registered_workload = {
        "schema_version": "saver.registered-native-workload.v1",
        "scenario_id": scenario,
        "point_id": point_id,
        "block_tokens": 16,
        "request_ids_by_window": {"w00": ["warmup"], "w01": ["score"]},
        "window_roles": {"w00": "warmup", "w01": "score"},
    }
    runtime_module_paths = {
        key: value
        for key, value in process_identity.items()
        if key not in {"git_commit", "git_dirty", "model_id", "server_port"}
    }
    environment = {"runtime_module_paths": runtime_module_paths}
    server_contract = {
        "port": 8000,
        "model_path": "shared-model",
        "served_model_name": "shared-model",
    }
    kv_cache_contract = {"fixture": "kv-cache"}
    ssd_filesystem = {"fixture": "ssd-filesystem"}
    client_contract = {"fixture": "client"}
    profile = {
        "schema_version": "saver.native-run-profile.v3",
        "model_path": "shared-model",
        "repo_path": "/fixture/saver",
        "served_model_name": "shared-model",
        "worker_world_size": 1,
        "git_commit": "fixture",
        "git_dirty": False,
        "server_port": 8000,
        "resource_sample_interval_s": 1.0,
    }
    measurement = {
        "schema_version": "saver.native-workload-measurement.v1",
        "block_tokens": 16,
        "scored_request_count": 1,
    }
    arm = arm_by_id(arm_id)
    run_contract = {
        "schema_version": "saver.native-run-contract.v3",
        "benchmark_arm_id": arm_id,
        "benchmark_arm_contract": arm.contract(),
        "run_profile": profile,
        "scenario_id": scenario,
        "point_id": point_id,
        "axis_selection": {
            "tier_profile_id": "tier-b16-g160-c192-s224",
            "working_set_blocks": working_set,
            "context_limit": 8192,
            "trace_request_count": 2,
            "pressure_intensity": 1.0,
        },
        "reportable": True,
    }
    for field in ARM_RUN_FIELDS:
        value = arm.contract()[field]
        run_contract[field] = list(value) if isinstance(value, tuple) else value
    result_path = output / "result.json"
    result = {
        "schema_version": "saver.native-run.v3",
        "arm_id": arm_id,
        "registered_workload": registered_workload,
        "input_event_count": len(input_events),
        "event_barrier": {
            "schema_version": "saver.native-event-barrier.v1",
            "valid": True,
            "request_count": len(request_rows),
            "terminal_request_ids": saver["native_request_terminals"][
                "request_ids"
            ],
            "raw_terminal_request_ids": saver["native_request_terminals"][
                "request_ids"
            ],
            "quiescence": saver["native_run_quiescence"],
            "event_namespace": "events",
            "probe_namespace": "runtime-events-after-formal-cut",
        },
        "server_process_identity": {
            "schema_version": "saver.native-server-process-identity.v2",
            "valid": True,
            "expected": {
                "commit": "fixture",
                "dirty": False,
                "model_id": "shared-model",
                "server_port": 8000,
                **runtime_module_paths,
            },
            "observed": saver["identity"],
        },
        "git": {"commit": "fixture", "dirty": False},
        "profile_evidence": {
            "environment": environment,
            "server_contract": server_contract,
            "kv_cache_contract": kv_cache_contract,
            "ssd_filesystem": ssd_filesystem,
            "client_contract": client_contract,
        },
        "run_profile": profile,
        "tokenized_trace_measurement": measurement,
        "run_contract": run_contract,
        "correctness_contract": {
            "registered_workload": registered_workload,
            "run_profile": profile,
            "tokenized_trace_measurement": measurement,
        },
        "workload_contract": {
            "schema_version": "saver.business-workload-contract.v3",
            "catalog_id": scenario,
            "reportable": True,
            "benchmark_arms": benchmark_arm_registry_payload(),
            "axis_selection": {
                "tier_profile_id": "tier-b16-g160-c192-s224",
                "working_set_blocks": working_set,
                "context_limit": 8192,
                "trace_request_count": 2,
                "pressure_intensity": 1.0,
            },
            "static_eligibility": {
                "reusable_working_set_blocks": working_set,
            },
            "working_set_grid": {
                "sweep_points": [
                    {"working_set_blocks": value} for value in _SWEEP
                ]
            },
        },
        "requests": {
            "total": 2,
            "successful": 2,
            "failed": 0,
            "duration_s": duration,
            "request_throughput": 2 / duration,
            "input_token_throughput": 80 / duration,
            "output_token_throughput": 20 / duration,
            "successful_input_tokens": 80,
            "successful_output_tokens": 20,
            "successful_total_tokens": 100,
            "total_token_throughput": throughput,
        },
        "scored_requests": {
            "total": 1,
            "successful": 1,
            "failed": 0,
            "duration_s": duration,
            "request_throughput": 1 / duration,
            "input_token_throughput": 40 / duration,
            "output_token_throughput": 10 / duration,
            "total_token_throughput": 50 / duration,
            "successful_input_tokens": 40,
            "successful_output_tokens": 10,
            "successful_total_tokens": 50,
        },
        "throughput": {
            "headline": 50 / duration,
            "headline_window": "all-scored-windows",
            "all_formal_auxiliary": throughput,
        },
        "physical_prefix_reuse": physical,
        "scored_physical_prefix_reuse": scored,
        "scored_external_kv_access_latency_us": latency,
        "scored_windows": {
            "w01": {
                "request_ids": ["score"],
                "requests": {
                    "total": 1,
                    "successful": 1,
                    "failed": 0,
                    "duration_s": duration,
                    "total_token_throughput": 50 / duration,
                    "mean_ttft_ms": 10.0,
                },
                "physical_prefix_reuse": window_physical,
                "external_kv_access_latency_us": latency,
            }
        },
        "output_qualification": {"required": False, "valid": True},
        "resources": summarize_resource_samples(
            _resource_samples(), interval_s=1.0
        ),
        "saver": saver,
        "artifacts": {
            "input_snapshot": str(inputs.resolve()),
            "trace": str((inputs / "requests.jsonl").resolve()),
            "manifest": str((inputs / "manifest.json").resolve()),
            "input_events": str((inputs / "events.jsonl").resolve()),
            "requests": str((output / "requests.jsonl").resolve()),
            "resource_samples": str(
                (output / "resource-samples.jsonl").resolve()
            ),
            "events": str(events.resolve()),
            "server_log": str((output / "server.log").resolve()),
            "result": str(result_path.resolve()),
        },
    }
    _write_jsonl(output / "resource-samples.jsonl", _resource_samples())
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return NativeResult(result_path)


def _rewrite_result(result_path: Path, result: dict) -> NativeResult:
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return NativeResult(result_path)


@pytest.fixture(scope="module")
def complete_matrix(tmp_path_factory) -> list[NativeResult]:
    root = tmp_path_factory.mktemp("scorecard-matrix")
    specs: list[NativeResult] = []
    for scenario in EXPECTED_SCENARIOS:
        for working_set in _SWEEP:
            for arm_id in _ARMS:
                hit = (
                    None
                    if scenario == "guardrail-seeded-no-reuse"
                    else 0.50
                    if arm_id == "regret2_two" and working_set >= 592
                    else 1.00
                )
                throughput = {
                    "lru": 100.0,
                    "regret2_two": 90.0,
                }[arm_id]
                latency = (
                    None
                    if scenario == "guardrail-seeded-no-reuse"
                    else {"lru": 10.0, "regret2_two": 11.0}[arm_id]
                )
                specs.append(
                    _native_run(
                        root,
                        scenario=scenario,
                        working_set=working_set,
                        arm_id=arm_id,
                        hit_rate=hit,
                        throughput=throughput,
                        latency_us=latency,
                    )
                )
    return specs


def test_complete_scorecard_reports_five_metrics_per_scenario_without_averaging(
    complete_matrix,
):
    scorecard = build_business_scorecard(complete_matrix)

    assert scorecard["valid"] is True
    assert scorecard["scenario_order"] == list(EXPECTED_SCENARIOS)
    assert scorecard["cross_scenario_averaging_allowed"] is False
    assert scorecard["active_kv_track_included"] is False
    group = scorecard["scenarios"]["longdoc"]["groups"][0]
    capacity = group["cross_request_effective_context"]
    assert capacity["absolute"] == {
        "lru": 704,
        "regret2_two": 576,
    }
    assert capacity["vs_lru_factor"]["regret2_two"] == pytest.approx(
        576 / 704
    )
    point = group["points"][0]
    assert point["cache_hit_rate"]["absolute"]["regret2_two"] == 1.0
    assert point["total_token_throughput"]["vs_lru_relative"][
        "regret2_two"
    ] == pytest.approx(-0.10)
    assert point["external_kv_access_latency"]["absolute"][
        "regret2_two"
    ] == 11.0
    trajectory = point["adaptation_trajectory"]["w01"]
    assert trajectory["cache_hit_rate"]["absolute"]["regret2_two"] == 1.0
    assert trajectory["total_token_throughput"]["vs_lru_relative"][
        "regret2_two"
    ] == pytest.approx(-0.10)
    assert trajectory["mean_ttft"]["absolute"]["lru"] == 10.0
    assert point["resource_usage"]["rss_peak_bytes"]["absolute"]["lru"] == 1024

    no_reuse = scorecard["scenarios"]["guardrail-seeded-no-reuse"]["groups"][0]
    assert no_reuse["cross_request_effective_context"]["absolute"] == {
        arm: None for arm in _ARMS
    }
    assert no_reuse["points"][0]["cache_hit_rate"]["absolute"]["lru"] is None


def test_capacity_boundary_requires_continuous_pass_not_later_recovery(
    complete_matrix,
):
    scorecard = build_business_scorecard(complete_matrix)
    group = scorecard["scenarios"]["longdoc"]["groups"][0]

    failed = next(
        point for point in group["points"] if point["working_set_blocks"] == 592
    )
    assert failed["runtime_qualification"]["regret2_two"]["passed"] is False
    assert "continuous_prefix_reuse_below_threshold" in failed[
        "runtime_qualification"
    ]["regret2_two"]["reasons"]
    assert group["cross_request_effective_context"]["absolute"]["regret2_two"] == 576


def test_exact_suite_requires_every_registered_scenario(complete_matrix):
    missing_scenario = [
        spec
        for spec in complete_matrix
        if "guardrail-seeded-no-reuse" not in spec.result_path.parts
    ]
    with pytest.raises(ValueError, match="scenario mismatch"):
        build_business_scorecard(missing_scenario)


def test_recomputed_request_metric_rejects_false_summary(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    result["requests"]["total_token_throughput"] = 9999.0
    with pytest.raises(ValueError, match="not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_recomputed_physical_metric_rejects_false_summary(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    result["physical_prefix_reuse"]["per_request"][1][
        "gpu_local_prefix_tokens"
    ] = 16

    with pytest.raises(ValueError, match="physical metric is not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_recomputed_resources_rejects_false_summary(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    result["resources"]["process_tree"]["rss_peak_bytes"] = 999_999

    with pytest.raises(ValueError, match="resources are not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_non_integer_quiescence_is_rejected(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    event_path = next((spec.result_path.parent / "events").glob("*.jsonl"))
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    quiescence_event = next(
        event for event in events if event["event"] == "native_run_quiescent"
    )
    quiescence_event["promotion_work"] = False
    _write_jsonl(event_path, events)

    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    saver = aggregate_metrics(
        event_path.parent,
        result["saver"]["metrics_run_id"],
        expected_recovery_scored_request_ids={"score"},
        expected_worker_world_size=1,
    )
    result["saver"] = saver
    result["event_barrier"]["quiescence"] = saver["native_run_quiescence"]
    result["server_process_identity"]["observed"] = saver["identity"]

    with pytest.raises(ValueError, match="event barrier is not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_uniform_worker_module_path_mismatch_is_rejected(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    event_path = next((spec.result_path.parent / "events").glob("*.jsonl"))
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    for event in events:
        if event["event"] == "process_start":
            event["saver_policy_module_path"] = "/different/policy.py"
    _write_jsonl(event_path, events)

    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    saver = aggregate_metrics(
        event_path.parent,
        result["saver"]["metrics_run_id"],
        expected_recovery_scored_request_ids={"score"},
        expected_worker_world_size=1,
    )
    result["saver"] = saver
    process_identity = result["server_process_identity"]
    process_identity["observed"] = saver["identity"]

    with pytest.raises(
        ValueError, match="server process identity is not reproducible"
    ):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


@pytest.mark.parametrize("forgery", ("port", "git"))
def test_uniform_process_field_mismatch_is_rejected(
    tmp_path, forgery
):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        working_set=128,
        arm_id="lru",
        hit_rate=1.0,
        throughput=100.0,
        latency_us=10.0,
    )
    event_path = next((spec.result_path.parent / "events").glob("*.jsonl"))
    events = [json.loads(line) for line in event_path.read_text().splitlines()]
    for event in events:
        if event["event"] != "process_start":
            continue
        if forgery == "port":
            event["server_port"] = 9001
        else:
            event["git_commit"] = "forged-commit"
            event["git_dirty"] = True
    _write_jsonl(event_path, events)

    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    saver = aggregate_metrics(
        event_path.parent,
        result["saver"]["metrics_run_id"],
        expected_recovery_scored_request_ids={"score"},
        expected_worker_world_size=1,
    )
    result["saver"] = saver
    process_identity = result["server_process_identity"]
    process_identity["observed"] = saver["identity"]
    if forgery == "port":
        process_identity["expected"]["server_port"] = 9001
        result["profile_evidence"]["server_contract"]["port"] = 9001
    else:
        process_identity["expected"]["commit"] = "forged-commit"
        process_identity["expected"]["dirty"] = True
        result["git"] = {"commit": "forged-commit", "dirty": True}

    with pytest.raises(
        ValueError, match="server process identity is not reproducible"
    ):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])
