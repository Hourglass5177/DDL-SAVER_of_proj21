from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from src.integration.vllm.offloading.metrics import aggregate_metrics
from src.runtime.adaptive_metrics import (
    build_api_physical_prefix_reuse,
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
    STRATEGIES,
    NativeResult,
    build_business_scorecard,
)
from src.runtime.system_metrics import summarize_resource_samples

_CAPACITY_AXIS = (144, 160, 176, 336, 352, 368, 560, 576, 592, 704)
_SYSTEMS = STRATEGIES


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


def _summary(rows: list[dict]) -> dict[str, float | int]:
    successful = [row for row in rows if row["success"] is True]
    duration = max(
        max(float(row["finished"]) for row in rows)
        - min(float(row["started"]) for row in rows),
        1e-9,
    )
    input_tokens = sum(int(row["prompt_tokens"]) for row in successful)
    output_tokens = sum(int(row["output_tokens"]) for row in successful)
    total_tokens = input_tokens + output_tokens
    return {
        "total": len(rows),
        "successful": len(successful),
        "failed": len(rows) - len(successful),
        "duration_s": duration,
        "request_throughput": len(successful) / duration,
        "input_token_throughput": input_tokens / duration,
        "output_token_throughput": output_tokens / duration,
        "successful_input_tokens": input_tokens,
        "successful_output_tokens": output_tokens,
        "successful_total_tokens": total_tokens,
        "total_token_throughput": total_tokens / duration,
    }


def _native_run(
    root: Path,
    *,
    scenario: str,
    arm_id: str,
    capacity_axis: tuple[int, ...] = _CAPACITY_AXIS,
    hit_rates: Sequence[float | None] | None = None,
    throughput: float = 100.0,
    latency_us: float | None = None,
    working_set: int | None = None,
    hit_rate: float | None = None,
) -> NativeResult:
    if working_set is not None:
        capacity_axis = (working_set,)
        hit_rates = (hit_rate,)
    if hit_rates is None or len(hit_rates) != len(capacity_axis):
        raise ValueError("fixture capacity axis and hit rates must align")

    backend = arm_by_id(arm_id).contract()["backend"]
    point_id = f"{scenario}-progressive"
    output = root / scenario / point_id / arm_id
    events = output / "events"
    events.mkdir(parents=True)
    run_id = f"fixture-{scenario}-{arm_id}"
    window_ids = tuple(f"w{index:02d}" for index in range(1, len(capacity_axis) + 1))
    score_ids = tuple(f"score-{window_id}" for window_id in window_ids)

    request_rows = [
        {
            "request_id": "warmup",
            "success": True,
            "error": "",
            "prompt_tokens": 16,
            "output_tokens": 10,
            "cached_tokens": 0,
            "slo_ttft_s": 0.01,
            "started": 0.0,
            "finished": 0.01,
        }
    ]
    input_rows = [
        {
            "request_id": "warmup",
            "prompt": "warmup",
            "prompt_tokens": 16,
            "output_tokens": 10,
            "block_tokens": 16,
            "eligible_reuse_tokens": 0,
            "phase": "warmup",
        }
    ]
    for window_id, request_id, working_set, rate in zip(
        window_ids, score_ids, capacity_axis, hit_rates
    ):
        prompt_tokens = working_set * 16
        eligible_tokens = 0 if rate is None else prompt_tokens
        cached_tokens = (
            0
            if rate is None
            else round(rate * eligible_tokens / 16) * 16
        )
        duration = (prompt_tokens + 10) / throughput
        request_rows.append(
            {
                "request_id": request_id,
                "success": True,
                "error": "",
                "prompt_tokens": prompt_tokens,
                "output_tokens": 10,
                "cached_tokens": cached_tokens,
                "slo_ttft_s": 0.01,
                "started": 0.0,
                "finished": duration,
            }
        )
        input_rows.append(
            {
                "request_id": request_id,
                "prompt": request_id,
                "prompt_tokens": prompt_tokens,
                "output_tokens": 10,
                "block_tokens": 16,
                "eligible_reuse_tokens": eligible_tokens,
                "phase": window_id,
            }
        )

    _write_jsonl(output / "requests.jsonl", request_rows)
    (output / "server.log").write_text("server stopped\n", encoding="utf-8")
    inputs = output / "inputs"
    inputs.mkdir()
    _write_jsonl(inputs / "requests.jsonl", input_rows)
    input_manifest = {
        "point_id": point_id,
        "business_workload": {"catalog_id": scenario},
    }
    (inputs / "manifest.json").write_text(
        json.dumps(input_manifest, sort_keys=True),
        encoding="utf-8",
    )
    input_events = [
        {"event_id": "complete", "request_id": row["request_id"]}
        for row in request_rows
    ]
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
    ]
    for index, row in enumerate(request_rows, start=2):
        metric_events.append(
            {
                "run_id": run_id,
                "role": "server",
                "pid": 1,
                "timestamp_ns": index,
                "event": "native_request_terminal",
                "request_id": row["request_id"],
                "success": True,
                "initial_gpu_prefix_blocks": 0,
            }
        )

    for row in request_rows[1:]:
        cached_tokens = int(row["cached_tokens"])
        if backend != "saver" or latency_us is None or cached_tokens == 0:
            continue
        physical_blocks = cached_tokens // 16
        key_sources = [
            {
                "key_id": f"{row['request_id']}:{position}",
                "logical_position": position,
                "group_index": 0,
                "source": "cpu_primary",
                "external_kv_access_latency_us": latency_us,
            }
            for position in range(physical_blocks)
        ]
        metric_events.append(
            {
                "run_id": run_id,
                "role": "server",
                "pid": 1,
                "timestamp_ns": 100 + len(metric_events),
                "event": "external_gpu_load_completed",
                "request_id": row["request_id"],
                "success": True,
                "prefill_scope": "initial",
                "position_basis": "promotion_plan_prefix",
                "block_tokens": 16,
                "expected_kv_groups": 1,
                "key_source_classes": key_sources,
                "external_kv_access_batch_latency_us": latency_us * physical_blocks,
                "external_kv_access_latency_us": latency_us,
                "physical_key_blocks": physical_blocks,
                "physical_key_tokens": cached_tokens,
                "cpu_primary_physical_key_blocks": physical_blocks,
                "cpu_primary_physical_key_tokens": cached_tokens,
                "ssd_promotion_physical_key_blocks": 0,
                "ssd_promotion_physical_key_tokens": 0,
            }
        )
    metric_events.append(
        {
            "run_id": run_id,
            "role": "server",
            "pid": 1,
            "timestamp_ns": 1000,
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
    saver = aggregate_metrics(events, run_id)

    raw = {
        "cached_tokens": [row["cached_tokens"] for row in request_rows],
        "errors": [row["error"] for row in request_rows],
        "input_lens": [row["prompt_tokens"] for row in request_rows],
        "output_lens": [row["output_tokens"] for row in request_rows],
    }
    physical = (
        build_native_physical_prefix_reuse(raw, input_rows, saver)
        if backend == "saver"
        else build_api_physical_prefix_reuse(raw, input_rows)
    )
    scored = select_physical_prefix_reuse(
        physical, score_ids, window_id="all-scored-windows"
    )
    latency = build_native_external_kv_access_latency(
        input_rows, saver, request_ids=score_ids
    )
    registered_workload = {
        "schema_version": "saver.registered-native-workload.v1",
        "scenario_id": scenario,
        "point_id": point_id,
        "block_tokens": 16,
        "request_ids_by_window": {
            "w00": ["warmup"],
            **{
                window_id: [request_id]
                for window_id, request_id in zip(window_ids, score_ids)
            },
        },
        "window_roles": {
            "w00": "warmup",
            **{window_id: "score" for window_id in window_ids},
        },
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
        "scored_request_count": len(score_ids),
    }
    arm = arm_by_id(arm_id)
    axis_selection = {
        "tier_profile_id": "tier-b16-g160-c192-s224",
        "working_set_blocks": capacity_axis[-1],
        "context_limit": 8192,
        "trace_request_count": len(request_rows),
        "pressure_intensity": 1.0,
    }
    run_contract = {
        "schema_version": "saver.native-run-contract.v3",
        "benchmark_arm_id": arm_id,
        "benchmark_arm_contract": arm.contract(),
        "run_profile": profile,
        "scenario_id": scenario,
        "point_id": point_id,
        "axis_selection": axis_selection,
        "reportable": True,
    }
    for field in ARM_RUN_FIELDS:
        value = arm.contract()[field]
        run_contract[field] = list(value) if isinstance(value, tuple) else value

    request_summary = _summary(request_rows)
    scored_rows = request_rows[1:]
    scored_summary = _summary(scored_rows)
    scored_windows = {}
    for window_id, request_id in zip(window_ids, score_ids):
        row = next(item for item in scored_rows if item["request_id"] == request_id)
        window_latency = build_native_external_kv_access_latency(
            input_rows, saver, request_ids=(request_id,)
        )
        scored_windows[window_id] = {
            "request_ids": [request_id],
            "requests": {
                "total": 1,
                "successful": 1,
                "failed": 0,
                "duration_s": row["finished"] - row["started"],
                "total_token_throughput": (
                    row["prompt_tokens"] + row["output_tokens"]
                )
                / (row["finished"] - row["started"]),
                "mean_ttft_ms": row["slo_ttft_s"] * 1000.0,
            },
            "physical_prefix_reuse": select_physical_prefix_reuse(
                physical, (request_id,), window_id=window_id
            ),
            "external_kv_access_latency_us": window_latency,
        }

    event_barrier = (
        {
            "schema_version": "saver.native-event-barrier.v1",
            "valid": True,
            "request_count": len(request_rows),
            "terminal_request_ids": saver["native_request_terminals"]["request_ids"],
            "raw_terminal_request_ids": saver["native_request_terminals"][
                "request_ids"
            ],
            "quiescence": saver["native_run_quiescence"],
            "event_namespace": "events",
            "probe_namespace": "runtime-events-after-formal-cut",
        }
        if backend == "saver"
        else {
            "schema_version": "saver.client-completion-barrier.v1",
            "valid": True,
            "terminal_request_ids": [row["request_id"] for row in request_rows],
        }
    )
    result_path = output / "result.json"
    result = {
        "schema_version": "saver.native-run.v3",
        "arm_id": arm_id,
        "backend": backend,
        "registered_workload": registered_workload,
        "input_event_count": len(input_events),
        "event_barrier": event_barrier,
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
            "kv_cache_contract": {"fixture": "kv-cache"},
            "ssd_filesystem": {"fixture": "ssd-filesystem"},
            "client_contract": {"fixture": "client"},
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
            "axis_selection": axis_selection,
            "static_eligibility": {
                "reusable_working_set_blocks": capacity_axis[-1],
            },
            "working_set": {
                "progressive_reusable_blocks_by_window": {
                    window_id: working_set
                    for window_id, working_set in zip(window_ids, capacity_axis)
                }
            },
            "working_set_grid": {
                "sweep_points": [
                    {"working_set_blocks": value} for value in capacity_axis
                ]
            },
        },
        "requests": request_summary,
        "scored_requests": scored_summary,
        "throughput": {
            "headline": scored_summary["total_token_throughput"],
            "headline_window": "all-scored-windows",
            "all_formal_auxiliary": request_summary["total_token_throughput"],
        },
        "physical_prefix_reuse": physical,
        "scored_physical_prefix_reuse": scored,
        "scored_external_kv_access_latency_us": latency,
        "scored_windows": scored_windows,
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
        is_no_reuse = scenario == "guardrail-seeded-no-reuse"
        for arm_id in _SYSTEMS:
            if is_no_reuse:
                hit_rates = (None,) * len(_CAPACITY_AXIS)
            elif arm_id == "native":
                hit_rates = (0.0,) * len(_CAPACITY_AXIS)
            elif arm_id in {"vllm_apc", "lmcache"}:
                hit_rates = (1.0,) * len(_CAPACITY_AXIS)
            else:
                hit_rates = tuple(
                    1.0 if working_set < 592 else 0.50
                    for working_set in _CAPACITY_AXIS
                )
            specs.append(
                _native_run(
                    root,
                    scenario=scenario,
                    arm_id=arm_id,
                    hit_rates=hit_rates,
                    throughput={
                        "native": 100.0,
                        "vllm_apc": 100.0,
                        "lmcache": 95.0,
                        "saver": 90.0,
                    }[arm_id],
                    latency_us=(
                        None if is_no_reuse or arm_id != "saver" else 11.0
                    ),
                )
            )
    return specs


def test_complete_scorecard_reports_four_systems_on_one_progressive_axis(
    complete_matrix,
):
    scorecard = build_business_scorecard(complete_matrix)

    assert scorecard["valid"] is True
    assert scorecard["scenario_order"] == list(EXPECTED_SCENARIOS)
    assert scorecard["strategy_order"] == list(_SYSTEMS)
    assert len(complete_matrix) == len(EXPECTED_SCENARIOS) * len(_SYSTEMS)
    assert scorecard["cross_scenario_averaging_allowed"] is False
    assert scorecard["active_kv_track_included"] is False

    group = scorecard["scenarios"]["longdoc"]["groups"][0]
    assert group["capacity_axis"] == "progressive_scored_windows"
    assert [window["working_set_blocks"] for window in group["windows"]] == list(
        _CAPACITY_AXIS
    )
    capacity = group["cross_request_effective_context"]
    assert capacity["absolute"] == {
        "saver": pytest.approx(576.0),
        "lmcache": pytest.approx(704.0),
        "vllm_apc": pytest.approx(704.0),
        "native": None,
    }
    assert "vs_lru_factor" not in capacity
    assert capacity["vs_vllm_apc_factor"]["vllm_apc"] == pytest.approx(1.0)
    assert capacity["vs_vllm_apc_factor"]["saver"] == pytest.approx(
        576 / 704
    )
    assert group["service_qualified_capacity"]["absolute"] == {
        "saver": 576,
        "lmcache": 704,
        "vllm_apc": 704,
        "native": None,
    }

    first_window = group["windows"][0]
    assert first_window["cache_hit_rate"]["absolute"] == {
        "native": 0.0,
        "vllm_apc": 1.0,
        "lmcache": 1.0,
        "saver": 1.0,
    }
    assert first_window["total_token_throughput"]["vs_vllm_apc_relative"][
        "saver"
    ] == pytest.approx(-0.10)
    assert first_window["external_kv_access_latency"]["absolute"]["saver"] == 11.0
    assert first_window["mean_ttft"]["absolute"]["vllm_apc"] == 10.0
    assert (
        group["resource_usage"]["rss_peak_bytes"]["absolute"]["vllm_apc"]
        == 1024
    )

    no_reuse = scorecard["scenarios"]["guardrail-seeded-no-reuse"]["groups"][0]
    assert no_reuse["cross_request_effective_context"]["absolute"] == {
        system: None for system in _SYSTEMS
    }
    assert no_reuse["windows"][0]["cache_hit_rate"]["absolute"] == {
        system: None for system in _SYSTEMS
    }


def test_capacity_boundary_requires_continuous_pass_not_later_recovery(
    complete_matrix,
):
    scorecard = build_business_scorecard(complete_matrix)
    group = scorecard["scenarios"]["longdoc"]["groups"][0]

    failed = next(
        window for window in group["windows"] if window["working_set_blocks"] == 592
    )
    assert failed["runtime_qualification"]["saver"]["passed"] is False
    assert "continuous_prefix_reuse_below_threshold" in failed[
        "runtime_qualification"
    ]["saver"]["reasons"]
    assert group["service_qualified_capacity"]["absolute"] == {
        "saver": 576,
        "lmcache": 704,
        "vllm_apc": 704,
        "native": None,
    }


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
        arm_id="vllm_apc",
        working_set=128,
        hit_rate=1.0,
        throughput=100.0,
        latency_us=None,
    )
    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    result["requests"]["total_token_throughput"] = 9999.0
    with pytest.raises(ValueError, match="not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_recomputed_physical_metric_rejects_false_summary(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        arm_id="vllm_apc",
        working_set=128,
        hit_rate=1.0,
        throughput=100.0,
        latency_us=None,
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
        arm_id="vllm_apc",
        working_set=128,
        hit_rate=1.0,
        throughput=100.0,
        latency_us=None,
    )
    result = json.loads(spec.result_path.read_text(encoding="utf-8"))
    result["resources"]["process_tree"]["rss_peak_bytes"] = 999_999

    with pytest.raises(ValueError, match="resources are not reproducible"):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


def test_non_integer_quiescence_is_rejected(tmp_path):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        arm_id="saver",
        working_set=128,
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
        arm_id="saver",
        working_set=128,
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
        expected_worker_world_size=1,
    )
    result["saver"] = saver
    result["server_process_identity"]["observed"] = saver["identity"]

    with pytest.raises(
        ValueError, match="server process identity is not reproducible"
    ):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])


@pytest.mark.parametrize("forgery", ("port", "git"))
def test_uniform_process_field_mismatch_is_rejected(tmp_path, forgery):
    spec = _native_run(
        tmp_path,
        scenario="longdoc",
        arm_id="saver",
        working_set=128,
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
        expected_worker_world_size=1,
    )
    result["saver"] = saver
    result["server_process_identity"]["observed"] = saver["identity"]
    if forgery == "port":
        result["server_process_identity"]["expected"]["server_port"] = 9001
        result["profile_evidence"]["server_contract"]["port"] = 9001
    else:
        result["server_process_identity"]["expected"]["commit"] = "forged-commit"
        result["server_process_identity"]["expected"]["dirty"] = True
        result["git"] = {"commit": "forged-commit", "dirty": True}

    with pytest.raises(
        ValueError, match="server process identity is not reproducible"
    ):
        build_business_scorecard([_rewrite_result(spec.result_path, result)])
