"""8+2 scorecards recomputed from native result artifacts."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.workload_generation import (
    BUSINESS_GUARDRAIL_IDS,
    BUSINESS_SCENARIO_IDS,
    TIER_PROFILE_REGISTRY,
)

from .adaptive_metrics import (
    build_api_physical_prefix_reuse,
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
    resolve_canonical_request_id,
    select_physical_prefix_reuse,
)
from .benchmark_arms import (
    BENCHMARK_ARMS,
    validate_benchmark_arm_registry,
    validate_bound_arm,
)
from .system_metrics import summarize_resource_samples

SCORECARD_SCHEMA_VERSION = "saver.business-scenario-scorecard.v4"
STRATEGIES = ("saver", "lmcache", "vllm_apc", "native")
EXPECTED_SCENARIOS = (*BUSINESS_SCENARIO_IDS, *BUSINESS_GUARDRAIL_IDS)

# Pre-registered capacity qualification.  The primary objective is continuous
# physical prefix survival.  Throughput and external access latency are lower
# priority guardrails, not alternate objectives.
MIN_CONTINUOUS_PREFIX_REUSE_RATE = 0.80
MIN_THROUGHPUT_VS_APC = 0.85
MAX_MEAN_TTFT_VS_APC = 1.50

_GROUP_FIELDS = (
    "tier_profile_id",
    "context_limit",
    "trace_request_count",
    "pressure_intensity",
)
_MATRIX_PROFILE_FIELDS = (
    "schema_version",
    "model_path",
    "repo_path",
    "git_commit",
    "git_dirty",
    "vllm_version",
    "gpu_blocks",
    "cpu_bytes",
    "ssd_bytes",
    "logical_block_bytes",
    "block_tokens",
    "max_concurrency",
    "worker_world_size",
    "gpu_memory_utilization",
    "served_model_name",
    "store_admission_mode",
)
_RESOURCE_PATHS = {
    "cpu_cores_mean": ("process_tree", "cpu_cores_mean"),
    "rss_peak_bytes": ("process_tree", "rss_peak_bytes"),
    "process_read_bytes": ("process_tree", "read_bytes"),
    "process_write_bytes": ("process_tree", "write_bytes"),
    "gpu_memory_peak_bytes": ("gpu_process_memory", "memory_peak_bytes"),
    "ssd_allocated_peak_bytes": (
        "storage_footprint",
        "allocated_peak_bytes",
    ),
    "ssd_allocated_delta_bytes": (
        "storage_footprint",
        "allocated_delta_bytes",
    ),
}


@dataclass(frozen=True)
class NativeResult:
    result_path: Path

    def validate(self) -> None:
        if self.result_path.name != "result.json":
            raise ValueError("native result path must name result.json")


@dataclass(frozen=True)
class _Run:
    spec: NativeResult
    result: dict[str, Any]
    scenario_id: str
    point_id: str
    arm_id: str
    selection: dict[str, Any]
    workload_contract: dict[str, Any]

    @property
    def group_key(self) -> tuple[Any, ...]:
        return (self.scenario_id, *(self.selection[field] for field in _GROUP_FIELDS))

    @property
    def working_set_blocks(self) -> int:
        return int(self.selection["working_set_blocks"])

    @property
    def reusable_working_set_blocks(self) -> int:
        return int(
            self.workload_contract["static_eligibility"][
                "reusable_working_set_blocks"
            ]
        )


def _finite_number(value: Any, *, nonnegative: bool = True) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and (not nonnegative or float(value) >= 0.0)
    )


def _nested(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _read_jsonl_artifact(path: Path, *, label: str) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} artifact is not valid JSONL") from exc
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{label} artifact is invalid")
    return rows


def _read_request_artifact(result_path: Path) -> list[dict[str, Any]]:
    return _read_jsonl_artifact(
        result_path.parent / "requests.jsonl", label="native request"
    )


def _verify_non_saver_metrics(
    payload: Mapping[str, Any],
    request_rows: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
    scored_ids: list[Any],
    ids_by_window: Mapping[str, Any],
    roles: Mapping[str, Any],
    *,
    result_path: Path,
) -> None:
    raw = {
        "cached_tokens": [row.get("cached_tokens") for row in request_rows],
        "errors": [row.get("error") for row in request_rows],
        "input_lens": [row.get("prompt_tokens") for row in request_rows],
        "output_lens": [row.get("output_tokens") for row in request_rows],
    }
    physical = build_api_physical_prefix_reuse(raw, input_rows)
    if physical != payload.get("physical_prefix_reuse"):
        raise ValueError("system physical metric is not reproducible from API evidence")
    if select_physical_prefix_reuse(
        physical, tuple(map(str, scored_ids)), window_id="all-scored-windows"
    ) != payload.get("scored_physical_prefix_reuse"):
        raise ValueError("system scored physical metric is not reproducible")
    windows = payload.get("scored_windows")
    if not isinstance(windows, Mapping):
        raise TypeError("system scored windows are missing")
    for window_id, request_ids in ids_by_window.items():
        if roles.get(window_id) != "score":
            continue
        window = windows.get(window_id)
        if not isinstance(window, Mapping) or window.get("request_ids") != request_ids:
            raise ValueError("system scored-window IDs differ")
        if window.get("physical_prefix_reuse") != select_physical_prefix_reuse(
            physical, tuple(map(str, request_ids)), window_id=str(window_id)
        ):
            raise ValueError("system window physical metric is not reproducible")
    resource_interval = _nested(payload, ("run_profile", "resource_sample_interval_s"))
    samples = _read_jsonl_artifact(
        result_path.parent / "resource-samples.jsonl", label="native resource sample"
    )
    if summarize_resource_samples(samples, interval_s=float(resource_interval)) != payload.get(
        "resources"
    ):
        raise ValueError("system resources are not reproducible")
    barrier = payload.get("event_barrier")
    if (
        not isinstance(barrier, Mapping)
        or barrier.get("schema_version") != "saver.client-completion-barrier.v1"
        or barrier.get("valid") is not True
        or barrier.get("terminal_request_ids")
        != [row.get("request_id") for row in request_rows]
    ):
        raise ValueError("system client completion barrier is invalid")
    output = payload.get("output_qualification")
    if not isinstance(output, Mapping) or output.get("valid") is not True:
        raise ValueError("system output qualification is invalid")


def _verify_derived_metrics(
    payload: Mapping[str, Any],
    request_rows: list[dict[str, Any]],
    *,
    result_path: Path,
) -> None:
    request_summary = payload.get("requests")
    if not isinstance(request_summary, Mapping):
        raise TypeError("native request summary is missing")
    request_ids = [row.get("request_id") for row in request_rows]
    if (
        any(not isinstance(request_id, str) or not request_id for request_id in request_ids)
        or len(request_ids) != len(set(request_ids))
    ):
        raise ValueError("native request IDs are invalid")
    if any(
        not _finite_number(row.get(field))
        for row in request_rows
        for field in ("started", "finished")
    ) or any(float(row["finished"]) < float(row["started"]) for row in request_rows):
        raise ValueError("native request timing is invalid")
    if any(
        isinstance(row.get(field), bool)
        or not isinstance(row.get(field), int)
        or int(row[field]) < 0
        for row in request_rows
        for field in ("prompt_tokens", "output_tokens")
    ):
        raise ValueError("native request token counts are invalid")
    successful = [row for row in request_rows if row.get("success") is True]
    first = min(float(row["started"]) for row in request_rows)
    last = max(float(row["finished"]) for row in request_rows)
    duration = max(last - first, 1e-9)
    input_tokens = sum(int(row.get("prompt_tokens", 0) or 0) for row in successful)
    output_tokens = sum(int(row.get("output_tokens", 0) or 0) for row in successful)
    total_tokens = input_tokens + output_tokens
    expected = {
        "total": len(request_rows),
        "successful": len(successful),
        "failed": len(request_rows) - len(successful),
        "duration_s": duration,
        "request_throughput": len(successful) / duration,
        "input_token_throughput": input_tokens / duration,
        "output_token_throughput": output_tokens / duration,
        "successful_input_tokens": input_tokens,
        "successful_output_tokens": output_tokens,
        "successful_total_tokens": total_tokens,
        "total_token_throughput": total_tokens / duration,
    }
    for field, value in expected.items():
        observed = request_summary.get(field)
        if isinstance(value, float):
            matches = _finite_number(observed) and math.isclose(
                float(observed), value, rel_tol=1e-12, abs_tol=1e-12
            )
        else:
            matches = observed == value
        if not matches:
            raise ValueError(f"native request summary is not reproducible: {field}")

    scored = payload.get("scored_physical_prefix_reuse")
    physical = payload.get("physical_prefix_reuse")
    if not isinstance(scored, Mapping) or not isinstance(physical, dict):
        raise TypeError("native scored physical metric is missing")
    scored_ids = scored.get("request_ids")
    if not isinstance(scored_ids, list):
        raise TypeError("native scored request IDs are missing")
    registered = payload.get("registered_workload")
    if not isinstance(registered, Mapping):
        raise TypeError("native registered trace is missing")
    ids_by_window = registered.get("request_ids_by_window")
    roles = registered.get("window_roles")
    if not isinstance(ids_by_window, Mapping) or not isinstance(roles, Mapping):
        raise TypeError("native registered score windows are missing")
    registered_request_ids: list[str] = []
    for window_id, window_request_ids in ids_by_window.items():
        if (
            not isinstance(window_id, str)
            or not window_id
            or not isinstance(window_request_ids, list)
            or any(
                not isinstance(request_id, str) or not request_id
                for request_id in window_request_ids
            )
        ):
            raise TypeError("native registered request windows are invalid")
        registered_request_ids.extend(window_request_ids)
    input_rows = _read_jsonl_artifact(
        result_path.parent / "inputs" / "requests.jsonl",
        label="native input request",
    )
    input_request_ids = [row.get("request_id") for row in input_rows]
    if input_request_ids != request_ids:
        raise ValueError("native output request order differs from the input trace")
    if any(
        isinstance(row.get(field), bool)
        or not isinstance(row.get(field), int)
        or int(row[field]) < minimum
        for row in input_rows
        for field, minimum in (
            ("block_tokens", 1),
            ("prompt_tokens", 0),
            ("output_tokens", 0),
            ("eligible_reuse_tokens", 0),
        )
    ):
        raise ValueError("native input metric geometry is invalid")
    if (
        len(registered_request_ids) != len(set(registered_request_ids))
        or set(registered_request_ids) != set(request_ids)
    ):
        raise ValueError("native request artifact differs from registered trace")
    selection = _nested(payload, ("workload_contract", "axis_selection"))
    if (
        not isinstance(selection, Mapping)
        or selection.get("trace_request_count") != len(request_rows)
    ):
        raise ValueError("native request count differs from registered workload axis")
    registered_scored_ids = [
        str(request_id)
        for window_id, request_ids in ids_by_window.items()
        if roles.get(window_id) == "score" and isinstance(request_ids, list)
        for request_id in request_ids
    ]
    if list(map(str, scored_ids)) != registered_scored_ids:
        raise ValueError("native scored request IDs differ from registered windows")
    if payload.get("backend") != "saver":
        _verify_non_saver_metrics(
            payload,
            request_rows,
            input_rows,
            scored_ids,
            ids_by_window,
            roles,
            result_path=result_path,
        )
        return
    saver = payload.get("saver")
    run_id = saver.get("metrics_run_id") if isinstance(saver, Mapping) else None
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("native formal metric namespace is missing")
    from src.integration.vllm.offloading.metrics import aggregate_metrics

    run_profile = payload.get("run_profile")
    worker_world_size = (
        run_profile.get("worker_world_size")
        if isinstance(run_profile, Mapping)
        else None
    )
    if type(worker_world_size) is not int or worker_world_size <= 0:
        raise ValueError("native run profile has invalid worker topology")
    recomputed_saver = aggregate_metrics(
        result_path.parent / "events",
        run_id,
        expected_worker_world_size=worker_world_size,
    )
    if recomputed_saver != saver:
        raise ValueError("native SAVER metrics are not reproducible from formal events")
    server_process_identity = payload.get("server_process_identity")
    profile_evidence = payload.get("profile_evidence")
    environment = (
        profile_evidence.get("environment")
        if isinstance(profile_evidence, Mapping)
        else None
    )
    runtime_module_paths = (
        environment.get("runtime_module_paths")
        if isinstance(environment, Mapping)
        else None
    )
    server_contract = (
        profile_evidence.get("server_contract")
        if isinstance(profile_evidence, Mapping)
        else None
    )
    profile_evidence_valid = isinstance(profile_evidence, Mapping) and all(
        isinstance(profile_evidence.get(section), Mapping)
        for section in (
            "environment",
            "server_contract",
            "kv_cache_contract",
            "ssd_filesystem",
            "client_contract",
        )
    )
    expected_process_identity = (
        server_process_identity.get("expected")
        if isinstance(server_process_identity, Mapping)
        else None
    )
    observed_process_identity = recomputed_saver.get("identity")
    git_identity = payload.get("git")
    base_identity_fields = {"commit", "dirty", "model_id", "server_port"}
    if (
        not isinstance(server_process_identity, Mapping)
        or server_process_identity.get("schema_version")
        != "saver.native-server-process-identity.v2"
        or server_process_identity.get("valid") is not True
        or server_process_identity.get("observed") != observed_process_identity
        or not profile_evidence_valid
        or not isinstance(environment, Mapping)
        or not isinstance(runtime_module_paths, Mapping)
        or not isinstance(expected_process_identity, Mapping)
        or set(expected_process_identity)
        != base_identity_fields | set(runtime_module_paths)
        or any(
            expected_process_identity.get(field) != value
            for field, value in runtime_module_paths.items()
        )
        or not isinstance(observed_process_identity, Mapping)
        or any(
            observed_process_identity.get(field) != value
            for field, value in expected_process_identity.items()
        )
        or not isinstance(git_identity, Mapping)
        or expected_process_identity.get("commit") != run_profile.get("git_commit")
        or expected_process_identity.get("dirty") != run_profile.get("git_dirty")
        or git_identity.get("commit") != run_profile.get("git_commit")
        or git_identity.get("dirty") != run_profile.get("git_dirty")
        or not isinstance(server_contract, Mapping)
        or server_contract.get("model_path") != run_profile.get("model_path")
        or server_contract.get("served_model_name")
        != run_profile.get("served_model_name")
        or expected_process_identity.get("server_port")
        != server_contract.get("port")
        or expected_process_identity.get("server_port")
        != run_profile.get("server_port")
    ):
        raise ValueError("native server process identity is not reproducible")

    raw = {
        "cached_tokens": [row.get("cached_tokens") for row in request_rows],
        "errors": [row.get("error") for row in request_rows],
        "input_lens": [row["prompt_tokens"] for row in request_rows],
        "output_lens": [row["output_tokens"] for row in request_rows],
    }
    recomputed_full_physical = build_native_physical_prefix_reuse(
        raw,
        input_rows,
        recomputed_saver,
        active_kv_streaming=False,
    )
    if recomputed_full_physical != physical:
        raise ValueError("native physical metric is not reproducible from raw events")
    recomputed_physical = select_physical_prefix_reuse(
        recomputed_full_physical,
        tuple(map(str, scored_ids)),
        window_id="all-scored-windows",
    )
    if recomputed_physical != scored:
        raise ValueError("native scored physical metric is not reproducible")
    recomputed_latency = build_native_external_kv_access_latency(
        input_rows,
        recomputed_saver,
        request_ids=tuple(map(str, scored_ids)),
    )
    if recomputed_latency != payload.get("scored_external_kv_access_latency_us"):
        raise ValueError("native scored external latency is not reproducible")
    scored_windows = payload.get("scored_windows")
    if not isinstance(scored_windows, Mapping):
        raise TypeError("native scored-window metrics are missing")
    request_by_id = {str(row["request_id"]): row for row in request_rows}
    for window_id, window_request_ids in ids_by_window.items():
        if roles.get(window_id) != "score":
            continue
        window = scored_windows.get(window_id)
        if not isinstance(window, Mapping) or window.get("request_ids") != window_request_ids:
            raise ValueError("native scored-window request IDs differ")
        window_rows = [request_by_id[str(request_id)] for request_id in window_request_ids]
        successful_rows = [row for row in window_rows if row.get("success") is True]
        duration = max(
            max(float(row["finished"]) for row in window_rows)
            - min(float(row["started"]) for row in window_rows),
            1e-9,
        )
        total_tokens = sum(
            int(row["prompt_tokens"]) + int(row["output_tokens"])
            for row in successful_rows
        )
        request_metrics = window.get("requests")
        expected_requests = {
            "total": len(window_rows),
            "successful": len(successful_rows),
            "failed": len(window_rows) - len(successful_rows),
            "duration_s": duration,
            "total_token_throughput": total_tokens / duration,
            "mean_ttft_ms": (
                1000.0
                * sum(float(row["slo_ttft_s"]) for row in successful_rows)
                / len(successful_rows)
                if successful_rows
                else None
            ),
        }
        if not isinstance(request_metrics, Mapping) or any(
            not (
                math.isclose(
                    float(request_metrics.get(field)),
                    float(expected),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                if isinstance(expected, float)
                else request_metrics.get(field) == expected
            )
            for field, expected in expected_requests.items()
        ):
            raise ValueError("native scored-window request metrics are not reproducible")
        window_ids = tuple(map(str, window_request_ids))
        if window.get("physical_prefix_reuse") != select_physical_prefix_reuse(
            recomputed_full_physical,
            window_ids,
            window_id=str(window_id),
        ):
            raise ValueError("native scored-window physical metric is not reproducible")
        if window.get("external_kv_access_latency_us") != (
            build_native_external_kv_access_latency(
                input_rows,
                recomputed_saver,
                request_ids=window_ids,
            )
        ):
            raise ValueError("native scored-window external latency is not reproducible")

    scored_rows = [request_by_id[str(request_id)] for request_id in scored_ids]
    scored_successful_rows = [
        row for row in scored_rows if row.get("success") is True
    ]
    scored_duration = max(
        max(float(row["finished"]) for row in scored_rows)
        - min(float(row["started"]) for row in scored_rows),
        1e-9,
    )
    scored_input_tokens = sum(
        int(row["prompt_tokens"]) for row in scored_successful_rows
    )
    scored_output_tokens = sum(
        int(row["output_tokens"]) for row in scored_successful_rows
    )
    scored_total_tokens = scored_input_tokens + scored_output_tokens
    expected_scored_requests = {
        "total": len(scored_rows),
        "successful": len(scored_successful_rows),
        "failed": len(scored_rows) - len(scored_successful_rows),
        "duration_s": scored_duration,
        "request_throughput": len(scored_successful_rows) / scored_duration,
        "input_token_throughput": scored_input_tokens / scored_duration,
        "output_token_throughput": scored_output_tokens / scored_duration,
        "total_token_throughput": scored_total_tokens / scored_duration,
        "successful_input_tokens": scored_input_tokens,
        "successful_output_tokens": scored_output_tokens,
        "successful_total_tokens": scored_total_tokens,
    }
    observed_scored_requests = payload.get("scored_requests")
    if not isinstance(observed_scored_requests, Mapping) or any(
        (
            math.isclose(
                float(observed_scored_requests.get(field)),
                float(expected),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            if isinstance(expected, float)
            else observed_scored_requests.get(field) == expected
        ) is False
        for field, expected in expected_scored_requests.items()
    ):
        raise ValueError("native scored request summary is not reproducible")
    expected_throughput = {
        "headline": expected_scored_requests["total_token_throughput"],
        "headline_window": "all-scored-windows",
        "all_formal_auxiliary": request_summary["total_token_throughput"],
    }
    observed_throughput = payload.get("throughput")
    if not isinstance(observed_throughput, Mapping) or any(
        (
            math.isclose(
                float(observed_throughput.get(field)),
                float(expected),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            if isinstance(expected, float)
            else observed_throughput.get(field) == expected
        ) is False
        for field, expected in expected_throughput.items()
    ):
        raise ValueError("native throughput summary is not reproducible")

    resource_interval = _nested(payload, ("run_profile", "resource_sample_interval_s"))
    if not _finite_number(resource_interval) or float(resource_interval) <= 0.0:
        raise ValueError("native resource sample interval is invalid")
    resource_samples = _read_jsonl_artifact(
        result_path.parent / "resource-samples.jsonl",
        label="native resource sample",
    )
    recomputed_resources = summarize_resource_samples(
        resource_samples,
        interval_s=float(resource_interval),
    )
    if recomputed_resources != payload.get("resources"):
        raise ValueError("native resources are not reproducible from raw samples")

    barrier = payload.get("event_barrier")
    terminals = recomputed_saver.get("native_request_terminals")
    quiescence = recomputed_saver.get("native_run_quiescence")
    raw_terminal_ids = (
        terminals.get("request_ids") if isinstance(terminals, Mapping) else None
    )
    canonical_terminal_ids = []
    for raw_request_id in (
        raw_terminal_ids if isinstance(raw_terminal_ids, list) else []
    ):
        resolved = resolve_canonical_request_id(
            str(raw_request_id), set(registered_request_ids)
        )
        if resolved is not None:
            canonical_terminal_ids.append(resolved)
    if (
        not isinstance(barrier, Mapping)
        or barrier.get("schema_version") != "saver.native-event-barrier.v1"
        or barrier.get("valid") is not True
        or barrier.get("event_namespace") != "events"
        or barrier.get("probe_namespace") != "runtime-events-after-formal-cut"
        or barrier.get("request_count") != len(registered_request_ids)
        or not isinstance(terminals, Mapping)
        or terminals.get("valid") is not True
        or len(canonical_terminal_ids) != len(registered_request_ids)
        or len(canonical_terminal_ids) != len(set(canonical_terminal_ids))
        or set(canonical_terminal_ids) != set(registered_request_ids)
        or barrier.get("terminal_request_ids") != sorted(canonical_terminal_ids)
        or barrier.get("raw_terminal_request_ids") != raw_terminal_ids
        or not isinstance(quiescence, Mapping)
        or quiescence.get("valid") is not True
        or barrier.get("quiescence") != quiescence
        or not isinstance(terminals.get("last_timestamp_ns"), int)
        or not isinstance(quiescence.get("last_timestamp_ns"), int)
        or quiescence["last_timestamp_ns"] < terminals["last_timestamp_ns"]
    ):
        raise ValueError("native event barrier is not reproducible")


def _load_result(spec: NativeResult) -> _Run:
    spec.validate()
    payload = json.loads(spec.result_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("native result must contain one JSON object")
    request_rows = _read_request_artifact(spec.result_path)
    _verify_derived_metrics(payload, request_rows, result_path=spec.result_path)
    if payload.get("schema_version") != "saver.native-run.v3":
        raise ValueError("scorecard accepts only native-run v3 results")
    registered_payload = payload.get("registered_workload")
    if not isinstance(registered_payload, Mapping):
        raise TypeError("native registered workload is missing")
    profile_payload = payload.get("run_profile")
    run_contract = payload.get("run_contract")
    measurement = payload.get("tokenized_trace_measurement")
    if (
        not isinstance(profile_payload, Mapping)
        or not isinstance(run_contract, Mapping)
        or run_contract.get("run_profile") != profile_payload
        or not isinstance(measurement, Mapping)
    ):
        raise ValueError("native run fields disagree")
    arm_id = str(payload.get("arm_id") or "")
    if arm_id not in BENCHMARK_ARMS:
        raise ValueError("native result benchmark arm is not registered")
    validate_bound_arm(arm_id, run_contract)
    workload = payload.get("workload_contract")
    if not isinstance(workload, dict):
        raise TypeError("native result has no workload contract")
    validate_benchmark_arm_registry(workload.get("benchmark_arms"))
    selection = workload.get("axis_selection")
    if not isinstance(selection, dict) or set(selection) != {
        *_GROUP_FIELDS,
        "working_set_blocks",
    }:
        raise ValueError("native result axis selection is not canonical")
    if (
        workload.get("catalog_id") != registered_payload.get("scenario_id")
        or run_contract.get("point_id") != registered_payload.get("point_id")
        or run_contract.get("scenario_id") != registered_payload.get("scenario_id")
    ):
        raise ValueError("native result workload fields disagree")
    scenario_id = str(registered_payload.get("scenario_id") or "")
    point_id = str(registered_payload.get("point_id") or "")
    if scenario_id not in EXPECTED_SCENARIOS:
        raise ValueError("active-KV or unregistered scenario entered business scorecard")
    if workload.get("reportable") is not True:
        raise ValueError("smoke-only workload cannot enter a formal scorecard")
    return _Run(
        spec=spec,
        result=payload,
        scenario_id=scenario_id,
        point_id=point_id,
        arm_id=arm_id,
        selection=dict(selection),
        workload_contract=workload,
    )


def _run_base_qualification(run: _Run) -> list[str]:
    result = run.result
    reasons: list[str] = []
    requests = result.get("requests")
    throughput = result.get("throughput")
    if (
        not isinstance(requests, Mapping)
        or requests.get("failed") != 0
        or not isinstance(throughput, Mapping)
        or not _finite_number(throughput.get("headline"))
        or float(throughput["headline"]) <= 0.0
    ):
        reasons.append("request_execution_invalid")
    physical = result.get("physical_prefix_reuse")
    if not isinstance(physical, Mapping) or physical.get("valid") is not True:
        reasons.append("physical_prefix_reuse_invalid")
    scored = result.get("scored_physical_prefix_reuse")
    if not isinstance(scored, Mapping) or scored.get("valid") is not True:
        reasons.append("scored_physical_prefix_reuse_invalid")
    barrier = result.get("event_barrier")
    if not isinstance(barrier, Mapping) or barrier.get("valid") is not True:
        reasons.append("native_event_barrier_invalid")
    runtime_identity = result.get("server_process_identity")
    if (
        not isinstance(runtime_identity, Mapping)
        or runtime_identity.get("valid") is not True
    ):
        reasons.append("server_process_identity_invalid")
    output = result.get("output_qualification")
    if not isinstance(output, Mapping) or (
        output.get("required") is True and output.get("valid") is not True
    ):
        reasons.append("output_qualification_invalid")
    tier = result.get("tier_pressure_qualification")
    if isinstance(tier, Mapping) and tier.get("valid") is not True:
        reasons.append("tier_pressure_qualification_invalid")
    resources = result.get("resources")
    if not isinstance(resources, Mapping) or resources.get("schema_version") != (
        "saver.system-resources.v2"
    ):
        reasons.append("resource_measurement_invalid")
    else:
        process = resources.get("process_tree")
        gpu = resources.get("gpu_process_memory")
        storage = resources.get("storage_footprint")
        if not isinstance(process, Mapping) or process.get("available") is not True:
            reasons.append("process_resource_measurement_unavailable")
        if not isinstance(gpu, Mapping) or gpu.get("available") is not True:
            reasons.append("gpu_resource_measurement_unavailable")
        if (
            not isinstance(storage, Mapping)
            or storage.get("available") is not True
            or storage.get("measurement_complete") is not True
        ):
            reasons.append("ssd_resource_measurement_incomplete")
    return reasons


def _hit_rate(run: _Run) -> float | None:
    value = _nested(run.result, ("scored_physical_prefix_reuse", "continuous_reuse_rate"))
    return float(value) if _finite_number(value) else None


def _throughput(run: _Run) -> float | None:
    value = _nested(run.result, ("throughput", "headline"))
    return float(value) if _finite_number(value) else None


def _latency(run: _Run) -> float | None:
    if run.arm_id == "lmcache":
        value = _nested(run.result, ("backend_metrics", "mean_retrieve_latency_us"))
        return float(value) if _finite_number(value) else None
    metric = run.result.get("scored_external_kv_access_latency_us")
    if not isinstance(metric, Mapping):
        return None
    value = metric.get("batch_arithmetic_mean")
    return (
        float(value)
        if metric.get("available") is True
        and metric.get("valid") is True
        and _finite_number(value)
        else None
    )


def _latency_is_legitimate_na(run: _Run) -> bool:
    metric = run.result.get("scored_external_kv_access_latency_us")
    return (
        isinstance(metric, Mapping)
        and metric.get("available") is False
        and metric.get("invalid_reasons") == ["no_external_physical_loads"]
    )


def _resource_values(run: _Run) -> dict[str, float | int | None]:
    resources = run.result.get("resources")
    if not isinstance(resources, Mapping):
        return {name: None for name in _RESOURCE_PATHS}
    return {
        name: value if _finite_number(value) else None
        for name, path in _RESOURCE_PATHS.items()
        for value in (_nested(resources, path),)
    }


def _adaptation_trajectory(
    arms: Mapping[str, _Run],
) -> dict[str, dict[str, Any]]:
    windows_by_arm = {
        arm: arms[arm].result["scored_windows"] for arm in STRATEGIES
    }
    window_ids = tuple(windows_by_arm["native"])
    if any(tuple(windows_by_arm[arm]) != window_ids for arm in STRATEGIES):
        raise ValueError("benchmark systems do not share scored windows")
    result: dict[str, dict[str, Any]] = {}
    for window_id in window_ids:
        hit = {
            arm: _nested(
                windows_by_arm[arm][window_id],
                ("physical_prefix_reuse", "continuous_reuse_rate"),
            )
            for arm in STRATEGIES
        }
        throughput = {
            arm: _nested(
                windows_by_arm[arm][window_id],
                ("requests", "total_token_throughput"),
            )
            for arm in STRATEGIES
        }
        ttft = {
            arm: _nested(
                windows_by_arm[arm][window_id],
                ("requests", "mean_ttft_ms"),
            )
            for arm in STRATEGIES
        }
        latency = {
            arm: _nested(
                windows_by_arm[arm][window_id],
                (
                    "external_kv_access_latency_us",
                    "physical_key_block_weighted_mean",
                ),
            )
            for arm in STRATEGIES
        }
        result[window_id] = {
            "cache_hit_rate": _metric_comparison(
                hit,
                direction="higher_is_better",
                unit="continuous_physical_prefix_fraction",
                percentage_points=True,
            ),
            "total_token_throughput": _metric_comparison(
                throughput,
                direction="higher_is_better",
                unit="tokens_per_second",
            ),
            "mean_ttft": _metric_comparison(
                ttft,
                direction="lower_is_better",
                unit="milliseconds",
            ),
            "external_kv_access_latency": _metric_comparison(
                latency,
                direction="lower_is_better",
                unit="microseconds_per_physical_key_block",
            ),
        }
    return result


def _relative(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or float(baseline) == 0.0:
        return None
    return float(value) / float(baseline) - 1.0


def _factor(value: float | None, baseline: float | None) -> float | None:
    relative = _relative(value, baseline)
    return None if relative is None else relative + 1.0


def _metric_comparison(
    values: Mapping[str, float | int | None],
    *,
    direction: str,
    unit: str,
    percentage_points: bool = False,
) -> dict[str, Any]:
    apc = values.get("vllm_apc")
    saver = values.get("saver")
    result: dict[str, Any] = {
        "direction": direction,
        "unit": unit,
        "absolute": {arm: values.get(arm) for arm in STRATEGIES},
        "vs_vllm_apc_relative": {
            arm: _relative(values.get(arm), apc) for arm in STRATEGIES
        },
        "vs_saver_relative": {
            arm: _relative(values.get(arm), saver) for arm in STRATEGIES
        },
    }
    if percentage_points:
        result["vs_vllm_apc_percentage_points"] = {
            arm: (
                None
                if values.get(arm) is None or apc is None
                else 100.0 * (float(values[arm]) - float(apc))
            )
            for arm in STRATEGIES
        }
        result["vs_saver_percentage_points"] = {
            arm: (
                None
                if values.get(arm) is None or saver is None
                else 100.0 * (float(values[arm]) - float(saver))
            )
            for arm in STRATEGIES
        }
    return result


def _assert_same_point(arms: Mapping[str, _Run]) -> None:
    if set(arms) != set(STRATEGIES):
        raise ValueError("every point requires all four registered systems")
    runs = [arms[arm] for arm in STRATEGIES]
    reference = runs[0]
    for run in runs[1:]:
        if (
            run.group_key != reference.group_key
            or run.working_set_blocks != reference.working_set_blocks
            or run.workload_contract != reference.workload_contract
            or run.result.get("correctness_contract")
            != reference.result.get("correctness_contract")
            or run.result.get("run_profile") != reference.result.get("run_profile")
            or run.result.get("registered_workload")
            != reference.result.get("registered_workload")
            or run.result.get("tokenized_trace_measurement")
            != reference.result.get("tokenized_trace_measurement")
        ):
            raise ValueError("benchmark systems do not share one point identity")


def _progressive_working_sets(run: _Run) -> dict[str, int]:
    working_set = run.workload_contract.get("working_set")
    values = (
        working_set.get("progressive_reusable_blocks_by_window")
        if isinstance(working_set, Mapping)
        else None
    )
    windows = run.result.get("scored_windows")
    if not isinstance(values, Mapping) or not isinstance(windows, Mapping):
        raise ValueError("progressive capacity evidence is missing")
    result = {window: int(values[window]) for window in windows}
    ordered = tuple(result.values())
    if (
        run.scenario_id != "guardrail-seeded-no-reuse"
        and any(value <= 0 for value in ordered)
    ) or ordered != tuple(sorted(ordered)):
        raise ValueError("progressive reusable working set must grow monotonically")
    return result


def _window_qualification(
    arms: Mapping[str, _Run], window_id: str
) -> dict[str, dict[str, Any]]:
    windows = {arm: arms[arm].result["scored_windows"][window_id] for arm in STRATEGIES}
    baseline = windows["vllm_apc"]
    baseline_throughput = _nested(baseline, ("requests", "total_token_throughput"))
    baseline_ttft = _nested(baseline, ("requests", "mean_ttft_ms"))
    result: dict[str, dict[str, Any]] = {}
    for arm_id in STRATEGIES:
        window = windows[arm_id]
        reasons = _run_base_qualification(arms[arm_id])
        hit = _nested(window, ("physical_prefix_reuse", "continuous_reuse_rate"))
        throughput = _nested(window, ("requests", "total_token_throughput"))
        ttft = _nested(window, ("requests", "mean_ttft_ms"))
        if arms[arm_id].scenario_id != "guardrail-seeded-no-reuse" and (
            hit is None or float(hit) < MIN_CONTINUOUS_PREFIX_REUSE_RATE
        ):
            reasons.append("continuous_prefix_reuse_below_threshold")
        if baseline_throughput is None or throughput is None:
            reasons.append("throughput_guardrail_unavailable")
        elif float(throughput) < float(baseline_throughput) * MIN_THROUGHPUT_VS_APC:
            reasons.append("throughput_guardrail_failed")
        if ttft is None or baseline_ttft is None:
            reasons.append("mean_ttft_guardrail_unavailable")
        elif float(ttft) > float(baseline_ttft) * MAX_MEAN_TTFT_VS_APC:
            reasons.append("mean_ttft_guardrail_failed")
        result[arm_id] = {"passed": not reasons, "reasons": reasons}
    return result


def _group_scorecard(
    group_runs: Sequence[_Run],
) -> dict[str, Any]:
    reference_profile = group_runs[0].result.get("run_profile")
    if not isinstance(reference_profile, Mapping):
        raise TypeError("native result has no run profile")
    expected_profile = {
        field: reference_profile.get(field) for field in _MATRIX_PROFILE_FIELDS
    }
    for run in group_runs[1:]:
        profile = run.result.get("run_profile")
        if not isinstance(profile, Mapping) or any(
            profile.get(field) != value
            for field, value in expected_profile.items()
        ):
            raise ValueError("capacity sweep does not share one runtime profile")
    arms: dict[str, _Run] = {}
    for run in group_runs:
        if run.arm_id in arms:
            raise ValueError("duplicate native arm in progressive scenario")
        arms[run.arm_id] = run
    reference = group_runs[0]
    _assert_same_point(arms)
    progressive = _progressive_working_sets(reference)
    if any(_progressive_working_sets(arms[arm]) != progressive for arm in STRATEGIES):
        raise ValueError("native arms do not share one progressive capacity axis")

    windows: list[dict[str, Any]] = []
    qualifications: dict[str, dict[str, dict[str, Any]]] = {}
    for window_id, working_set in progressive.items():
        qualification = _window_qualification(arms, window_id)
        qualifications[window_id] = qualification
        metrics = _adaptation_trajectory(arms)[window_id]
        windows.append(
            {
                "window_id": window_id,
                "working_set_blocks": working_set,
                "runtime_qualification": qualification,
                **metrics,
            }
        )

    boundaries: dict[str, int | None] = {}
    if reference.scenario_id == "guardrail-seeded-no-reuse":
        boundaries = {arm: None for arm in STRATEGIES}
    else:
        for arm in STRATEGIES:
            boundary: int | None = None
            for window_id, working_set in progressive.items():
                if qualifications[window_id][arm]["passed"] is not True:
                    break
                boundary = working_set
            boundaries[arm] = boundary
    measured_apc_boundary = boundaries["vllm_apc"]
    gpu_capacity_blocks = TIER_PROFILE_REGISTRY[
        str(reference.selection["tier_profile_id"])
    ].tier_blocks[0]
    apc_boundary = measured_apc_boundary or gpu_capacity_blocks
    saver_boundary = boundaries["saver"]
    effective_boundaries = dict(boundaries)
    effective_boundaries["vllm_apc"] = apc_boundary
    service_qualified_capacity = {
        "definition": (
            "tokenizer-measured reusable blocks at the largest continuously "
            "runtime-passed scored window in one progressive trace"
        ),
        "unit": "reusable_working_set_blocks",
        "absolute": boundaries,
        "vllm_apc_reference_blocks": apc_boundary,
        "vllm_apc_reference_kind": (
            "measured_progressive_boundary"
            if measured_apc_boundary is not None
            else "gpu_physical_capacity_anchor"
        ),
        "vs_vllm_apc_factor": {
            arm: _factor(effective_boundaries[arm], apc_boundary)
            for arm in STRATEGIES
        },
        "vs_saver_factor": {
            arm: _factor(boundaries[arm], saver_boundary) for arm in STRATEGIES
        },
    }
    equivalent_blocks: dict[str, float | None] = {}
    for arm in STRATEGIES:
        if reference.scenario_id == "guardrail-seeded-no-reuse" or arm == "native":
            equivalent_blocks[arm] = None
            continue
        values = [
            float(window["working_set_blocks"])
            * float(window["cache_hit_rate"]["absolute"][arm])
            for window in windows
            if window["cache_hit_rate"]["absolute"].get(arm) is not None
        ]
        equivalent_blocks[arm] = max(values, default=None)
    equivalent_reference = equivalent_blocks["vllm_apc"]
    effective_context = {
        "definition": (
            "maximum progressive-window reusable working set multiplied by "
            "continuous physical prefix reuse rate"
        ),
        "unit": "equivalent_reusable_working_set_blocks",
        "absolute": equivalent_blocks,
        "vllm_apc_reference_blocks": equivalent_reference,
        "vs_vllm_apc_factor": {
            arm: _factor(equivalent_blocks[arm], equivalent_reference)
            for arm in STRATEGIES
        },
    }
    return {
        "dimensions": {
            field: reference.selection[field] for field in _GROUP_FIELDS
        },
        "capacity_axis": "progressive_scored_windows",
        "cross_request_effective_context": effective_context,
        "service_qualified_capacity": service_qualified_capacity,
        "windows": windows,
        "scored_summary": {
            "cache_hit_rate": _metric_comparison(
                {arm: _hit_rate(arms[arm]) for arm in STRATEGIES},
                direction="higher_is_better",
                unit="continuous_physical_prefix_fraction",
                percentage_points=True,
            ),
            "total_token_throughput": _metric_comparison(
                {arm: _throughput(arms[arm]) for arm in STRATEGIES},
                direction="higher_is_better",
                unit="tokens_per_second",
            ),
            "external_kv_access_latency": _metric_comparison(
                {arm: _latency(arms[arm]) for arm in STRATEGIES},
                direction="lower_is_better",
                unit="microseconds_per_external_retrieval",
            ),
        },
        "resource_usage": {
            name: _metric_comparison(
                {
                    arm: _resource_values(arms[arm])[name]
                    for arm in STRATEGIES
                },
                direction="lower_is_better",
                unit="cpu_cores" if name == "cpu_cores_mean" else "bytes",
            )
            for name in _RESOURCE_PATHS
        },
    }


def build_business_scorecard(
    specs: Sequence[NativeResult],
) -> dict[str, Any]:
    """Validate a complete 8+2 matrix and report without averaging."""

    if not specs:
        raise ValueError("business scorecard requires native results")
    runs = [_load_result(spec) for spec in specs]
    observed_scenarios = {run.scenario_id for run in runs}
    if observed_scenarios != set(EXPECTED_SCENARIOS):
        missing = sorted(set(EXPECTED_SCENARIOS) - observed_scenarios)
        extra = sorted(observed_scenarios - set(EXPECTED_SCENARIOS))
        raise ValueError(f"business suite scenario mismatch: missing={missing}, extra={extra}")
    grouped: dict[tuple[Any, ...], list[_Run]] = defaultdict(list)
    for run in runs:
        grouped[run.group_key].append(run)
    scenarios: dict[str, dict[str, Any]] = {}
    for scenario_id in EXPECTED_SCENARIOS:
        keys = sorted(
            (key for key in grouped if key[0] == scenario_id),
            key=lambda key: tuple(str(value) for value in key[1:]),
        )
        scenarios[scenario_id] = {
            "role": (
                "business"
                if scenario_id in BUSINESS_SCENARIO_IDS
                else "guardrail"
            ),
            "groups": [_group_scorecard(grouped[key]) for key in keys],
        }
    return {
        "schema_version": SCORECARD_SCHEMA_VERSION,
        "valid": True,
        "suite_id": "ddl-saver-business-workloads-8-plus-2.v3",
        "scenario_order": list(EXPECTED_SCENARIOS),
        "strategy_order": list(STRATEGIES),
        "active_kv_track_included": False,
        "cross_scenario_averaging_allowed": False,
        "capacity_qualification": {
            "minimum_continuous_prefix_reuse_rate": (
                MIN_CONTINUOUS_PREFIX_REUSE_RATE
            ),
            "minimum_throughput_vs_vllm_apc": MIN_THROUGHPUT_VS_APC,
            "maximum_mean_ttft_vs_vllm_apc": MAX_MEAN_TTFT_VS_APC,
            "continuity_required_from_smallest_sweep_point": True,
        },
        "scenarios": scenarios,
    }


__all__ = [
    "EXPECTED_SCENARIOS",
    "MAX_MEAN_TTFT_VS_APC",
    "MIN_CONTINUOUS_PREFIX_REUSE_RATE",
    "MIN_THROUGHPUT_VS_APC",
    "SCORECARD_SCHEMA_VERSION",
    "STRATEGIES",
    "NativeResult",
    "build_business_scorecard",
]
