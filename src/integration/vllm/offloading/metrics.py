"""Small JSONL telemetry sink and native-run reducer."""

from __future__ import annotations

import atexit
import importlib.util
import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, ClassVar


def _module_origin(name: str) -> str:
    spec = importlib.util.find_spec(name)
    return str(Path(spec.origin).resolve()) if spec is not None and spec.origin else ""


_SAVER_METRICS_MODULE_PATH = str(Path(__file__).resolve())
_SAVER_REPO_PATH = str(Path(__file__).resolve().parents[4])
_SAVER_SPEC_MODULE_PATH = str(Path(__file__).with_name("spec.py").resolve())
_SAVER_MANAGER_MODULE_PATH = str(Path(__file__).with_name("manager.py").resolve())
_SAVER_POLICY_MODULE_PATH = str(Path(__file__).with_name("policy.py").resolve())
_VLLM_MODULE_PATH = _module_origin("vllm")
_VLLM_OFFLOADING_SCHEDULER_MODULE_PATH = _module_origin(
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
)
_VLLM_OFFLOADING_WORKER_MODULE_PATH = _module_origin(
    "vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker"
)
_PYTHON_EXECUTABLE = str(Path(sys.executable).resolve())
_FLUSH_INTERVAL_S = 0.1
_IMMEDIATE_FLUSH_EVENTS = {
    "active_kv_streaming_completed",
    "cache_geometry",
    "external_gpu_load_completed",
    "native_run_quiescent",
    "promotion_flight_completed",
    "native_request_terminal",
    "ssd_load_complete",
    "ssd_store_complete",
}
_GPU_APC_FUNNEL_FIELDS = {
    "gpu_apc_access_completed": (
        "reused_blocks",
        "ghost_recalled_blocks",
    ),
    "gpu_apc_admission_decision": ("admitted_blocks", "bypassed_blocks"),
    "gpu_apc_victim_decision": (
        "candidate_blocks",
        "selected_blocks",
        "required_blocks",
        "lru_fallback",
        "cpu_ready_candidate_blocks",
        "ssd_ready_candidate_blocks",
        "mixed_ready_candidate_blocks",
        "unbacked_candidate_blocks",
        "incomplete_candidate_blocks",
        "cpu_ready_selected_blocks",
        "ssd_ready_selected_blocks",
        "mixed_ready_selected_blocks",
        "unbacked_selected_blocks",
        "native_union_loss_blocks",
        "selected_union_loss_blocks",
        "union_gain_blocks",
    ),
    "gpu_apc_victim_applied": (
        "selected_blocks",
        "applied_blocks",
        "demoted_blocks",
        "dropped_blocks",
        "backed_evicted_blocks",
        "backing_requested_blocks",
        "union_loss_blocks",
        "union_gain_blocks",
        "cpu_ready_blocks",
        "ssd_ready_blocks",
        "mixed_ready_blocks",
        "unbacked_blocks",
        "committed_groups",
    ),
    "gpu_apc_native_victim_applied": (
        "selected_blocks",
        "applied_blocks",
        "committed_groups",
    ),
}

_REQUEST_PREEMPTION_FIELDS = (
    "candidate_count",
    "shortfall_blocks",
    "selected_computed_tokens",
    "selected_releasable_blocks",
    "selected_victims_needed",
    "selected_num_preemptions",
    "selected_relief_excess_blocks",
    "planned_victim_count",
    "planned_computed_tokens",
    "planned_releasable_blocks",
    "planned_relief_excess_blocks",
    "planned_covers_shortfall",
    "applied_releasable_blocks",
    "fallback",
)


class _MetricsSink:
    """One buffered append stream shared by producers in this process."""

    def __init__(self, path: Path) -> None:
        self._fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        self._lock = threading.Lock()
        self._buffer = bytearray()
        threading.Thread(
            target=self._flush_periodically,
            name=f"saver-metrics-{os.getpid()}",
            daemon=True,
        ).start()

    def append(self, payload: bytes, *, immediate: bool = False) -> None:
        with self._lock:
            self._buffer.extend(payload)
            if immediate or len(self._buffer) >= 256 * 1024:
                self._flush()

    def flush(self) -> None:
        with self._lock:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        view = memoryview(self._buffer)
        written = 0
        try:
            while written < len(view):
                try:
                    count = os.write(self._fd, view[written:])
                except InterruptedError:
                    continue
                if count == 0:
                    raise OSError("metrics write made no progress")
                written += count
        finally:
            view.release()
            if written:
                del self._buffer[:written]

    def _flush_periodically(self) -> None:
        while True:
            time.sleep(_FLUSH_INTERVAL_S)
            self.flush()


class OffloadMetrics:
    """Run-scoped, process-sharded event writer used by the offload path."""

    _guard: ClassVar[threading.Lock] = threading.Lock()
    _sinks: ClassVar[dict[Path, _MetricsSink]] = {}

    def __init__(
        self,
        root: str,
        run_id: str,
        role: str,
        *,
        process_role: str = "scheduler",
        process_rank: int | None = None,
        process_world_size: int | None = None,
    ) -> None:
        self.run_id = run_id or "unscoped"
        self.role = role
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{self.run_id}.{role}.p{os.getpid()}.jsonl"
        with self._guard:
            self._sink = self._sinks.get(self.path)
            if self._sink is None:
                self._sink = _MetricsSink(self.path)
                self._sinks[self.path] = self._sink
        self.record(
            "process_start",
            git_commit=os.environ.get("SAVER_GIT_COMMIT", ""),
            git_dirty=os.environ.get("SAVER_GIT_DIRTY", "1") == "1",
            model_id=os.environ.get("SAVER_MODEL_ID", ""),
            server_port=int(os.environ.get("SAVER_SERVER_PORT", "0") or 0),
            python_executable=_PYTHON_EXECUTABLE,
            saver_metrics_module_path=_SAVER_METRICS_MODULE_PATH,
            saver_spec_module_path=_SAVER_SPEC_MODULE_PATH,
            saver_manager_module_path=_SAVER_MANAGER_MODULE_PATH,
            saver_policy_module_path=_SAVER_POLICY_MODULE_PATH,
            saver_repo_path=_SAVER_REPO_PATH,
            vllm_module_path=_VLLM_MODULE_PATH,
            vllm_offloading_scheduler_module_path=(
                _VLLM_OFFLOADING_SCHEDULER_MODULE_PATH
            ),
            vllm_offloading_worker_module_path=_VLLM_OFFLOADING_WORKER_MODULE_PATH,
            process_role=process_role,
            process_rank=process_rank,
            process_world_size=process_world_size,
        )

    def record(self, event: str, **fields: Any) -> None:
        if event == "ssd_store_published":
            return
        payload = {
            "schema_version": 1,
            "run_id": self.run_id,
            "role": self.role,
            "pid": os.getpid(),
            "timestamp_ns": time.time_ns(),
            "event": event,
            **fields,
        }
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self._sink.append(
            line.encode(),
            immediate=event in _IMMEDIATE_FLUSH_EVENTS,
        )

    def flush(self) -> None:
        self._sink.flush()


def _flush_all() -> None:
    with OffloadMetrics._guard:
        sinks = tuple(OffloadMetrics._sinks.values())
    for sink in sinks:
        sink.flush()


atexit.register(_flush_all)


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)

    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        "count": len(ordered),
        "mean": mean(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": ordered[-1],
    }


def _has_exact_zero(event: dict[str, Any], field: str) -> bool:
    value = event.get(field)
    return type(value) is int and value == 0


def _load_events(root: Path, run_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in root.glob(f"{run_id}.*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path}:{line_number}: {exc.msg}")
                    continue
                if isinstance(event, dict) and event.get("run_id") == run_id:
                    events.append(event)
    return events, errors


def _completed_external_loads(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize completed GPU loads while preserving complete KV groups."""
    signatures: list[dict[str, Any]] = []
    invalid: list[str] = []
    for event in events:
        if event.get("event") != "external_gpu_load_completed":
            continue
        request_id = str(event.get("request_id") or "")
        if event.get("success") is not True:
            invalid.append(f"{request_id}:load_failed")
            continue
        block_tokens = int(event.get("block_tokens", 0) or 0)
        expected_groups = int(event.get("expected_kv_groups", 0) or 0)
        prefill_scope = str(event.get("prefill_scope") or "")
        sources = event.get("key_source_classes")
        if (
            not request_id
            or block_tokens <= 0
            or expected_groups <= 0
            or prefill_scope not in {"initial", "post_preemption"}
            or not isinstance(sources, list)
        ):
            invalid.append(f"{request_id}:missing_geometry")
            continue

        by_position: dict[int, list[dict[str, Any]]] = defaultdict(list)
        valid_sources = True
        for source in sources:
            if not isinstance(source, dict):
                valid_sources = False
                break
            try:
                position = int(source["logical_position"])
                group_index = int(source["group_index"])
                key_id = str(source["key_id"])
                tier = str(source["source"])
            except (KeyError, TypeError, ValueError):
                valid_sources = False
                break
            if not key_id or tier not in {"cpu_primary", "ssd_promotion"}:
                valid_sources = False
                break
            by_position[position].append(
                {
                    "key_id": key_id,
                    "logical_position": position,
                    "group_index": group_index,
                    "source": tier,
                    **(
                        {
                            "external_kv_access_latency_us": source[
                                "external_kv_access_latency_us"
                            ]
                        }
                        if "external_kv_access_latency_us" in source
                        else {}
                    ),
                }
            )
        expected = set(range(expected_groups))
        complete = valid_sources and all(
            len(group) == expected_groups
            and {item["group_index"] for item in group} == expected
            and len({item["source"] for item in group}) == 1
            for group in by_position.values()
        )
        if not complete:
            invalid.append(f"{request_id}:incomplete_kv_group")
            continue
        ordered_sources = [
            item
            for position in sorted(by_position)
            for item in sorted(by_position[position], key=lambda row: row["group_index"])
        ]
        signatures.append(
            {
                "request_id": request_id,
                "position_basis": str(event.get("position_basis") or "prepare_key_order"),
                "position_scope": (
                    "full_prefix"
                    if event.get("position_basis")
                    in {
                        "promotion_plan_prefix",
                        "direct_ready_lookup_prefix",
                        "verified_lookup_prefix",
                        "lookup_prefix_base",
                    }
                    else "load_batch_only"
                ),
                "blocks": len(by_position),
                "tokens": len(by_position) * block_tokens,
                "block_tokens": block_tokens,
                "expected_kv_groups": expected_groups,
                "prefill_scope": prefill_scope,
                "key_sources": ordered_sources,
                "external_kv_access_latency_us": (
                    _external_kv_access_latency(event, ordered_sources, block_tokens)
                ),
            }
        )
    result = {
        "available": bool(signatures or invalid),
        "valid": not invalid,
        "invalid_reasons": invalid,
        "completed_request_count": len(signatures),
        "completed_request_signatures": signatures,
        "completed_tokens": sum(row["tokens"] for row in signatures),
    }
    result["external_kv_access_latency_us"] = (
        _aggregate_external_kv_access_latency(signatures)
    )
    return result


_EXTERNAL_KV_ACCESS_SOURCES = ("cpu_primary", "ssd_promotion")
_EXTERNAL_KV_ACCESS_SCHEMA = "saver.external-kv-access-latency.v1"
_EXTERNAL_KV_ACCESS_DEFINITION = (
    "external CPU/SSD-to-GPU recovery access latency from prepare_load entry "
    "through complete_load completion; not time to first token (TTFT)"
)


def _latency_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _external_kv_access_latency(
    event: dict[str, Any],
    sources: list[dict[str, Any]],
    block_tokens: int,
) -> dict[str, Any]:
    """Validate and preserve one prepare-to-complete physical load sample."""
    batch = _latency_number(event.get("external_kv_access_batch_latency_us"))
    per_block = _latency_number(event.get("external_kv_access_latency_us"))
    physical_blocks = len(sources)
    physical_tokens = physical_blocks * block_tokens
    source_counts = {
        source: sum(item["source"] == source for item in sources)
        for source in _EXTERNAL_KV_ACCESS_SOURCES
    }
    missing = batch is None and per_block is None
    reasons: list[str] = []
    if not missing:
        if batch is None or per_block is None:
            reasons.append("latency_fields_incomplete")
        if event.get("physical_key_blocks") != physical_blocks:
            reasons.append("physical_key_blocks_mismatch")
        if event.get("physical_key_tokens") != physical_tokens:
            reasons.append("physical_key_tokens_mismatch")
        for source, count in source_counts.items():
            if event.get(f"{source}_physical_key_blocks") != count:
                reasons.append(f"{source}_physical_key_blocks_mismatch")
            if event.get(f"{source}_physical_key_tokens") != count * block_tokens:
                reasons.append(f"{source}_physical_key_tokens_mismatch")
        if (
            batch is not None
            and per_block is not None
            and not math.isclose(
                batch,
                per_block * physical_blocks,
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
        ):
            reasons.append("batch_per_physical_key_block_latency_mismatch")
        for item in sources:
            item_latency = _latency_number(
                item.get("external_kv_access_latency_us")
            )
            if (
                per_block is None
                or item_latency is None
                or not math.isclose(
                    item_latency,
                    per_block,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
            ):
                reasons.append("key_source_latency_mismatch")
                break
    valid = not missing and not reasons
    return {
        "schema_version": _EXTERNAL_KV_ACCESS_SCHEMA,
        "definition": _EXTERNAL_KV_ACCESS_DEFINITION,
        "available": not missing,
        "valid": valid,
        "invalid_reasons": reasons if not missing else ["latency_missing"],
        "batch_latency_us": batch if valid else None,
        "per_physical_key_block_latency_us": per_block if valid else None,
        "physical_key_blocks": physical_blocks,
        "physical_key_tokens": physical_tokens,
        "by_source": {
            source: {
                "available": valid and count > 0,
                "physical_key_blocks": count,
                "physical_key_tokens": count * block_tokens,
                "mean": per_block if valid and count > 0 else None,
            }
            for source, count in source_counts.items()
        },
    }


def _unavailable_external_kv_access_latency(*reasons: str) -> dict[str, Any]:
    return {
        "schema_version": _EXTERNAL_KV_ACCESS_SCHEMA,
        "definition": _EXTERNAL_KV_ACCESS_DEFINITION,
        "available": False,
        "valid": False,
        "invalid_reasons": list(reasons) or ["latency_missing"],
        "batch_count": 0,
        "physical_key_blocks": 0,
        "physical_key_tokens": 0,
        "mean": None,
        "physical_key_block_weighted_mean": None,
        "physical_key_token_weighted_mean": None,
        "by_source": {
            source: {
                "available": False,
                "physical_key_blocks": 0,
                "physical_key_tokens": 0,
                "mean": None,
            }
            for source in _EXTERNAL_KV_ACCESS_SOURCES
        },
    }


def _aggregate_external_kv_access_latency(
    signatures: list[dict[str, Any]],
) -> dict[str, Any]:
    if not signatures:
        return _unavailable_external_kv_access_latency("no_external_physical_loads")
    samples = [row.get("external_kv_access_latency_us") for row in signatures]
    invalid_reasons = [
        f"{row.get('request_id', '')}:{reason}"
        for row, sample in zip(signatures, samples, strict=True)
        if not isinstance(sample, dict) or sample.get("valid") is not True
        for reason in (
            sample.get("invalid_reasons", ["latency_missing"])
            if isinstance(sample, dict)
            else ["latency_missing"]
        )
    ]
    if invalid_reasons:
        return _unavailable_external_kv_access_latency(*invalid_reasons)

    physical_blocks = sum(int(sample["physical_key_blocks"]) for sample in samples)
    physical_tokens = sum(int(sample["physical_key_tokens"]) for sample in samples)
    block_numerator = sum(
        float(sample["per_physical_key_block_latency_us"])
        * int(sample["physical_key_blocks"])
        for sample in samples
    )
    token_numerator = sum(
        float(sample["per_physical_key_block_latency_us"])
        * int(sample["physical_key_tokens"])
        for sample in samples
    )
    by_source: dict[str, Any] = {}
    for source in _EXTERNAL_KV_ACCESS_SOURCES:
        source_blocks = sum(
            int(sample["by_source"][source]["physical_key_blocks"])
            for sample in samples
        )
        source_tokens = sum(
            int(sample["by_source"][source]["physical_key_tokens"])
            for sample in samples
        )
        source_numerator = sum(
            float(sample["per_physical_key_block_latency_us"])
            * int(sample["by_source"][source]["physical_key_blocks"])
            for sample in samples
        )
        by_source[source] = {
            "available": source_blocks > 0,
            "physical_key_blocks": source_blocks,
            "physical_key_tokens": source_tokens,
            "mean": source_numerator / source_blocks if source_blocks else None,
        }
    block_mean = block_numerator / physical_blocks
    return {
        "schema_version": _EXTERNAL_KV_ACCESS_SCHEMA,
        "definition": _EXTERNAL_KV_ACCESS_DEFINITION,
        "available": True,
        "valid": True,
        "invalid_reasons": [],
        "batch_count": len(samples),
        "physical_key_blocks": physical_blocks,
        "physical_key_tokens": physical_tokens,
        "mean": block_mean,
        "physical_key_block_weighted_mean": block_mean,
        "physical_key_token_weighted_mean": token_numerator / physical_tokens,
        "by_source": by_source,
    }


def _completed_active_kv_streaming(events: list[dict[str, Any]]) -> dict[str, Any]:
    signatures: list[dict[str, Any]] = []
    invalid: list[str] = []
    for event in events:
        if event.get("event") != "active_kv_streaming_completed":
            continue
        request_id = str(event.get("request_id") or "")
        source_blocks = int(event.get("source_blocks", 0) or 0)
        completed_layers = int(event.get("completed_layers", 0) or 0)
        h2d_bytes = int(event.get("h2d_bytes", 0) or 0)
        if (
            event.get("success") is not True
            or not request_id
            or source_blocks <= 0
            or completed_layers <= 0
            or h2d_bytes <= 0
        ):
            invalid.append(f"{request_id}:active_kv_incomplete")
            continue
        signatures.append(
            {
                "request_id": request_id,
                "source_blocks": source_blocks,
                "completed_layers": completed_layers,
                "h2d_bytes": h2d_bytes,
                "success": True,
            }
        )
    return {
        "available": bool(signatures or invalid),
        "valid": not invalid,
        "invalid_reasons": invalid,
        "completed_request_count": len(signatures),
        "completed_request_signatures": signatures,
    }


def aggregate_metrics(
    root: str | Path,
    expected_run_id: str,
    *,
    expected_recovery_scored_request_ids: set[str] | None = None,
    expected_worker_world_size: int | None = None,
) -> dict[str, Any]:
    """Reduce raw events into counters, latency distributions and GPU loads."""
    if expected_worker_world_size is not None and (
        type(expected_worker_world_size) is not int
        or expected_worker_world_size <= 0
    ):
        raise ValueError("expected worker world size must be a positive integer")
    _flush_all()
    directory = Path(root)
    if not directory.is_dir():
        return {}
    events, parse_errors = _load_events(directory, expected_run_id)
    counts: dict[str, int] = defaultdict(int)
    successes: dict[str, int] = defaultdict(int)
    failures: dict[str, int] = defaultdict(int)
    failure_codes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    event_bytes: dict[str, int] = defaultdict(int)
    event_blocks: dict[str, int] = defaultdict(int)
    event_tokens: dict[str, int] = defaultdict(int)
    latency_samples: dict[str, list[float]] = defaultdict(list)
    phase_samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    gpu_apc_totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gpu_apc_reasons: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    request_preemption_totals: dict[str, int] = defaultdict(int)
    request_preemption_policies: dict[str, int] = defaultdict(int)
    request_preemption_scheduling_policies: dict[str, int] = defaultdict(int)
    initial_gpu_prefix_blocks: dict[str, int] = {}
    processes: set[tuple[str, int]] = set()
    identity: dict[str, Any] = {}
    process_identities: list[dict[str, Any]] = []
    process_records: list[dict[str, Any]] = []
    cache_geometry: dict[str, Any] | None = None
    cpu_completed_keys: set[str] = set()
    ssd_completed_keys: set[str] = set()

    for event in events:
        name = str(event.get("event") or "unknown")
        count = int(event.get("event_count", 1) or 1)
        counts[name] += count
        event_bytes[name] += int(event.get("completed_bytes", event.get("bytes", 0)) or 0)
        event_blocks[name] += int(event.get("completed_blocks", event.get("blocks", 0)) or 0)
        event_tokens[name] += int(event.get("tokens", 0) or 0)
        if event.get("success") is True:
            successes[name] += count
        elif event.get("success") is False:
            failures[name] += count
            failure_codes[name][str(event.get("failure_code") or "unknown")] += count
        if event.get("latency_s") is not None and event.get("success") is True:
            latency_samples[name].append(float(event["latency_s"]) * 1_000_000.0)
        for field, value in event.items():
            if field.endswith("_us") and isinstance(value, (int, float)) and value >= 0:
                phase_samples[name][field].append(float(value))
        for field in _GPU_APC_FUNNEL_FIELDS.get(name, ()):
            value = event.get(field)
            if isinstance(value, (bool, int, float)):
                gpu_apc_totals[name][field] += int(value)
        if name in _GPU_APC_FUNNEL_FIELDS and event.get("reason"):
            gpu_apc_reasons[name][str(event["reason"])] += count
        if name == "request_preemption_applied":
            for field in _REQUEST_PREEMPTION_FIELDS:
                value = event.get(field)
                if isinstance(value, (bool, int, float)):
                    request_preemption_totals[field] += int(value)
            request_preemption_policies[str(event["policy"])] += count
            request_preemption_scheduling_policies[
                str(event["scheduling_policy"])
            ] += count
        if name == "native_request_terminal" and event.get("success") is True:
            initial_gpu_prefix_blocks[str(event["request_id"])] = int(
                event.get("initial_gpu_prefix_blocks", 0)
            )
        processes.add((str(event.get("role") or "unknown"), int(event.get("pid", 0) or 0)))
        if name == "process_start":
            process_identity = {
                "commit": str(event.get("git_commit") or ""),
                "dirty": bool(event.get("git_dirty", True)),
                "model_id": str(event.get("model_id") or ""),
                "server_port": int(event.get("server_port", 0) or 0),
                "python_executable": str(event.get("python_executable") or ""),
                "saver_metrics_module_path": str(
                    event.get("saver_metrics_module_path") or ""
                ),
                "saver_spec_module_path": str(
                    event.get("saver_spec_module_path") or ""
                ),
                "saver_manager_module_path": str(
                    event.get("saver_manager_module_path") or ""
                ),
                "saver_policy_module_path": str(
                    event.get("saver_policy_module_path") or ""
                ),
                "saver_repo_path": str(event.get("saver_repo_path") or ""),
                "vllm_module_path": str(event.get("vllm_module_path") or ""),
                "vllm_offloading_scheduler_module_path": str(
                    event.get("vllm_offloading_scheduler_module_path") or ""
                ),
                "vllm_offloading_worker_module_path": str(
                    event.get("vllm_offloading_worker_module_path") or ""
                ),
            }
            process_identities.append(process_identity)
            process_records.append(
                {
                    "role": str(event.get("process_role") or ""),
                    "rank": event.get("process_rank"),
                    "world_size": event.get("process_world_size"),
                    "pid": int(event.get("pid", 0) or 0),
                }
            )
            if not identity:
                identity = dict(process_identity)
        if name == "cache_geometry" and event.get("success") is True:
            cache_geometry = {
                field: int(event.get(field, 0) or 0)
                for field in (
                    "block_tokens",
                    "expected_kv_groups",
                    "gpu_logical_blocks",
                    "cpu_logical_blocks",
                    "ssd_logical_blocks",
                    "cpu_physical_key_blocks",
                    "ssd_physical_key_blocks",
                    "physical_key_block_bytes",
                    "logical_block_bytes",
                    "cpu_bytes",
                    "ssd_bytes",
                )
            }
        if name == "cpu_store_complete" and event.get("success") is True:
            cpu_completed_keys.update(
                str(key_id) for key_id in event.get("completed_key_ids", ())
            )
        if name == "ssd_store_complete" and event.get("success") is True:
            ssd_completed_keys.update(
                str(key_id) for key_id in event.get("completed_key_ids", ())
            )

    identity_variants: list[dict[str, Any]] = []
    for value in process_identities:
        if value not in identity_variants:
            identity_variants.append(value)
    if identity:
        required_identity_strings = (
            "commit",
            "model_id",
            "python_executable",
            "saver_metrics_module_path",
            "saver_spec_module_path",
            "saver_manager_module_path",
            "saver_policy_module_path",
            "saver_repo_path",
            "vllm_module_path",
            "vllm_offloading_scheduler_module_path",
            "vllm_offloading_worker_module_path",
        )
        reported_worker_world_sizes = {
            item["world_size"]
            for item in process_records
            if item["role"] == "worker"
            and type(item["world_size"]) is int
            and item["world_size"] > 0
        }
        expected_worker_world_size = (
            next(iter(reported_worker_world_sizes))
            if expected_worker_world_size is None
            and len(reported_worker_world_sizes) == 1
            else 1 if expected_worker_world_size is None else expected_worker_world_size
        )
        scheduler_pids = {
            item["pid"]
            for item in process_records
            if item["role"] == "scheduler" and item["pid"] > 0
        }
        worker_pids_by_rank: dict[int, set[int]] = defaultdict(set)
        worker_world_sizes: set[int] = set()
        for item in process_records:
            if item["role"] != "worker":
                continue
            rank = item["rank"]
            world_size = item["world_size"]
            if isinstance(rank, int) and not isinstance(rank, bool):
                worker_pids_by_rank[rank].add(item["pid"])
            if isinstance(world_size, int) and not isinstance(world_size, bool):
                worker_world_sizes.add(world_size)
        expected_worker_ranks = set(range(expected_worker_world_size))
        process_coverage_valid = (
            len(scheduler_pids) == 1
            and set(worker_pids_by_rank) == expected_worker_ranks
            and all(
                len(pids) == 1 and next(iter(pids)) > 0
                for pids in worker_pids_by_rank.values()
            )
            and len(
                {
                    pid
                    for pids in worker_pids_by_rank.values()
                    for pid in pids
                }
            )
            == expected_worker_world_size
            and worker_world_sizes == {expected_worker_world_size}
        )
        identity.update(
            {
                "valid": len(identity_variants) == 1
                and all(identity.get(field) for field in required_identity_strings)
                and int(identity.get("server_port", 0) or 0) > 0
                and process_coverage_valid,
                "process_start_event_count": len(process_identities),
                "variant_count": len(identity_variants),
                "process_coverage": {
                    "valid": process_coverage_valid,
                    "expected_worker_world_size": expected_worker_world_size,
                    "scheduler_pids": sorted(scheduler_pids),
                    "worker_pids_by_rank": {
                        str(rank): sorted(pids)
                        for rank, pids in sorted(worker_pids_by_rank.items())
                    },
                    "worker_world_sizes": sorted(worker_world_sizes),
                },
            }
        )
    external = _completed_external_loads(events)
    active_kv_streaming = _completed_active_kv_streaming(events)
    quiescence_events = [
        event
        for event in events
        if event.get("event") == "native_run_quiescent"
        and event.get("success") is True
    ]
    latest_quiescence = max(
        quiescence_events,
        key=lambda event: int(event.get("timestamp_ns", 0) or 0),
        default=None,
    )
    prefix_closure_shadow = (
        latest_quiescence.get("prefix_closure_shadow")
        if latest_quiescence is not None
        else None
    )
    erc_decision_funnel = (
        latest_quiescence.get("erc_decision_funnel")
        if latest_quiescence is not None
        else None
    )
    if erc_decision_funnel is None:
        erc_decision_funnel = {
            "available": False,
            "valid": True,
            "opportunities": 0,
            "eligible": 0,
            "source_safe": 0,
            "backing_safe": 0,
            "strict_new": 0,
            "selected": 0,
            "application_join_required": 0,
            "joined_applications": 0,
            "exact_applied": 0,
            "missing_applications": 0,
            "eligibility_reasons": {},
            "duplicate_opportunities": 0,
            "duplicate_applications": 0,
            "orphan_applications": 0,
        }
    expected_recovery_events = [
        event
        for event in events
        if str(event.get("event") or "").startswith("expected_recovery_")
    ]
    expected_recovery_shadow: dict[str, Any] | None = None
    if expected_recovery_events:
        from src.saver.engine.expected_recovery import (
            evaluate_expected_recovery_events,
        )

        expected_recovery_shadow = evaluate_expected_recovery_events(
            expected_recovery_events,
            scored_request_ids=expected_recovery_scored_request_ids,
        )
        checks = dict(expected_recovery_shadow["gate"]["checks"])
        checks["event_stream_parse_errors==0"] = not parse_errors
        expected_recovery_shadow["event_stream"] = {
            "event_count": len(expected_recovery_events),
            "max_timestamp_ns": max(
                (
                    int(event.get("timestamp_ns", 0) or 0)
                    for event in expected_recovery_events
                ),
                default=0,
            ),
            "parse_errors": tuple(parse_errors),
        }
        expected_recovery_shadow["gate"] = {
            "passes": all(checks.values()),
            "checks": checks,
            "failures": tuple(
                name for name, passed in checks.items() if not passed
            ),
        }
    latency_us = {name: _distribution(samples) for name, samples in latency_samples.items()}
    phase_latency_us = {
        name: {field: _distribution(samples) for field, samples in fields.items()}
        for name, fields in phase_samples.items()
    }
    terminal_events = [
        event
        for event in events
        if event.get("event") == "native_request_terminal"
        and event.get("success") is True
    ]
    terminal_ids = [
        str(event.get("request_id") or "")
        for event in terminal_events
    ]
    terminal_counts = Counter(terminal_ids)
    summary = {
        "metrics_run_id": expected_run_id,
        "identity": identity,
        "metrics_processes": [f"{role}:p{pid}" for role, pid in sorted(processes)],
        "parse_errors": parse_errors,
        "event_counts": dict(counts),
        "event_successes": dict(successes),
        "event_failures": dict(failures),
        "event_failure_codes": {name: dict(codes) for name, codes in failure_codes.items()},
        "event_bytes": dict(event_bytes),
        "event_blocks": dict(event_blocks),
        "event_tokens": dict(event_tokens),
        "latency_us": latency_us,
        "phase_latency_us": phase_latency_us,
        "gpu_apc_funnel": {
            name: {
                "totals": dict(gpu_apc_totals[name]),
                "reasons": dict(gpu_apc_reasons[name]),
            }
            for name in _GPU_APC_FUNNEL_FIELDS
        },
        "request_preemption": {
            "count": int(counts.get("request_preemption_applied", 0)),
            "totals": dict(request_preemption_totals),
            "policies": dict(request_preemption_policies),
            "scheduling_policies": dict(
                request_preemption_scheduling_policies
            ),
        },
        "initial_gpu_prefix_blocks": (
            initial_gpu_prefix_blocks
        ),
        "external_gpu_loads": external,
        "external_kv_access_latency_us": external[
            "external_kv_access_latency_us"
        ],
        "active_kv_streaming": active_kv_streaming,
        "erc_decision_funnel": erc_decision_funnel,
        "native_request_terminals": {
            "available": bool(terminal_ids),
            "valid": bool(terminal_ids)
            and "" not in terminal_counts
            and all(count == 1 for count in terminal_counts.values()),
            "request_ids": sorted(terminal_counts),
            "duplicate_request_ids": sorted(
                request_id
                for request_id, count in terminal_counts.items()
                if count != 1
            ),
            "last_timestamp_ns": max(
                (int(event.get("timestamp_ns", 0) or 0) for event in terminal_events),
                default=None,
            ),
        },
        "native_run_quiescence": {
            "available": bool(quiescence_events),
            "valid": bool(quiescence_events)
            and all(
                all(
                    _has_exact_zero(event, field)
                    for field in (
                        "active_requests",
                        "transfer_jobs",
                        "tier_pending_jobs",
                        "primary_inflight_blocks",
                        "promotion_work",
                    )
                )
                for event in quiescence_events
            ),
            "event_count": len(quiescence_events),
            "last_timestamp_ns": max(
                (
                    int(event.get("timestamp_ns", 0) or 0)
                    for event in quiescence_events
                ),
                default=None,
            ),
        },
        "cache_geometry": {
            "available": cache_geometry is not None,
            "valid": cache_geometry is not None,
            **(cache_geometry or {}),
        },
        "tier_store_path": {
            "cpu_completed_key_blocks": len(cpu_completed_keys),
            "ssd_completed_key_blocks": len(ssd_completed_keys),
            "cpu_ssd_overlap_key_blocks": len(
                cpu_completed_keys & ssd_completed_keys
            ),
        },
    }
    if expected_recovery_shadow is not None:
        summary["expected_recovery_shadow"] = expected_recovery_shadow
    if prefix_closure_shadow is not None:
        summary["prefix_closure_shadow"] = prefix_closure_shadow
    return summary


__all__ = ["OffloadMetrics", "aggregate_metrics"]
