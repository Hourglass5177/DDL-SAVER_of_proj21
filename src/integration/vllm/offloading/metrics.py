"""Run-scoped, process-sharded telemetry for SAVER offloading."""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from statistics import mean
from pathlib import Path
from typing import Any

from src.saver.telemetry.jsonl import load_jsonl_objects


_SSD_PHASE_FIELDS = {
    "ssd_store_complete": (
        "queue_wait_us",
        "snapshot_copy_us",
        "encode_checksum_us",
        "write_us",
        "data_sync_us",
        "rename_dir_sync_us",
        "index_commit_us",
        "evict_us",
        "total_worker_us",
    ),
    "ssd_load_complete": (
        "queue_wait_us",
        "index_lookup_us",
        "read_us",
        "decode_checksum_us",
        "cpu_commit_us",
        "total_worker_us",
    ),
}

_TRANSFER_PHASE_FIELDS = (
    "staging_acquire_us",
    "host_pack_us",
    "mapping_prepare_us",
    "kernel_submit_us",
    "host_unpack_us",
)


class OffloadMetrics:
    _locks_guard = threading.Lock()
    _path_locks: dict[Path, threading.Lock] = {}
    _sinks: dict[Path, "_MetricsSink"] = {}

    def __init__(
        self,
        root: str,
        run_id: str,
        role: str,
        *,
        mode: str = "diagnostic",
    ) -> None:
        self.run_id = run_id or "unscoped"
        self.role = role
        self.mode = str(mode).lower()
        if self.mode not in {"off", "summary", "diagnostic"}:
            raise ValueError("metrics mode must be off, summary, or diagnostic")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f"{self.run_id}.{role}.p{os.getpid()}.jsonl"
        with self._locks_guard:
            self._lock = self._path_locks.setdefault(self.path, threading.Lock())
            self._sink = self._sinks.get(self.path)
            if self._sink is None:
                self._sink = _MetricsSink(self.path, self._lock)
                self._sinks[self.path] = self._sink
        self.record(
            "process_start",
            git_commit=os.environ.get("SAVER_GIT_COMMIT", ""),
            git_dirty=os.environ.get("SAVER_GIT_DIRTY", "1") == "1",
            model_id=os.environ.get("SAVER_MODEL_ID", ""),
            server_port=int(os.environ.get("SAVER_SERVER_PORT", "0") or 0),
        )

    def record(self, event: str, **fields: Any) -> None:
        if self.mode == "off":
            return
        if self.mode == "summary" and event == "ssd_store_published":
            # ssd_store_complete carries the same exact completed key set and
            # physical bytes without one synchronous event per block.
            return
        payload = {
            "schema_version": 4,
            "run_id": self.run_id,
            "role": self.role,
            "pid": os.getpid(),
            "timestamp_ns": time.time_ns(),
            "event": event,
            **fields,
        }
        line = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        self._sink.append(line.encode("utf-8"))
        if self.mode == "diagnostic":
            self._sink.flush()

    def flush(self) -> None:
        self._sink.flush()


class _MetricsSink:
    """Process-local buffered append sink shared by metrics producers."""

    _FLUSH_BYTES = 256 * 1024
    _FLUSH_INTERVAL_NS = 100_000_000

    def __init__(self, path: Path, lock: threading.Lock) -> None:
        self.path = path
        self._lock = lock
        self._fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        self._buffer = bytearray()
        self._last_flush_ns = 0

    def append(self, payload: bytes) -> None:
        with self._lock:
            self._buffer.extend(payload)
            now_ns = time.monotonic_ns()
            if (
                len(self._buffer) >= self._FLUSH_BYTES
                or now_ns - self._last_flush_ns >= self._FLUSH_INTERVAL_NS
            ):
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        view = memoryview(self._buffer)
        offset = 0
        while offset < len(view):
            written = os.write(self._fd, view[offset:])
            if written <= 0:
                raise OSError("short metrics write")
            offset += written
        view.release()
        self._buffer.clear()
        self._last_flush_ns = time.monotonic_ns()


def _flush_metric_sinks() -> None:
    with OffloadMetrics._locks_guard:
        sinks = tuple(OffloadMetrics._sinks.values())
    for sink in sinks:
        try:
            sink.flush()
        except OSError:
            pass


atexit.register(_flush_metric_sinks)


def aggregate_metrics(root: str | Path, expected_run_id: str) -> dict[str, Any]:
    _flush_metric_sinks()
    counts: dict[str, int] = {}
    byte_counts: dict[str, int] = {}
    token_counts: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    success_counts: dict[str, int] = {}
    success_block_counts: dict[str, int] = {}
    success_token_counts: dict[str, int] = {}
    transfer_engine_blocks: dict[str, dict[str, int]] = {
        "gpu_to_cpu": {},
        "cpu_to_gpu": {},
    }
    transfer_engine_batches: dict[str, dict[str, int]] = {
        "gpu_to_cpu": {},
        "cpu_to_gpu": {},
    }
    completed_block_counts: dict[str, int] = {}
    completed_byte_counts: dict[str, int] = {}
    latency_samples_us: dict[str, list[float]] = {}
    ssd_phase_samples_us: dict[str, dict[str, list[float]]] = {
        event: {field: [] for field in fields}
        for event, fields in _SSD_PHASE_FIELDS.items()
    }
    transfer_phase_samples_us: dict[str, dict[str, list[float]]] = {
        event: {field: [] for field in _TRANSFER_PHASE_FIELDS}
        for event in ("gpu_to_cpu_complete", "cpu_to_gpu_complete")
    }
    durability_counts: dict[str, int] = {}
    failures: dict[str, int] = {}
    failure_codes: dict[str, dict[str, int]] = {}
    resource_skipped_key_counts: dict[str, int] = {}
    processes: set[tuple[str, int]] = set()
    mlt_requested = ""
    mlt_effective = ""
    mlt_qualification: dict[str, Any] = {}
    fallback_reasons: dict[str, int] = {}
    admission_accepts = 0
    admission_rejects = 0
    policy_decisions: dict[str, dict[str, int]] = {}
    policy_reasons: dict[str, int] = {}
    policy_backing_tiers: dict[str, int] = {}
    policy_unavailable_fields: dict[str, int] = {}
    policy_feedback: dict[str, int] = {}
    policy_fallbacks: dict[str, int] = {}
    policy_weight_updates = 0
    policy_feature_summary: dict[str, Any] = {}
    policy_feature_timestamp = -1
    backing_admissions = {"accepted": 0, "rejected": 0}
    backing_admission_reasons: dict[str, int] = {}
    sticky_store_upgrades: dict[str, int] = {}
    backing_deferred_reasons: dict[str, int] = {}
    backing_submitted_reasons: dict[str, int] = {}
    backing_submitted_blocks = 0
    backing_submitted_bytes = 0
    store_prefix_events = 0
    store_prefix_blocks = 0
    store_logical_content_blocks = 0
    store_existing_cpu_blocks = 0
    store_existing_cpu_available = 0
    store_admitted_blocks = 0
    store_rejected_blocks = 0
    store_requested_backing_blocks = 0
    promotion_wait_reasons: dict[str, int] = {}
    promotion_fallback_reasons: dict[str, int] = {}
    promotion_reserved_count = 0
    promotion_released_reasons: dict[str, int] = {}
    promotion_wait_transition_count = 0
    promotion_terminal_request_count = 0
    promotion_duplicate_terminal_count = 0
    promotion_fallback_before_io = 0
    promotion_fallback_during_io = 0
    promotion_terminal_request_ids: set[str] = set()
    promotion_queue_wait_samples_us: list[float] = []
    promotion_plan_elapsed_samples_us: list[float] = []
    ssd_job_origins: dict[str, dict[str, int]] = {
        "ssd_store_complete": {},
        "ssd_load_complete": {},
    }
    ssd_key_events: list[tuple[int, str, tuple[str, ...], int]] = []
    promotion_gpu_key_events: list[tuple[int, tuple[str, ...]]] = []
    capacity_completed_request_ids: set[str] = set()
    capacity_complete_tokens = 0
    capacity_cpu_complete_tokens = 0
    capacity_ssd_complete_tokens = 0
    git_commit = ""
    git_dirty = True
    model_id = ""
    server_port = 0
    max_schema_version = 1
    parse_errors: list[dict[str, Any]] = []
    root_path = Path(root)
    if not root_path.is_dir():
        return {}
    for path in root_path.glob(f"{expected_run_id}.*.jsonl"):
        path_events, path_errors = load_jsonl_objects([path])
        parse_errors.extend(path_errors)
        for event in path_events:
            if event.get("run_id") != expected_run_id:
                continue
            name = str(event.get("event", "unknown"))
            event_count = max(1, int(event.get("event_count", 1) or 1))
            counts[name] = counts.get(name, 0) + event_count
            size = int(event.get("bytes", 0) or 0)
            byte_counts[name] = byte_counts.get(name, 0) + size
            token_counts[name] = token_counts.get(name, 0) + int(event.get("tokens", 0) or 0)
            block_counts[name] = block_counts.get(name, 0) + int(event.get("blocks", 0) or 0)
            if (
                name == "capacity_external_gpu_load_completed"
                and event.get("success") is True
            ):
                request_id = str(event.get("request_id", "") or "")
                if request_id:
                    capacity_completed_request_ids.add(request_id)
                capacity_complete_tokens += int(
                    event.get("complete_tokens", 0) or 0
                )
                capacity_cpu_complete_tokens += int(
                    event.get("cpu_complete_tokens", 0) or 0
                )
                capacity_ssd_complete_tokens += int(
                    event.get("ssd_complete_tokens", 0) or 0
                )
            completed_block_counts[name] = completed_block_counts.get(name, 0) + int(
                event.get(
                    "completed_blocks",
                    event.get("blocks", 0) if event.get("success") is True else 0,
                )
                or 0
            )
            schema_version = int(event.get("schema_version", 1) or 1)
            max_schema_version = max(max_schema_version, schema_version)
            completed_byte_counts[name] = completed_byte_counts.get(name, 0) + int(
                event.get(
                    "completed_bytes",
                    event.get("bytes", 0)
                    if schema_version >= 2 or event.get("success") is True
                    else 0,
                )
                or 0
            )
            if name in {"ssd_store_complete", "ssd_load_complete"}:
                origin = str(event.get("origin", "unknown") or "unknown")
                origins = ssd_job_origins[name]
                origins[origin] = origins.get(origin, 0) + 1
                completed_keys = tuple(
                    str(key) for key in (event.get("completed_key_ids") or [])
                )
                completed_bytes = int(event.get("completed_bytes", 0) or 0)
                if completed_keys and completed_bytes > 0:
                    ssd_key_events.append(
                        (
                            int(event.get("timestamp_ns", 0) or 0),
                            name,
                            completed_keys,
                            completed_bytes,
                        )
                    )
            elif name == "promotion_gpu_load_completed" and event.get("success") is True:
                completed_keys = tuple(
                    str(key) for key in (event.get("completed_key_ids") or [])
                )
                if completed_keys:
                    promotion_gpu_key_events.append(
                        (int(event.get("timestamp_ns", 0) or 0), completed_keys)
                    )
            latency_s = event.get("latency_s")
            if event.get("success") is True and latency_s is not None:
                try:
                    latency_us = float(latency_s) * 1_000_000.0
                except (TypeError, ValueError):
                    latency_us = -1.0
                if latency_us >= 0:
                    latency_samples_us.setdefault(name, []).append(latency_us)
            if event.get("success") is False:
                failures[name] = failures.get(name, 0) + 1
                failure_code = str(event.get("failure_code", "unknown") or "unknown")
                codes = failure_codes.setdefault(name, {})
                codes[failure_code] = codes.get(failure_code, 0) + 1
            elif event.get("success") is True:
                success_counts[name] = success_counts.get(name, 0) + 1
                success_block_counts[name] = success_block_counts.get(name, 0) + int(
                    event.get("blocks", 0) or 0
                )
                success_token_counts[name] = success_token_counts.get(name, 0) + int(
                    event.get("tokens", 0) or 0
                )
                direction = {
                    "gpu_to_cpu_complete": "gpu_to_cpu",
                    "cpu_to_gpu_complete": "cpu_to_gpu",
                }.get(name)
                engine = str(event.get("engine", "") or "unknown")
                if direction is not None:
                    transfer_engine_blocks[direction][engine] = (
                        transfer_engine_blocks[direction].get(engine, 0)
                        + int(event.get("blocks", 0) or 0)
                    )
                    transfer_engine_batches[direction][engine] = (
                        transfer_engine_batches[direction].get(engine, 0) + 1
                    )
            resource_skipped_key_ids = event.get("resource_skipped_key_ids") or []
            if (
                isinstance(resource_skipped_key_ids, (list, tuple, set))
                and resource_skipped_key_ids
            ):
                resource_skipped_key_counts[name] = (
                    resource_skipped_key_counts.get(name, 0)
                    + len({str(key) for key in resource_skipped_key_ids})
                )
            if name in _SSD_PHASE_FIELDS:
                durability = str(event.get("durability", "unknown") or "unknown")
                durability_counts[durability] = durability_counts.get(durability, 0) + 1
                for field in _SSD_PHASE_FIELDS[name]:
                    value = event.get(field)
                    if value is None:
                        continue
                    try:
                        sample = float(value)
                    except (TypeError, ValueError):
                        continue
                    if sample >= 0:
                        ssd_phase_samples_us[name][field].append(sample)
            if name in transfer_phase_samples_us and event.get("success") is True:
                for field in _TRANSFER_PHASE_FIELDS:
                    value = event.get(field)
                    if value is None:
                        continue
                    try:
                        sample = float(value)
                    except (TypeError, ValueError):
                        continue
                    if sample >= 0:
                        transfer_phase_samples_us[name][field].append(sample)
            processes.add((str(event.get("role", "")), int(event.get("pid", 0))))
            if name == "process_start":
                git_commit = str(event.get("git_commit", "")) or git_commit
                git_dirty = bool(event.get("git_dirty", True))
                model_id = str(event.get("model_id", "")) or model_id
                server_port = int(event.get("server_port", 0) or server_port)
            elif name == "mlt_qualification":
                mlt_requested = str(event.get("requested", ""))
                mlt_effective = str(event.get("effective", ""))
                reason = str(event.get("reason", ""))
                mlt_qualification = {
                    key: event[key]
                    for key in (
                        "requested",
                        "effective",
                        "reason",
                        "storage_dtype",
                        "logical_dtype",
                        "layout",
                        "quant_mode",
                        "block_size",
                        "host_page_engine",
                        "staging_pool_max_bytes",
                        "performance_benchmark_blocks",
                        "performance_benchmark_repeats",
                        "mlt_roundtrip_us",
                        "native_roundtrip_us",
                        "mlt_native_ratio",
                        "performance_gate_max_slowdown",
                        "performance_gate_passed",
                    )
                    if key in event
                }
                if reason:
                    fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
            elif name == "admission":
                decision_count = max(1, int(event.get("decision_count", 1) or 1))
                if event.get("accepted") is True:
                    admission_accepts += decision_count
                elif event.get("accepted") is False:
                    admission_rejects += decision_count
            elif name == "policy_decision":
                decision_count = max(1, int(event.get("decision_count", 1) or 1))
                action = str(event.get("action", "unknown"))
                outcome = (
                    "accepted" if event.get("accepted") is True else "rejected"
                )
                action_counts = policy_decisions.setdefault(
                    action, {"accepted": 0, "rejected": 0}
                )
                action_counts[outcome] += decision_count
                reason = str(event.get("reason", "unknown"))
                policy_reasons[reason] = (
                    policy_reasons.get(reason, 0) + decision_count
                )
                backing = str(event.get("backing_tier", "none"))
                policy_backing_tiers[backing] = (
                    policy_backing_tiers.get(backing, 0) + decision_count
                )
                for field in event.get("unavailable_fields", []) or []:
                    field_name = str(field)
                    policy_unavailable_fields[field_name] = (
                        policy_unavailable_fields.get(field_name, 0)
                        + decision_count
                    )
            elif name == "policy_feedback":
                feedback = str(event.get("feedback", "unknown"))
                policy_feedback[feedback] = (
                    policy_feedback.get(feedback, 0) + event_count
                )
            elif name == "policy_fallback":
                reason = str(event.get("reason", "unknown"))
                policy_fallbacks[reason] = policy_fallbacks.get(reason, 0) + 1
            elif name == "policy_weight_update":
                policy_weight_updates += 1
            elif name == "policy_feature_summary":
                timestamp = int(event.get("timestamp_ns", 0) or 0)
                if timestamp >= policy_feature_timestamp:
                    policy_feature_timestamp = timestamp
                    policy_feature_summary = dict(event.get("features", {}) or {})
            elif name == "backing_admission":
                outcome = "accepted" if event.get("accepted") is True else "rejected"
                backing_admissions[outcome] += 1
                reason = str(event.get("reason", "unknown"))
                backing_admission_reasons[reason] = (
                    backing_admission_reasons.get(reason, 0) + 1
                )
            elif name == "sticky_store_upgrade":
                reason = str(event.get("reason", "unknown"))
                sticky_store_upgrades[reason] = (
                    sticky_store_upgrades.get(reason, 0) + 1
                )
            elif name == "ssd_backing_deferred":
                reason = str(event.get("reason", "unknown"))
                backing_deferred_reasons[reason] = (
                    backing_deferred_reasons.get(reason, 0) + 1
                )
            elif name == "ssd_backing_submitted":
                reason = str(event.get("reason", "unknown"))
                backing_submitted_reasons[reason] = (
                    backing_submitted_reasons.get(reason, 0) + 1
                )
                backing_submitted_blocks += int(event.get("blocks", 0) or 0)
                backing_submitted_bytes += int(event.get("bytes", 0) or 0)
            elif name == "store_prefix_admission":
                store_prefix_events += 1
                store_prefix_blocks += int(event.get("physical_blocks", 0) or 0)
                store_logical_content_blocks += int(
                    event.get("logical_content_blocks", 0) or 0
                )
                existing = event.get("existing_cpu_blocks")
                if existing is not None:
                    store_existing_cpu_available += 1
                    store_existing_cpu_blocks += int(existing or 0)
                store_admitted_blocks += int(event.get("admitted_blocks", 0) or 0)
                store_rejected_blocks += int(event.get("rejected_blocks", 0) or 0)
                store_requested_backing_blocks += int(
                    event.get("requested_backing_blocks", 0) or 0
                )
            elif name == "promotion_reservation_wait":
                promotion_wait_transition_count += 1
                reason = str(event.get("reason", "unknown"))
                promotion_wait_reasons[reason] = (
                    promotion_wait_reasons.get(reason, 0) + 1
                )
            elif name == "promotion_plan_reserved":
                promotion_reserved_count += 1
                request_id = str(event.get("request_id", "")).strip()
                if request_id and request_id in promotion_terminal_request_ids:
                    promotion_duplicate_terminal_count += 1
                else:
                    if request_id:
                        promotion_terminal_request_ids.add(request_id)
                    promotion_terminal_request_count += 1
                    value = event.get("queue_wait_us")
                    if value is not None:
                        promotion_queue_wait_samples_us.append(float(value))
            elif name == "promotion_fallback":
                reason = str(event.get("reason", "unknown"))
                promotion_fallback_reasons[reason] = (
                    promotion_fallback_reasons.get(reason, 0) + 1
                )
                request_id = str(event.get("request_id", "")).strip()
                fallback_stage = str(event.get("fallback_stage", "")).strip()
                if not fallback_stage:
                    # Historical events did not carry a stage. A preceding
                    # reservation is enough to classify this as an I/O-phase
                    # fallback without changing old raw artifacts.
                    fallback_stage = (
                        "during_io"
                        if request_id and request_id in promotion_terminal_request_ids
                        else "before_io"
                    )
                if fallback_stage == "during_io":
                    promotion_fallback_during_io += 1
                else:
                    promotion_fallback_before_io += 1
                    if request_id and request_id in promotion_terminal_request_ids:
                        promotion_duplicate_terminal_count += 1
                    else:
                        if request_id:
                            promotion_terminal_request_ids.add(request_id)
                        promotion_terminal_request_count += 1
                        value = event.get("queue_wait_us")
                        if value is not None:
                            promotion_queue_wait_samples_us.append(float(value))
            elif name == "promotion_plan_released":
                reason = str(event.get("reason", "unknown"))
                promotion_released_reasons[reason] = (
                    promotion_released_reasons.get(reason, 0) + 1
                )
                value = event.get("plan_elapsed_us")
                if value is not None:
                    promotion_plan_elapsed_samples_us.append(float(value))
    def latency_distribution(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
            }
        ordered = sorted(values)

        def percentile(q: float) -> float:
            if len(ordered) == 1:
                return ordered[0]
            position = (len(ordered) - 1) * q
            lower = int(position)
            upper = min(lower + 1, len(ordered) - 1)
            fraction = position - lower
            return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

        return {
            "count": len(ordered),
            "mean": mean(ordered),
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
            "max": ordered[-1],
        }

    tier_latency_us = {
        event: latency_distribution(latency_samples_us.get(event, []))
        for event in (
            "gpu_to_cpu_complete",
            "ssd_store_complete",
            "ssd_load_complete",
            "cpu_to_gpu_complete",
        )
    }
    ssd_phase_latency_us = {
        event: {
            field: latency_distribution(samples)
            for field, samples in fields.items()
        }
        for event, fields in ssd_phase_samples_us.items()
    }
    transfer_phase_latency_us = {
        event: {
            field: latency_distribution(samples)
            for field, samples in fields.items()
        }
        for event, fields in transfer_phase_samples_us.items()
    }
    stored_key_bytes: dict[str, int] = {}
    reused_written_keys: set[str] = set()
    for _, event_name, keys, completed_bytes in sorted(ssd_key_events):
        bytes_per_key = completed_bytes // max(1, len(keys))
        if event_name == "ssd_store_complete":
            for key in keys:
                stored_key_bytes[key] = bytes_per_key
        else:
            reused_written_keys.update(key for key in keys if key in stored_key_bytes)
    stored_bytes_with_later_load = sum(
        stored_key_bytes[key] for key in reused_written_keys
    )
    stored_bytes_with_keys = sum(stored_key_bytes.values())
    backing_utility = {
        "available": bool(stored_key_bytes),
        "written_keys": len(stored_key_bytes),
        "written_bytes": stored_bytes_with_keys,
        "later_loaded_keys": len(reused_written_keys),
        "later_loaded_bytes": stored_bytes_with_later_load,
        "key_fraction": (
            len(reused_written_keys) / len(stored_key_bytes)
            if stored_key_bytes
            else None
        ),
        "byte_fraction": (
            stored_bytes_with_later_load / stored_bytes_with_keys
            if stored_bytes_with_keys > 0
            else None
        ),
        "censoring": "right-censored-at-workload-end",
    }
    tier_chain_events = [
        (timestamp, event_name, keys)
        for timestamp, event_name, keys, _completed_bytes in ssd_key_events
    ] + [
        (timestamp, "promotion_gpu_load_completed", keys)
        for timestamp, keys in promotion_gpu_key_events
    ]
    stored_keys: set[str] = set()
    loaded_keys: set[str] = set()
    loaded_after_store_keys: set[str] = set()
    ssd_to_gpu_completed_keys: set[str] = set()
    same_run_roundtrip_completed_keys: set[str] = set()
    for _timestamp, event_name, keys in sorted(tier_chain_events):
        if event_name == "ssd_store_complete":
            stored_keys.update(keys)
        elif event_name == "ssd_load_complete":
            loaded_keys.update(keys)
            loaded_after_store_keys.update(key for key in keys if key in stored_keys)
        else:
            ssd_to_gpu_completed_keys.update(
                key for key in keys if key in loaded_keys
            )
            same_run_roundtrip_completed_keys.update(
                key for key in keys if key in loaded_after_store_keys
            )
    observed_tier_chain = {
        "available": bool(promotion_gpu_key_events),
        "ssd_to_gpu_completed_keys": len(ssd_to_gpu_completed_keys),
        "same_run_roundtrip_completed_keys": len(
            same_run_roundtrip_completed_keys
        ),
        "provenance": "timestamp-ordered physical-key intersection",
    }
    store_prefix_admission = {
        "available": bool(store_prefix_events),
        "events": store_prefix_events,
        "physical_blocks": (
            store_prefix_blocks if store_prefix_events else None
        ),
        "logical_content_blocks": (
            store_logical_content_blocks if store_prefix_events else None
        ),
        "existing_cpu_blocks": (
            store_existing_cpu_blocks if store_existing_cpu_available else None
        ),
        "admitted_blocks": store_admitted_blocks if store_prefix_events else None,
        "rejected_blocks": store_rejected_blocks if store_prefix_events else None,
        "requested_backing_blocks": (
            store_requested_backing_blocks if store_prefix_events else None
        ),
    }
    promotion_timeline = {
        "available": bool(
            promotion_wait_reasons
            or promotion_reserved_count
            or promotion_fallback_reasons
            or promotion_released_reasons
        ),
        "wait_reasons": promotion_wait_reasons,
        "reserved_count": promotion_reserved_count,
        "fallback_reasons": promotion_fallback_reasons,
        "released_reasons": promotion_released_reasons,
        "wait_transition_count": promotion_wait_transition_count,
        "terminal_wait_request_count": promotion_terminal_request_count,
        "duplicate_terminal_count": promotion_duplicate_terminal_count,
        "fallback_before_io": promotion_fallback_before_io,
        "fallback_during_io": promotion_fallback_during_io,
        "queue_wait_us": latency_distribution(promotion_queue_wait_samples_us),
        "plan_elapsed_us": latency_distribution(promotion_plan_elapsed_samples_us),
    }
    backing_execution = {
        "submitted_reasons": backing_submitted_reasons,
        "submitted_blocks": (
            backing_submitted_blocks if backing_submitted_reasons else None
        ),
        "submitted_bytes": (
            backing_submitted_bytes if backing_submitted_reasons else None
        ),
        "deferred_reasons": backing_deferred_reasons,
    }
    return {
        "metrics_schema_version": max_schema_version,
        "metrics_run_id": expected_run_id,
        "metrics_git_commit": git_commit,
        "metrics_git_dirty": git_dirty,
        "metrics_model_id": model_id,
        "metrics_server_port": server_port,
        "metrics_processes": [f"{role}:p{pid}" for role, pid in sorted(processes)],
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors,
        "event_counts": counts,
        "event_bytes": byte_counts,
        "event_tokens": token_counts,
        "event_blocks": block_counts,
        "event_failures": failures,
        "event_failure_codes": failure_codes,
        "resource_skipped_key_counts": resource_skipped_key_counts,
        "mlt_requested": mlt_requested,
        "mlt_effective": mlt_effective,
        "mlt_qualification": mlt_qualification,
        "mlt_fallback_reasons": fallback_reasons,
        "transfer_engine_blocks": transfer_engine_blocks,
        "transfer_engine_batches": transfer_engine_batches,
        "tier_latency_us": tier_latency_us,
        "ssd_phase_latency_us": ssd_phase_latency_us,
        "transfer_phase_latency_us": transfer_phase_latency_us,
        "ssd_durability_counts": durability_counts,
        "load_avg_latency_us": tier_latency_us["cpu_to_gpu_complete"]["mean"],
        "save_count": success_block_counts.get("gpu_to_cpu_complete", 0),
        "save_bytes": byte_counts.get("gpu_to_cpu_complete", 0),
        "save_errors": failures.get("gpu_to_cpu_complete", 0),
        "load_count": success_block_counts.get("cpu_to_gpu_complete", 0),
        "load_bytes": byte_counts.get("cpu_to_gpu_complete", 0),
        "load_errors": failures.get("cpu_to_gpu_complete", 0),
        "load_hit_count": success_block_counts.get("cpu_to_gpu_complete", 0),
        "external_hit_tokens": success_token_counts.get("cpu_to_gpu_complete", 0),
        "external_ready_count": block_counts.get("external_lookup", 0),
        "external_ready_tokens": token_counts.get("external_lookup", 0),
        "external_lookup_count": counts.get("external_lookup", 0),
        "external_lookup_positive_count": block_counts.get("external_lookup", 0),
        "demote_count": completed_block_counts.get("ssd_store_complete", 0),
        "demote_bytes": completed_byte_counts.get("ssd_store_complete", 0),
        "promote_count": completed_block_counts.get("ssd_load_complete", 0),
        "promote_bytes": completed_byte_counts.get("ssd_load_complete", 0),
        "ssd_gpu_load_prepared_blocks": success_block_counts.get(
            "promotion_gpu_load_prepared", 0
        ),
        "ssd_gpu_load_prepared_tokens": success_token_counts.get(
            "promotion_gpu_load_prepared", 0
        ),
        "ssd_gpu_load_completed_blocks": success_block_counts.get(
            "promotion_gpu_load_completed", 0
        ),
        "ssd_gpu_load_completed_tokens": success_token_counts.get(
            "promotion_gpu_load_completed", 0
        ),
        "capacity_boundary": {
            "completed_request_count": len(capacity_completed_request_ids),
            "completed_request_ids": sorted(capacity_completed_request_ids),
            "complete_tokens": capacity_complete_tokens,
            "cpu_complete_tokens": capacity_cpu_complete_tokens,
            "ssd_complete_tokens": capacity_ssd_complete_tokens,
            "failure_count": failures.get(
                "capacity_external_gpu_load_completed", 0
            ),
            "failure_codes": failure_codes.get(
                "capacity_external_gpu_load_completed", {}
            ),
            "provenance": (
                "per-request scheduler manager completion; aggregate only, "
                "not a substitute for raw oracle validation"
            ),
        },
        "admission_accepts": admission_accepts,
        "admission_rejects": admission_rejects,
        "policy_decisions": policy_decisions,
        "policy_reasons": policy_reasons,
        "policy_backing_tiers": policy_backing_tiers,
        "policy_unavailable_fields": policy_unavailable_fields,
        "policy_feedback": policy_feedback,
        "policy_fallbacks": policy_fallbacks,
        "policy_weight_updates": policy_weight_updates,
        "policy_feature_summary": policy_feature_summary,
        "backing_admissions": backing_admissions,
        "backing_admission_reasons": backing_admission_reasons,
        "sticky_store_upgrades": sticky_store_upgrades,
        "backing_deferred_reasons": backing_deferred_reasons,
        "store_prefix_admission": store_prefix_admission,
        "promotion_timeline": promotion_timeline,
        "backing_execution": backing_execution,
        "ssd_job_origins": ssd_job_origins,
        "observed_window_backing_utility": backing_utility,
        "observed_window_tier_chain": observed_tier_chain,
        "ghost_hits": {"policy": policy_feedback.get("ghost_hit", 0)},
        "ghost_total": policy_feedback.get("ghost_hit", 0),
        "ftrl_updates": policy_weight_updates,
        "eviction_count": policy_feedback.get("eviction", 0),
    }
