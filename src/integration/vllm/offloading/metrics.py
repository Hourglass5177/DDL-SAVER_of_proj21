"""Small JSONL telemetry sink and native-run reducer."""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


_FLUSH_INTERVAL_S = 0.1
_IMMEDIATE_FLUSH_EVENTS = {
    "cache_geometry",
    "external_gpu_load_completed",
    "promotion_flight_completed",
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

    _guard = threading.Lock()
    _sinks: dict[Path, _MetricsSink] = {}

    def __init__(
        self,
        root: str,
        run_id: str,
        role: str,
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
        sources = event.get("key_source_classes")
        if not request_id or block_tokens <= 0 or expected_groups <= 0 or not isinstance(sources, list):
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
                    }
                    else "load_batch_only"
                ),
                "blocks": len(by_position),
                "tokens": len(by_position) * block_tokens,
                "block_tokens": block_tokens,
                "expected_kv_groups": expected_groups,
                "key_sources": ordered_sources,
            }
        )
    return {
        "available": bool(signatures or invalid),
        "valid": not invalid,
        "invalid_reasons": invalid,
        "completed_request_count": len(signatures),
        "completed_request_signatures": signatures,
        "completed_tokens": sum(row["tokens"] for row in signatures),
    }


def aggregate_metrics(root: str | Path, expected_run_id: str) -> dict[str, Any]:
    """Reduce raw events into counters, latency distributions and GPU loads."""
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
    processes: set[tuple[str, int]] = set()
    identity: dict[str, Any] = {}
    cache_geometry: dict[str, Any] | None = None
    cpu_completed_keys: set[str] = set()
    ssd_completed_keys: set[str] = set()
    leased_ssd_keys: set[str] = set()
    lease_demotion_keys: set[str] = set()
    lease_demotion_backed_keys: set[str] = set()
    lease_selections: dict[int, tuple[int, int]] = {}
    lease_marked_blocks = 0
    lease_selected_blocks = 0
    lease_consumed_blocks = 0
    lease_lower_tier_union_gain_blocks = 0
    lease_premature_rewrite_blocks = 0
    lease_demote_requested_blocks = 0
    lease_demote_backed_blocks = 0
    lease_demote_applied_blocks = 0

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
        processes.add((str(event.get("role") or "unknown"), int(event.get("pid", 0) or 0)))
        if name == "process_start" and not identity:
            identity = {
                "commit": str(event.get("git_commit") or ""),
                "dirty": bool(event.get("git_dirty", True)),
                "model_id": str(event.get("model_id") or ""),
                "server_port": int(event.get("server_port", 0) or 0),
            }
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
        if name == "ssd_store_complete":
            selection = lease_selections.pop(int(event.get("job_id", -1)), None)
            completed_blocks = int(event.get("completed_blocks", 0) or 0)
            skipped = event.get("resource_skipped_key_ids", ())
            if (
                selection is not None
                and event.get("success") is True
                and completed_blocks >= selection[0]
                and not skipped
            ):
                lease_consumed_blocks += selection[0]
                lease_lower_tier_union_gain_blocks += selection[1]
            if event.get("success") is True:
                completed = {
                    str(key_id) for key_id in event.get("completed_key_ids", ())
                }
                ssd_completed_keys.update(completed)
                settled = completed | {
                    str(key_id)
                    for key_id in event.get("skipped_existing_key_ids", ())
                }
                rewritten = leased_ssd_keys & settled
                demoted = rewritten & lease_demotion_keys
                lease_demote_backed_blocks += len(demoted)
                lease_demotion_backed_keys.update(demoted)
                lease_premature_rewrite_blocks += len(rewritten - demoted)
                leased_ssd_keys.difference_update(rewritten)
        if name == "promotion_ssd_lease_marked" and event.get("success") is True:
            lease_marked_blocks += int(event.get("marked_blocks", 0) or 0)
        if name == "promotion_ssd_lease_selected" and event.get("success") is True:
            consumed = {str(key_id) for key_id in event.get("key_ids", ())}
            leased_ssd_keys.update(consumed)
            leased_blocks = int(event.get("leased_blocks", 0) or 0)
            lower_tier_gain = int(
                event.get("lower_tier_union_gain_blocks", 0) or 0
            )
            lease_selected_blocks += leased_blocks
            lease_selections[int(event.get("job_id", -1))] = (
                leased_blocks,
                lower_tier_gain,
            )
        if (
            name == "promotion_ssd_lease_demotion_requested"
            and event.get("success") is True
        ):
            demoted = {str(key_id) for key_id in event.get("key_ids", ())}
            lease_demotion_keys.update(demoted)
            lease_demote_requested_blocks += len(demoted)
        if (
            name == "promotion_ssd_lease_demotion_applied"
            and event.get("success") is True
        ):
            applied = {str(key_id) for key_id in event.get("key_ids", ())}
            lease_demote_applied_blocks += len(applied)
            lease_demotion_keys.difference_update(applied)
            lease_demotion_backed_keys.difference_update(applied)

    external = _completed_external_loads(events)
    latency_us = {name: _distribution(samples) for name, samples in latency_samples.items()}
    phase_latency_us = {
        name: {field: _distribution(samples) for field, samples in fields.items()}
        for name, fields in phase_samples.items()
    }
    return {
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
        "external_gpu_loads": external,
        "promotion_ssd_lease": {
            "marked_blocks": lease_marked_blocks,
            "selected_blocks": lease_selected_blocks,
            "consumed_different_blocks": lease_consumed_blocks,
            "lower_tier_union_gain_blocks": lease_lower_tier_union_gain_blocks,
            "premature_rewrite_blocks": lease_premature_rewrite_blocks,
            "demote_requested_blocks": lease_demote_requested_blocks,
            "demote_backed_blocks": lease_demote_backed_blocks,
            "demote_applied_blocks": lease_demote_applied_blocks,
            "open_cpu_authoritative_blocks": len(leased_ssd_keys),
            "open_demotion_blocks": len(lease_demotion_keys),
            "backed_not_applied_blocks": len(lease_demotion_backed_keys),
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


__all__ = ["OffloadMetrics", "aggregate_metrics"]
