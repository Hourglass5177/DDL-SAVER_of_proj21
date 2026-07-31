"""Offline-only cost profiling and physical source reconciliation helpers."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import (
    COST_PROFILE_SCHEMA_VERSION,
    PHYSICAL_RECONCILIATION_SCHEMA_VERSION,
    ContractError,
    jsonl_bytes,
    sha256_bytes,
    validate_access_event,
    validate_cost_profile,
    validate_physical_reconciliation,
)


_COST_ACTIONS = ("recompute", "cpu_load", "ssd_load", "ssd_store")
_SOURCES = frozenset({"cpu_primary", "ssd_promotion"})
_GPU_EVENTS = frozenset({"external_gpu_load_prepared", "external_gpu_load_completed"})


def _nearest_rank(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def build_cost_profile(
    *, identity: Mapping[str, Any], samples: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Aggregate observed physical action costs without manufacturing zeroes.

    Input samples must already be scoped to one commit/model/context/resource
    identity.  Empty action sets intentionally become ``null`` quantiles.
    """
    buckets: dict[str, list[float]] = {action: [] for action in _COST_ACTIONS}
    for index, sample in enumerate(samples):
        if set(sample) != {"action", "duration_us", "unit"}:
            raise ContractError(f"cost sample {index} must contain action, duration_us, unit")
        action = sample["action"]
        if action not in buckets:
            raise ContractError(f"cost sample {index} has unsupported action")
        if sample["unit"] != "physical_logical_block":
            raise ContractError(f"cost sample {index} has unsupported unit")
        duration = sample["duration_us"]
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise ContractError(f"cost sample {index} duration_us must be numeric")
        if not math.isfinite(float(duration)) or float(duration) < 0.0:
            raise ContractError(f"cost sample {index} duration_us must be finite and non-negative")
        buckets[action].append(float(duration))
    profile = {
        "schema_version": COST_PROFILE_SCHEMA_VERSION,
        "identity": dict(identity),
        "samples_sha256": sha256_bytes(jsonl_bytes(samples)),
        "actions": {
            action: {
                "unit": "physical_logical_block",
                "sample_count": len(values),
                "p50_us": _nearest_rank(values, 0.50),
                "p95_us": _nearest_rank(values, 0.95),
            }
            for action, values in buckets.items()
        },
    }
    validate_cost_profile(profile)
    return profile


def _require_raw_event(raw: Mapping[str, Any], index: int) -> dict[str, Any]:
    expected = {
        "event",
        "timestamp_ns",
        "run_id",
        "git_commit",
        "git_dirty",
        "model_id",
        "request_id",
        "logical_content_id",
        "group_index",
        "source",
        "job_id",
        "flight_generation",
        "physical_key",
    }
    if set(raw) != expected:
        raise ContractError(
            f"physical event {index} must be normalized with exactly {sorted(expected)}"
        )
    event = raw["event"]
    if event not in _GPU_EVENTS:
        raise ContractError(f"physical event {index} is not a GPU prepared/completed event")
    for field in ("request_id", "logical_content_id"):
        if not isinstance(raw[field], str) or not raw[field]:
            raise ContractError(f"physical event {index} {field} must be non-empty")
    for field in ("run_id", "git_commit", "model_id"):
        if not isinstance(raw[field], str) or not raw[field]:
            raise ContractError(
                f"physical event {index} {field} must be non-empty"
            )
    if raw["git_dirty"] is not False:
        raise ContractError(
            f"physical event {index} must come from a clean git worktree"
        )
    timestamp_ns = raw["timestamp_ns"]
    if (
        isinstance(timestamp_ns, bool)
        or not isinstance(timestamp_ns, int)
        or timestamp_ns <= 0
    ):
        raise ContractError(
            f"physical event {index} timestamp_ns must be a positive integer"
        )
    group = raw["group_index"]
    if isinstance(group, bool) or not isinstance(group, int) or group < 0:
        raise ContractError(f"physical event {index} group_index must be non-negative integer")
    source = raw["source"]
    if source not in _SOURCES:
        raise ContractError(f"physical event {index} source must be CPU-primary or SSD-promotion")
    if raw["job_id"] is not None and (
        isinstance(raw["job_id"], bool)
        or not isinstance(raw["job_id"], int)
        or raw["job_id"] < 0
    ):
        raise ContractError(
            f"physical event {index} job_id must be null or non-negative integer"
        )
    generation = raw["flight_generation"]
    if generation is not None and (
        isinstance(generation, bool) or not isinstance(generation, int) or generation < 1
    ):
        raise ContractError(
            f"physical event {index} flight_generation must be null or positive integer"
        )
    if raw["physical_key"] is not None and (
        not isinstance(raw["physical_key"], str) or not raw["physical_key"]
    ):
        raise ContractError(f"physical event {index} physical_key must be null or non-empty string")
    return dict(raw)


def _native_run_identity(
    native_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    relevant_names = _GPU_EVENTS | {
        "cpu_to_gpu_complete",
        "promotion_gpu_load_completed",
    }
    run_ids = {
        event.get("run_id")
        for event in native_events
        if event.get("event") in relevant_names
    }
    if (
        len(run_ids) != 1
        or not isinstance(next(iter(run_ids), None), str)
        or not next(iter(run_ids))
    ):
        raise ContractError(
            "native physical events must belong to exactly one non-empty run_id"
        )
    run_id = next(iter(run_ids))
    starts = [
        event
        for event in native_events
        if event.get("event") == "process_start"
        and event.get("run_id") == run_id
    ]
    if not starts:
        raise ContractError("native physical run lacks process_start identity")
    roles = {
        str(event.get("role") or "")
        for event in starts
    }
    if "scheduler" not in roles or not any(
        role.startswith("worker") for role in roles
    ):
        raise ContractError(
            "native physical run lacks scheduler/worker process identities"
        )
    commits = {event.get("git_commit") for event in starts}
    models = {event.get("model_id") for event in starts}
    if (
        len(commits) != 1
        or not isinstance(next(iter(commits), None), str)
        or not next(iter(commits))
        or len(models) != 1
        or not isinstance(next(iter(models), None), str)
        or not next(iter(models))
        or any(event.get("git_dirty") is not False for event in starts)
    ):
        raise ContractError(
            "native process_start commit/dirty/model identity is invalid"
        )
    return {
        "run_id": run_id,
        "git_commit": next(iter(commits)),
        "git_dirty": False,
        "model_id": next(iter(models)),
    }


def normalize_native_gpu_events(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    native_events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map verified native diagnostic events into the logical replay key domain.

    The existing production aggregator remains the authority for raw
    prepared/completed, worker-transfer and SSD-promotion closure.  This
    adapter only adds the explicit request/position -> logical-content mapping
    from the frozen access stream.
    """
    try:
        from src.integration.vllm.offloading.metrics import (
            _external_gpu_source_attribution,
        )
    except ImportError as exc:  # pragma: no cover - invalid repository invocation
        raise ContractError(
            "native source normalization must run from the repository root"
        ) from exc

    run_identity = _native_run_identity(native_events)
    attribution = _external_gpu_source_attribution(
        [dict(event) for event in native_events]
    )
    if attribution.get("available") is not True:
        raise ContractError("native external GPU source attribution is unavailable")
    if attribution.get("valid") is not True:
        reasons = attribution.get("invalid_reasons")
        raise ContractError(
            "native external GPU source attribution is invalid: "
            f"{reasons if isinstance(reasons, list) else 'unknown reason'}"
        )
    if attribution.get("position_scope") != "full_prefix":
        raise ContractError(
            "native source positions are not full-prefix identities"
        )

    rows_by_request: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for access in access_rows:
        validate_access_event(access)
        rows_by_request[str(access["request_id"])].append(access)
    logical_by_position: dict[tuple[str, int], Mapping[str, Any]] = {}
    for request_id, rows in rows_by_request.items():
        ordered = sorted(rows, key=lambda row: int(row["token_start"]))
        for position, row in enumerate(ordered):
            if int(row["token_start"]) != position * int(row["token_count"]):
                raise ContractError(
                    "access stream is not a contiguous full-block prefix"
                )
            logical_by_position[(request_id, position)] = row

    normalized: list[dict[str, Any]] = []
    for native in native_events:
        event_name = native.get("event")
        if event_name not in _GPU_EVENTS:
            continue
        request_id = native.get("request_id")
        timestamp_ns = native.get("timestamp_ns")
        source_rows = native.get("key_source_classes")
        if (
            not isinstance(request_id, str)
            or not request_id
            or isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns <= 0
            or not isinstance(source_rows, list)
        ):
            raise ContractError("verified native source event lost required fields")
        for source_row in source_rows:
            if not isinstance(source_row, Mapping):
                raise ContractError("native key source row must be an object")
            position = source_row.get("logical_position")
            group_index = source_row.get("group_index")
            if (
                isinstance(position, bool)
                or not isinstance(position, int)
                or position < 0
                or isinstance(group_index, bool)
                or not isinstance(group_index, int)
                or group_index < 0
            ):
                raise ContractError(
                    "native key source position/group identity is invalid"
                )
            access = logical_by_position.get((request_id, position))
            if access is None:
                raise ContractError(
                    "native request/position does not map to the frozen access stream"
                )
            if group_index not in access["expected_group_indices"]:
                raise ContractError(
                    "native group does not belong to frozen logical geometry"
                )
            source = source_row.get("source")
            job_id = source_row.get("job_id")
            generation = source_row.get("flight_generation")
            if source == "cpu_primary":
                job_id = None
                generation = None
            normalized.append(
                {
                    "event": event_name,
                    "timestamp_ns": timestamp_ns,
                    **run_identity,
                    "request_id": request_id,
                    "logical_content_id": str(access["logical_content_id"]),
                    "group_index": group_index,
                    "source": source,
                    "job_id": job_id,
                    "flight_generation": generation,
                    "physical_key": source_row.get("key_id"),
                }
            )
    if not normalized:
        raise ContractError("verified native attribution contains no external GPU events")
    normalized.sort(
        key=lambda row: (
            int(row["timestamp_ns"]),
            str(row["event"]),
            str(row["request_id"]),
            str(row["logical_content_id"]),
            int(row["group_index"]),
            str(row["physical_key"]),
        )
    )
    for index, event in enumerate(normalized):
        _require_raw_event(event, index)
    return normalized


def reconcile_physical_sources(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    normalized_gpu_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Close prepared→completed attribution over complete logical KV groups.

    Events must first be normalized by the data layer from native telemetry.
    This function never turns a prepared/catalog event into a hit and never
    passes its result into replacement policy code.
    """
    access_index: dict[tuple[str, str, int], dict[str, Any]] = {}
    request_blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for access in access_rows:
        validate_access_event(access)
        block = {
            "request_id": str(access["request_id"]),
            "logical_content_id": str(access["logical_content_id"]),
            "token_start": int(access["token_start"]),
            "token_count": int(access["token_count"]),
            "groups": tuple(int(value) for value in access["expected_group_indices"]),
        }
        request_blocks[block["request_id"]].append(block)
        for group in block["groups"]:
            key = (block["request_id"], block["logical_content_id"], group)
            if key in access_index:
                raise ContractError("access stream has duplicate request/logical-group identity")
            access_index[key] = block
    observed: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    run_identities: set[tuple[str, str, bool, str]] = set()
    for index, raw in enumerate(normalized_gpu_events):
        event = _require_raw_event(raw, index)
        run_identities.add(
            (
                str(event["run_id"]),
                str(event["git_commit"]),
                bool(event["git_dirty"]),
                str(event["model_id"]),
            )
        )
        key = (str(event["request_id"]), str(event["logical_content_id"]), int(event["group_index"]))
        if key not in access_index:
            raise ContractError(
                "physical event does not map to the frozen access stream"
            )
        observed[key].append(event)
    if len(run_identities) != 1:
        raise ContractError(
            "normalized physical events must have one run/commit/model identity"
        )
    run_id, git_commit, git_dirty, model_id = next(iter(run_identities))
    records: list[dict[str, Any]] = []
    completed_by_block: dict[tuple[str, str], set[int]] = defaultdict(set)
    for key, events in sorted(observed.items()):
        block = access_index[key]
        prepared_events = [event for event in events if event["event"] == "external_gpu_load_prepared"]
        completed_events = [event for event in events if event["event"] == "external_gpu_load_completed"]
        sources = {str(event["source"]) for event in events}
        physical_keys = {str(event["physical_key"]) for event in events if event["physical_key"] is not None}
        job_ids = {
            int(event["job_id"])
            for event in events
            if event["job_id"] is not None
        }
        generations = {int(event["flight_generation"]) for event in events if event["flight_generation"] is not None}
        prepared = bool(prepared_events)
        completed = bool(completed_events)
        source = next(iter(sources)) if len(sources) == 1 else None
        physical_key = next(iter(physical_keys)) if len(physical_keys) == 1 else None
        job_id = next(iter(job_ids)) if len(job_ids) == 1 else None
        generation = next(iter(generations)) if len(generations) == 1 else None
        if len(prepared_events) != 1:
            status = "missing_or_duplicate_prepared"
        elif len(completed_events) != 1:
            status = "missing_or_duplicate_completed"
        elif len(sources) != 1:
            status = "source_conflict"
        elif len(physical_keys) > 1:
            status = "physical_key_conflict"
        elif physical_key is None:
            status = "physical_key_missing"
        elif (
            int(prepared_events[0]["timestamp_ns"])
            >= int(completed_events[0]["timestamp_ns"])
        ):
            status = "prepared_not_before_completed"
        elif source == "ssd_promotion" and (job_id is None or generation is None):
            status = "ssd_identity_missing"
        elif source == "cpu_primary" and (job_ids or generations):
            status = "cpu_identity_unexpected"
        else:
            status = "completed"
        record = {
            "request_id": key[0],
            "logical_content_id": key[1],
            "group_index": key[2],
            "token_start": block["token_start"],
            "token_count": block["token_count"],
            "source": source,
            "prepared": prepared,
            "completed": completed,
            "job_id": job_id,
            "flight_generation": generation,
            "physical_key": physical_key,
            "status": status,
        }
        records.append(record)
        if status == "completed":
            completed_by_block[(key[0], key[1])].add(key[2])
    records_by_block: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_block[
            (record["request_id"], record["logical_content_id"])
        ].append(record)
    for (request_id, content_id), block_records in records_by_block.items():
        block = request_blocks[request_id][0]
        for candidate in request_blocks[request_id]:
            if candidate["logical_content_id"] == content_id:
                block = candidate
                break
        expected_groups = set(block["groups"])
        observed_groups = {record["group_index"] for record in block_records}
        sources = {
            record["source"]
            for record in block_records
            if record["source"] is not None
        }
        ssd_flights = {
            (record["job_id"], record["flight_generation"])
            for record in block_records
            if record["source"] == "ssd_promotion"
        }
        block_status = None
        if observed_groups != expected_groups:
            block_status = "incomplete_logical_group"
        elif len(sources) != 1:
            block_status = "logical_source_conflict"
        elif sources == {"ssd_promotion"} and len(ssd_flights) != 1:
            block_status = "logical_flight_conflict"
        if block_status is not None:
            for record in block_records:
                if record["status"] == "completed":
                    record["status"] = block_status
                    completed_by_block[(request_id, content_id)].discard(
                        record["group_index"]
                    )
    longest_completed_external_prefix_tokens = 0
    for request_id, blocks in request_blocks.items():
        del request_id
        prefix_tokens = 0
        for block in sorted(blocks, key=lambda item: int(item["token_start"])):
            completed_groups = completed_by_block[(block["request_id"], block["logical_content_id"])]
            if set(block["groups"]) != completed_groups:
                break
            if int(block["token_start"]) != prefix_tokens:
                break
            prefix_tokens += int(block["token_count"])
        longest_completed_external_prefix_tokens = max(
            longest_completed_external_prefix_tokens,
            prefix_tokens,
        )
    completed_groups = sum(record["status"] == "completed" for record in records)
    failed_groups = len(records) - completed_groups
    report = {
        "schema_version": PHYSICAL_RECONCILIATION_SCHEMA_VERSION,
        "identity": {
            "access_stream_sha256": sha256_bytes(jsonl_bytes(access_rows)),
            "normalized_event_sha256": sha256_bytes(
                jsonl_bytes(normalized_gpu_events)
            ),
            "normalized_event_count": len(normalized_gpu_events),
            "run_id": run_id,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "model_id": model_id,
        },
        "records": records,
        "summary": {
            "valid": bool(records) and failed_groups == 0,
            "demand_groups": len(access_index),
            "prepared_groups": len(records),
            "completed_groups": completed_groups,
            "failed_groups": failed_groups,
            "longest_completed_external_prefix_tokens": (
                longest_completed_external_prefix_tokens
            ),
        },
    }
    validate_physical_reconciliation(report)
    return report
