"""Run-scoped, process-sharded telemetry for SAVER offloading."""

from __future__ import annotations

import atexit
import json
import math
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

_PROMOTION_EXECUTION_EVENTS = {
    "promotion_plan_reserved",
    "promotion_fallback",
    "promotion_flight_submitted",
    "promotion_waiter_joined",
    "promotion_consumer_detached",
    "ssd_load_complete",
    "promotion_job_completed",
    "promotion_flight_completed",
    "promotion_gpu_load_prepared",
    "promotion_gpu_load_completed",
    "external_gpu_load_prepared",
    "external_gpu_load_completed",
    "cpu_to_gpu_complete",
    "promotion_shadow_zero_increment_join",
    "promotion_resource_blocked",
    "promotion_producer_overlap",
    "ssd_completion_poll_snapshot",
    "ssd_completion_poll_summary",
}


def _external_gpu_source_attribution(
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate diagnostic CPU-to-GPU source attribution without inference.

    The scheduler records one prepared/completed pair for each request while
    the worker records the physical CPU-to-GPU result.  This consumer accepts
    neither aggregate counter substitution nor partial KV-group evidence:
    every logical position must be represented by every expected KV group.
    """

    external_names = {
        "external_gpu_load_prepared",
        "external_gpu_load_completed",
    }
    external_events = [
        event
        for event in events
        if str(event.get("event", "") or "") in external_names
    ]
    worker_events = [
        event
        for event in events
        if str(event.get("event", "") or "") == "cpu_to_gpu_complete"
        and str(event.get("role", "") or "").startswith("worker")
    ]
    promotion_events = [
        event
        for event in events
        if str(event.get("event", "") or "")
        == "promotion_gpu_load_completed"
    ]
    # Worker transfer telemetry is present outside diagnostic mode.  It only
    # becomes an attribution input after a diagnostic scheduler lifecycle (or
    # its SSD promotion completion) makes the attribution contract applicable.
    available = bool(external_events or promotion_events)
    unavailable = {
        "schema_version": "saver.external-gpu-source-attribution.v1",
        "available": False,
        "valid": None,
        "invalid_reasons": [],
        "prepared_request_count": None,
        "completed_request_count": None,
        "request_ids": [],
        "completed_request_signatures": [],
        "position_bases": [],
        "position_scope": None,
        "completed_blocks": None,
        "completed_tokens": None,
        "completed_logical_blocks": None,
        "completed_logical_tokens": None,
        "completed_physical_key_blocks": None,
        "completed_physical_key_tokens": None,
        "cpu_primary_blocks": None,
        "cpu_primary_tokens": None,
        "cpu_primary_logical_blocks": None,
        "cpu_primary_logical_tokens": None,
        "cpu_primary_physical_key_blocks": None,
        "cpu_primary_physical_key_tokens": None,
        "ssd_promotion_blocks": None,
        "ssd_promotion_tokens": None,
        "ssd_promotion_logical_blocks": None,
        "ssd_promotion_logical_tokens": None,
        "ssd_promotion_physical_key_blocks": None,
        "ssd_promotion_physical_key_tokens": None,
        "worker_cpu_to_gpu_blocks": None,
        "worker_cpu_to_gpu_tokens": None,
        "worker_cpu_to_gpu_physical_key_blocks": None,
        "worker_cpu_to_gpu_physical_key_tokens": None,
        "promotion_gpu_load_completed_blocks": None,
        "promotion_gpu_load_completed_tokens": None,
        "promotion_gpu_load_completed_key_blocks": None,
        "promotion_gpu_load_completed_logical_blocks": None,
        "promotion_gpu_load_completed_logical_tokens": None,
        "promotion_gpu_load_completed_physical_key_blocks": None,
        "promotion_gpu_load_completed_physical_key_tokens": None,
        "provenance": (
            "request-scoped external GPU lifecycle plus worker and promotion "
            "completion records"
        ),
    }
    if not available:
        return unavailable

    invalid_reasons: list[str] = []

    def strict_int(value: Any, *, positive: bool = False) -> int | None:
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        if value < 0 or (positive and value <= 0):
            return None
        return value

    def strict_request_id(event: dict[str, Any]) -> str | None:
        request_id = event.get("request_id")
        return request_id if isinstance(request_id, str) and request_id else None

    def strict_key_ids(event: dict[str, Any], field: str) -> tuple[str, ...] | None:
        values = event.get(field)
        if not isinstance(values, list):
            return None
        keys = tuple(values)
        if (
            not keys
            or any(not isinstance(key, str) or not key for key in keys)
            or len(keys) != len(set(keys))
        ):
            return None
        return keys

    def key_group_index(key_id: str) -> int | None:
        prefix, marker, suffix = key_id.rpartition(":g")
        if not prefix or not marker or not suffix.isascii() or not suffix.isdigit():
            return None
        return strict_int(int(suffix))

    def strict_timestamp(event: dict[str, Any]) -> int | None:
        return strict_int(event.get("timestamp_ns"), positive=True)

    def source_record(
        event: dict[str, Any],
        name: str,
    ) -> tuple[str, dict[str, Any]] | None:
        request_id = strict_request_id(event)
        timestamp_ns = strict_timestamp(event)
        blocks = strict_int(event.get("blocks"), positive=True)
        tokens = strict_int(event.get("tokens"), positive=True)
        logical_blocks = strict_int(event.get("logical_blocks"), positive=True)
        logical_tokens = strict_int(event.get("logical_tokens"), positive=True)
        physical_key_blocks = strict_int(
            event.get("physical_key_blocks"), positive=True
        )
        physical_key_tokens = strict_int(
            event.get("physical_key_tokens"), positive=True
        )
        block_tokens = strict_int(event.get("block_tokens"), positive=True)
        expected_groups = strict_int(
            event.get("expected_kv_groups"), positive=True
        )
        position_basis = event.get("position_basis")
        key_ids = strict_key_ids(event, "key_ids")
        logical_positions = event.get("logical_positions")
        group_evidence = event.get("logical_group_evidence")
        key_pairs = event.get("key_position_pairs")
        source_classes = event.get("key_source_classes")
        subset_values = {
            field: strict_int(event.get(field), positive=False)
            for field in (
                "cpu_primary_blocks",
                "cpu_primary_tokens",
                "cpu_primary_logical_blocks",
                "cpu_primary_logical_tokens",
                "cpu_primary_physical_key_blocks",
                "cpu_primary_physical_key_tokens",
                "ssd_promotion_blocks",
                "ssd_promotion_tokens",
                "ssd_promotion_logical_blocks",
                "ssd_promotion_logical_tokens",
                "ssd_promotion_physical_key_blocks",
                "ssd_promotion_physical_key_tokens",
            )
        }
        if (
            request_id is None
            or timestamp_ns is None
            or blocks is None
            or tokens is None
            or logical_blocks is None
            or logical_tokens is None
            or physical_key_blocks is None
            or physical_key_tokens is None
            or block_tokens is None
            or expected_groups is None
            or position_basis
            not in {"promotion_plan_prefix", "prepare_key_order"}
            or key_ids is None
            or not isinstance(logical_positions, list)
            or not isinstance(group_evidence, list)
            or not isinstance(key_pairs, list)
            or not isinstance(source_classes, list)
            or any(value is None for value in subset_values.values())
        ):
            invalid_reasons.append(f"malformed successful {name}")
            return None
        if (
            blocks != logical_blocks
            or tokens != logical_tokens
            or tokens != logical_blocks * block_tokens
            or physical_key_tokens != physical_key_blocks * block_tokens
        ):
            invalid_reasons.append(f"logical block/token count disagrees in successful {name}")
            return None

        positions = [strict_int(value) for value in logical_positions]
        if None in positions or len(positions) != len(set(positions)):
            invalid_reasons.append(f"malformed logical positions in successful {name}")
            return None

        pair_by_key: dict[str, tuple[int, int]] = {}
        for row in key_pairs:
            key_id = row.get("key_id") if isinstance(row, dict) else None
            position = strict_int(row.get("logical_position")) if isinstance(row, dict) else None
            group_index = strict_int(row.get("group_index")) if isinstance(row, dict) else None
            if (
                not isinstance(key_id, str)
                or not key_id
                or position is None
                or group_index is None
                or key_group_index(key_id) != group_index
                or key_id in pair_by_key
            ):
                invalid_reasons.append(
                    f"key_id group suffix disagrees in successful {name}"
                )
                return None
            pair_by_key[key_id] = (position, group_index)

        source_by_key: dict[str, tuple[int, int, str, int | None, int | None]] = {}
        for row in source_classes:
            key_id = row.get("key_id") if isinstance(row, dict) else None
            position = strict_int(row.get("logical_position")) if isinstance(row, dict) else None
            group_index = strict_int(row.get("group_index")) if isinstance(row, dict) else None
            source = row.get("source") if isinstance(row, dict) else None
            if (
                not isinstance(key_id, str)
                or not key_id
                or position is None
                or group_index is None
                or key_group_index(key_id) != group_index
                or source not in {"cpu_primary", "ssd_promotion"}
                or key_id in source_by_key
            ):
                invalid_reasons.append(
                    f"key_id group suffix disagrees in successful {name}"
                )
                return None
            job_id: int | None = None
            generation: int | None = None
            if source == "ssd_promotion":
                job_id = strict_int(row.get("job_id"))
                generation = strict_int(row.get("flight_generation"), positive=True)
                if job_id is None or generation is None:
                    invalid_reasons.append(f"SSD source lacks flight attribution in successful {name}")
                    return None
            source_by_key[key_id] = (
                position,
                group_index,
                source,
                job_id,
                generation,
            )

        key_set = set(key_ids)
        if (
            key_set != set(pair_by_key)
            or key_set != set(source_by_key)
            or len(key_pairs) != len(key_ids)
            or len(source_classes) != len(key_ids)
            or physical_key_blocks != len(key_ids)
        ):
            invalid_reasons.append(f"incomplete per-key source structure in successful {name}")
            return None
        if any(pair_by_key[key_id] != source_by_key[key_id][:2] for key_id in key_set):
            invalid_reasons.append(f"key position/source structure disagrees in successful {name}")
            return None

        groups_by_position: dict[int, set[int]] = {}
        source_flights_by_position: dict[
            int, set[tuple[str, int | None, int | None]]
        ] = {}
        for position, group_index, source, job_id, generation in source_by_key.values():
            groups_by_position.setdefault(position, set()).add(group_index)
            source_flights_by_position.setdefault(position, set()).add(
                (source, job_id, generation)
            )
        expected_group_indices = set(range(expected_groups))
        if (
            set(positions) != set(groups_by_position)
            or len(groups_by_position) != blocks
            or any(groups != expected_group_indices for groups in groups_by_position.values())
            or any(len(sources) != 1 for sources in source_flights_by_position.values())
        ):
            invalid_reasons.append(f"incomplete or inconsistent KV-group source structure in successful {name}")
            return None

        evidence_by_position: dict[int, tuple[int, tuple[int, ...]]] = {}
        for row in group_evidence:
            position = strict_int(row.get("logical_position")) if isinstance(row, dict) else None
            key_count = strict_int(row.get("key_count"), positive=True) if isinstance(row, dict) else None
            raw_group_indices = row.get("group_indices") if isinstance(row, dict) else None
            if (
                position is None
                or key_count is None
                or not isinstance(raw_group_indices, list)
                or position in evidence_by_position
            ):
                invalid_reasons.append(f"malformed successful {name}")
                return None
            group_indices = [strict_int(group_index) for group_index in raw_group_indices]
            if None in group_indices or len(group_indices) != len(set(group_indices)):
                invalid_reasons.append(f"malformed successful {name}")
                return None
            evidence_by_position[position] = (key_count, tuple(sorted(group_indices)))
        if (
            set(evidence_by_position) != set(groups_by_position)
            or any(
                evidence_by_position[position]
                != (expected_groups, tuple(sorted(expected_group_indices)))
                for position in groups_by_position
            )
        ):
            invalid_reasons.append(f"logical KV-group evidence disagrees in successful {name}")
            return None

        cpu_positions = {
            position
            for position, sources in source_flights_by_position.items()
            if next(iter(sources))[0] == "cpu_primary"
        }
        ssd_positions = set(groups_by_position) - cpu_positions
        expected_subsets = {
            "cpu_primary_blocks": len(cpu_positions),
            "cpu_primary_tokens": len(cpu_positions) * block_tokens,
            "cpu_primary_logical_blocks": len(cpu_positions),
            "cpu_primary_logical_tokens": len(cpu_positions) * block_tokens,
            "cpu_primary_physical_key_blocks": sum(
                1
                for _position, _group, source, _job, _generation
                in source_by_key.values()
                if source == "cpu_primary"
            ),
            "cpu_primary_physical_key_tokens": sum(
                1
                for _position, _group, source, _job, _generation
                in source_by_key.values()
                if source == "cpu_primary"
            ) * block_tokens,
            "ssd_promotion_blocks": len(ssd_positions),
            "ssd_promotion_tokens": len(ssd_positions) * block_tokens,
            "ssd_promotion_logical_blocks": len(ssd_positions),
            "ssd_promotion_logical_tokens": len(ssd_positions) * block_tokens,
            "ssd_promotion_physical_key_blocks": sum(
                1
                for _position, _group, source, _job, _generation
                in source_by_key.values()
                if source == "ssd_promotion"
            ),
            "ssd_promotion_physical_key_tokens": sum(
                1
                for _position, _group, source, _job, _generation
                in source_by_key.values()
                if source == "ssd_promotion"
            ) * block_tokens,
        }
        if subset_values != expected_subsets:
            invalid_reasons.append(f"source subset counters disagree in successful {name}")
            return None
        return request_id, {
            "timestamp_ns": timestamp_ns,
            "blocks": blocks,
            "tokens": tokens,
            "logical_blocks": logical_blocks,
            "logical_tokens": logical_tokens,
            "physical_key_blocks": physical_key_blocks,
            "physical_key_tokens": physical_key_tokens,
            "block_tokens": block_tokens,
            "expected_kv_groups": expected_groups,
            "position_basis": position_basis,
            "rows": tuple(
                sorted(
                    (
                        key_id,
                        *source_by_key[key_id],
                    )
                    for key_id in key_set
                )
            ),
            **subset_values,
        }

    rows_by_event: dict[str, dict[str, dict[str, Any]]] = {
        "external_gpu_load_prepared": {},
        "external_gpu_load_completed": {},
    }
    malformed_external_events = 0
    for event in external_events:
        name = str(event.get("event", "") or "")
        request_id = strict_request_id(event)
        if event.get("success") is not True:
            invalid_reasons.append(f"{name} success=false or missing")
            malformed_external_events += 1
            continue
        parsed = source_record(event, name)
        if parsed is None:
            malformed_external_events += 1
            continue
        request_id, row = parsed
        if request_id in rows_by_event[name]:
            invalid_reasons.append(f"duplicate {name} request {request_id}")
            malformed_external_events += 1
            continue
        rows_by_event[name][request_id] = row

    prepared_rows = rows_by_event["external_gpu_load_prepared"]
    completed_rows = rows_by_event["external_gpu_load_completed"]
    request_ids = set(prepared_rows) | set(completed_rows)
    for request_id in sorted(request_ids):
        prepared = prepared_rows.get(request_id)
        completed = completed_rows.get(request_id)
        if prepared is None or completed is None:
            invalid_reasons.append(
                f"missing external GPU prepare/completion request {request_id}"
            )
            continue
        if prepared["timestamp_ns"] >= completed["timestamp_ns"]:
            invalid_reasons.append(
                f"external GPU prepare does not precede completion request {request_id}"
            )
        if {
            key: value
            for key, value in prepared.items()
            if key != "timestamp_ns"
        } != {
            key: value
            for key, value in completed.items()
            if key != "timestamp_ns"
        }:
            invalid_reasons.append(
                f"external GPU prepare/complete mismatch request {request_id}"
            )

    worker_blocks = 0
    worker_tokens = 0
    malformed_worker_events = 0
    for event in worker_events:
        if event.get("success") is not True:
            invalid_reasons.append("worker cpu_to_gpu_complete success=false or missing")
            malformed_worker_events += 1
            continue
        blocks = strict_int(event.get("blocks"), positive=True)
        tokens = strict_int(event.get("tokens"), positive=True)
        if blocks is None or tokens is None:
            invalid_reasons.append("malformed successful worker cpu_to_gpu_complete")
            malformed_worker_events += 1
            continue
        worker_blocks += blocks
        worker_tokens += tokens

    def promotion_record(
        event: dict[str, Any],
    ) -> tuple[dict[tuple[str, str, int, int], int], int, int, int, int] | None:
        request_id = strict_request_id(event)
        blocks = strict_int(event.get("blocks"), positive=True)
        tokens = strict_int(event.get("tokens"), positive=True)
        logical_blocks = strict_int(event.get("logical_blocks"), positive=True)
        logical_tokens = strict_int(event.get("logical_tokens"), positive=True)
        physical_key_blocks = strict_int(
            event.get("physical_key_blocks"), positive=True
        )
        physical_key_tokens = strict_int(
            event.get("physical_key_tokens"), positive=True
        )
        position_basis = event.get("position_basis")
        keys = strict_key_ids(event, "completed_key_ids")
        positions = event.get("completed_logical_positions")
        pairs = event.get("key_position_pairs")
        sources = event.get("key_source_flights")
        if (
            request_id is None
            or blocks is None
            or tokens is None
            or logical_blocks is None
            or logical_tokens is None
            or physical_key_blocks is None
            or physical_key_tokens is None
            or position_basis != "promotion_plan_prefix"
            or keys is None
            or not isinstance(positions, list)
            or not isinstance(pairs, list)
            or not isinstance(sources, list)
        ):
            return None
        if (
            blocks != physical_key_blocks
            or tokens != logical_tokens
            or physical_key_blocks != len(keys)
            or physical_key_tokens % physical_key_blocks
        ):
            return None
        block_tokens = physical_key_tokens // physical_key_blocks
        if block_tokens <= 0 or logical_tokens != logical_blocks * block_tokens:
            return None
        positions = [strict_int(value) for value in positions]
        if (
            None in positions
            or not positions
            or len(positions) != len(set(positions))
            or logical_blocks != len(positions)
        ):
            return None
        position_by_key: dict[str, int] = {}
        for row in pairs:
            key_id = row.get("key_id") if isinstance(row, dict) else None
            position = (
                strict_int(row.get("logical_position"))
                if isinstance(row, dict)
                else None
            )
            group_index = (
                strict_int(row.get("group_index"))
                if isinstance(row, dict)
                else None
            )
            if (
                not isinstance(key_id, str)
                or not key_id
                or position is None
                or group_index is None
                or key_group_index(key_id) != group_index
                or key_id in position_by_key
            ):
                return None
            position_by_key[key_id] = position
        identities: set[tuple[str, str, int, int]] = set()
        for row in sources:
            key_id = row.get("key_id") if isinstance(row, dict) else None
            job_id = strict_int(row.get("job_id")) if isinstance(row, dict) else None
            generation = strict_int(row.get("flight_generation"), positive=True) if isinstance(row, dict) else None
            if not isinstance(key_id, str) or not key_id or job_id is None or generation is None:
                return None
            identities.add((request_id, key_id, job_id, generation))
        if (
            len(position_by_key) != len(pairs)
            or set(position_by_key) != set(keys)
            or set(position_by_key.values()) != set(positions)
            or len(identities) != len(sources)
            or {identity[1] for identity in identities} != set(keys)
        ):
            return None
        return (
            {identity: position_by_key[identity[1]] for identity in identities},
            logical_blocks,
            logical_tokens,
            physical_key_blocks,
            physical_key_tokens,
        )

    promotion_position_by_identity: dict[tuple[str, str, int, int], int] = {}
    promotion_logical_blocks = promotion_logical_tokens = 0
    promotion_physical_key_blocks = promotion_physical_key_tokens = 0
    malformed_promotion_events = 0
    for event in promotion_events:
        if event.get("success") is not True:
            invalid_reasons.append("promotion_gpu_load_completed success=false or missing")
            malformed_promotion_events += 1
            continue
        parsed = promotion_record(event)
        if parsed is None:
            invalid_reasons.append("malformed successful promotion_gpu_load_completed")
            malformed_promotion_events += 1
            continue
        (
            identities,
            logical_blocks,
            logical_tokens,
            physical_key_blocks,
            physical_key_tokens,
        ) = parsed
        if any(identity in promotion_position_by_identity for identity in identities):
            invalid_reasons.append("duplicate promotion_gpu_load_completed source attribution")
            malformed_promotion_events += 1
            continue
        promotion_position_by_identity.update(identities)
        promotion_logical_blocks += logical_blocks
        promotion_logical_tokens += logical_tokens
        promotion_physical_key_blocks += physical_key_blocks
        promotion_physical_key_tokens += physical_key_tokens

    completed_logical_blocks = sum(
        row["logical_blocks"] for row in completed_rows.values()
    )
    completed_logical_tokens = sum(
        row["logical_tokens"] for row in completed_rows.values()
    )
    completed_physical_key_blocks = sum(
        row["physical_key_blocks"] for row in completed_rows.values()
    )
    completed_physical_key_tokens = sum(
        row["physical_key_tokens"] for row in completed_rows.values()
    )
    cpu_logical_blocks = sum(
        row["cpu_primary_logical_blocks"] for row in completed_rows.values()
    )
    cpu_logical_tokens = sum(
        row["cpu_primary_logical_tokens"] for row in completed_rows.values()
    )
    cpu_physical_key_blocks = sum(
        row["cpu_primary_physical_key_blocks"] for row in completed_rows.values()
    )
    cpu_physical_key_tokens = sum(
        row["cpu_primary_physical_key_tokens"] for row in completed_rows.values()
    )
    ssd_logical_blocks = sum(
        row["ssd_promotion_logical_blocks"] for row in completed_rows.values()
    )
    ssd_logical_tokens = sum(
        row["ssd_promotion_logical_tokens"] for row in completed_rows.values()
    )
    ssd_physical_key_blocks = sum(
        row["ssd_promotion_physical_key_blocks"] for row in completed_rows.values()
    )
    ssd_physical_key_tokens = sum(
        row["ssd_promotion_physical_key_tokens"] for row in completed_rows.values()
    )
    external_ssd_positions_by_identity = {
        (request_id, key_id, int(job_id), int(generation)): position
        for request_id, row in completed_rows.items()
        for key_id, position, _group_index, source, job_id, generation in row["rows"]
        if source == "ssd_promotion"
    }
    if (
        completed_physical_key_blocks != worker_blocks
        or completed_physical_key_tokens != worker_tokens
    ):
        invalid_reasons.append(
            "external GPU completion totals do not close worker cpu_to_gpu_complete"
        )
    if (
        cpu_logical_blocks + ssd_logical_blocks != completed_logical_blocks
        or cpu_logical_tokens + ssd_logical_tokens != completed_logical_tokens
        or (
            cpu_physical_key_blocks + ssd_physical_key_blocks
            != completed_physical_key_blocks
        )
        or (
            cpu_physical_key_tokens + ssd_physical_key_tokens
            != completed_physical_key_tokens
        )
    ):
        invalid_reasons.append(
            "external GPU source partitions do not close logical and physical totals"
        )
    if (
        ssd_logical_blocks != promotion_logical_blocks
        or ssd_logical_tokens != promotion_logical_tokens
        or ssd_physical_key_blocks != promotion_physical_key_blocks
        or ssd_physical_key_tokens != promotion_physical_key_tokens
        or external_ssd_positions_by_identity != promotion_position_by_identity
    ):
        invalid_reasons.append(
            "SSD external GPU attribution does not exactly close promotion_gpu_load_completed"
        )

    valid = not invalid_reasons
    position_bases = sorted(
        {row["position_basis"] for row in completed_rows.values()}
    )
    completed_request_signatures = []
    for request_id, row in sorted(completed_rows.items()):
        key_sources = []
        for key_id, position, group_index, source, job_id, generation in row["rows"]:
            key_source = {
                "key_id": key_id,
                "logical_position": position,
                "group_index": group_index,
                "source": source,
            }
            if source == "ssd_promotion":
                key_source.update(
                    job_id=job_id,
                    flight_generation=generation,
                )
            key_sources.append(key_source)
        completed_request_signatures.append(
            {
                "request_id": request_id,
                "position_basis": row["position_basis"],
                "position_scope": (
                    "full_prefix"
                    if row["position_basis"] == "promotion_plan_prefix"
                    else "load_batch_only"
                ),
                "blocks": row["blocks"],
                "tokens": row["tokens"],
                "logical_blocks": row["logical_blocks"],
                "logical_tokens": row["logical_tokens"],
                "physical_key_blocks": row["physical_key_blocks"],
                "physical_key_tokens": row["physical_key_tokens"],
                "block_tokens": row["block_tokens"],
                "expected_kv_groups": row["expected_kv_groups"],
                "key_sources": key_sources,
            }
        )
    return {
        "schema_version": "saver.external-gpu-source-attribution.v1",
        "available": True,
        "valid": valid,
        "invalid_reasons": sorted(set(invalid_reasons)),
        "prepared_request_count": len(prepared_rows),
        "completed_request_count": len(completed_rows),
        "request_ids": sorted(request_ids),
        "completed_request_signatures": completed_request_signatures,
        "position_bases": position_bases if valid else None,
        "position_scope": (
            "full_prefix"
            if valid and position_bases == ["promotion_plan_prefix"]
            else "load_batch_only" if valid else None
        ),
        # Existing aliases remain logical-position counters; physical KV-group
        # transfer units are explicit so neither view is inferred from the other.
        "completed_blocks": completed_logical_blocks if valid else None,
        "completed_tokens": completed_logical_tokens if valid else None,
        "completed_logical_blocks": completed_logical_blocks if valid else None,
        "completed_logical_tokens": completed_logical_tokens if valid else None,
        "completed_physical_key_blocks": (
            completed_physical_key_blocks if valid else None
        ),
        "completed_physical_key_tokens": (
            completed_physical_key_tokens if valid else None
        ),
        "cpu_primary_blocks": cpu_logical_blocks if valid else None,
        "cpu_primary_tokens": cpu_logical_tokens if valid else None,
        "cpu_primary_logical_blocks": cpu_logical_blocks if valid else None,
        "cpu_primary_logical_tokens": cpu_logical_tokens if valid else None,
        "cpu_primary_physical_key_blocks": (
            cpu_physical_key_blocks if valid else None
        ),
        "cpu_primary_physical_key_tokens": (
            cpu_physical_key_tokens if valid else None
        ),
        "ssd_promotion_blocks": ssd_logical_blocks if valid else None,
        "ssd_promotion_tokens": ssd_logical_tokens if valid else None,
        "ssd_promotion_logical_blocks": ssd_logical_blocks if valid else None,
        "ssd_promotion_logical_tokens": ssd_logical_tokens if valid else None,
        "ssd_promotion_physical_key_blocks": (
            ssd_physical_key_blocks if valid else None
        ),
        "ssd_promotion_physical_key_tokens": (
            ssd_physical_key_tokens if valid else None
        ),
        "worker_cpu_to_gpu_blocks": worker_blocks if valid else None,
        "worker_cpu_to_gpu_tokens": worker_tokens if valid else None,
        "worker_cpu_to_gpu_physical_key_blocks": (
            worker_blocks if valid else None
        ),
        "worker_cpu_to_gpu_physical_key_tokens": (
            worker_tokens if valid else None
        ),
        "promotion_gpu_load_completed_blocks": (
            promotion_logical_blocks if valid else None
        ),
        "promotion_gpu_load_completed_tokens": (
            promotion_logical_tokens if valid else None
        ),
        "promotion_gpu_load_completed_key_blocks": (
            promotion_physical_key_blocks if valid else None
        ),
        "promotion_gpu_load_completed_logical_blocks": (
            promotion_logical_blocks if valid else None
        ),
        "promotion_gpu_load_completed_logical_tokens": (
            promotion_logical_tokens if valid else None
        ),
        "promotion_gpu_load_completed_physical_key_blocks": (
            promotion_physical_key_blocks if valid else None
        ),
        "promotion_gpu_load_completed_physical_key_tokens": (
            promotion_physical_key_tokens if valid else None
        ),
        "provenance": (
            "request-scoped external GPU lifecycle plus worker and promotion "
            "completion records"
        ),
        "malformed_external_event_count": malformed_external_events,
        "malformed_worker_event_count": malformed_worker_events,
        "malformed_promotion_event_count": malformed_promotion_events,
    }


def _chain_eviction_funnel(
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize diagnostic chain proposals and their exact application."""

    decisions = [
        event
        for event in events
        if event.get("event") == "policy_eviction_decision"
        and event.get("policy_mode") == "chain"
    ]
    unavailable = {
        "available": False,
        "decision_count": None,
        "fallback_count": None,
        "fallback_reasons": None,
        "chain_proposal_count": None,
        "non_lru_proposal_count": None,
        "terminal_success_count": None,
        "takeover_applied_decision_count": None,
        "takeover_applied_physical_key_count": None,
    }
    if not decisions:
        return unavailable

    def decision_id(event: dict[str, Any]) -> str | None:
        value = event.get("decision_id")
        return value if isinstance(value, str) and value else None

    def key_ids(event: dict[str, Any], field: str) -> tuple[str, ...] | None:
        values = event.get(field)
        if not isinstance(values, list):
            return None
        normalized = tuple(values)
        if any(not isinstance(value, str) or not value for value in normalized):
            return None
        return normalized

    decisions_by_id: dict[str, dict[str, Any] | None] = {}
    fallback_reasons: dict[str, int] = {}
    chain_proposal_count = 0
    non_lru_decision_ids: set[str] = set()
    for event in decisions:
        identifier = decision_id(event)
        if identifier is not None:
            decisions_by_id[identifier] = (
                event if identifier not in decisions_by_id else None
            )
        fallback_applied = event.get("fallback_applied") is True
        if fallback_applied:
            reason = event.get("fallback_reason")
            reason_text = reason if isinstance(reason, str) and reason else "unknown"
            fallback_reasons[reason_text] = fallback_reasons.get(reason_text, 0) + 1

        proposed = key_ids(event, "proposed_key_ids")
        selected = key_ids(event, "selected_key_ids")
        candidates = key_ids(event, "candidate_key_ids")
        requested = event.get("requested_victim_keys")
        has_proposal = proposed is not None and bool(proposed)
        if has_proposal:
            chain_proposal_count += 1
        if (
            identifier is not None
            and has_proposal
            and not fallback_applied
            and selected == proposed
            and candidates is not None
            and isinstance(requested, int)
            and not isinstance(requested, bool)
            and requested > 0
            and len(candidates) >= requested
            and selected != candidates[:requested]
        ):
            non_lru_decision_ids.add(identifier)

    closures_by_id: dict[str, dict[str, Any] | None] = {}
    for event in events:
        if (
            event.get("event") != "policy_eviction_decision_closed"
            or event.get("policy_mode") != "chain"
        ):
            continue
        identifier = decision_id(event)
        if identifier is not None:
            closures_by_id[identifier] = (
                event if identifier not in closures_by_id else None
            )

    terminal_success_count = 0
    takeover_applied_decision_count = 0
    takeover_applied_physical_key_count = 0
    for identifier, event in decisions_by_id.items():
        closure = closures_by_id.get(identifier)
        if event is None or closure is None:
            continue
        decision_selected = key_ids(event, "selected_key_ids")
        terminal_selected = key_ids(closure, "selected_key_ids")
        applied = key_ids(closure, "applied_key_ids")
        exact_success = (
            closure.get("success") is True
            and decision_selected is not None
            and decision_selected == terminal_selected == applied
        )
        if not exact_success:
            continue
        terminal_success_count += 1
        if identifier in non_lru_decision_ids:
            takeover_applied_decision_count += 1
            takeover_applied_physical_key_count += len(applied)

    return {
        "available": True,
        "decision_count": len(decisions),
        "fallback_count": sum(fallback_reasons.values()),
        "fallback_reasons": fallback_reasons,
        "chain_proposal_count": chain_proposal_count,
        "non_lru_proposal_count": len(non_lru_decision_ids),
        "terminal_success_count": terminal_success_count,
        "takeover_applied_decision_count": takeover_applied_decision_count,
        "takeover_applied_physical_key_count": (
            takeover_applied_physical_key_count
        ),
    }


def _tier_joint_store_funnel(
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Close TierJoint store proposals against their allocator result.

    Counts come only from the producer's physical-block/group fields.  The
    reducer does not reconstruct groups from content hashes, files, or Ghost
    state, and duplicate plan identifiers are deliberately ineligible for an
    applied result.
    """

    identity = "tier-joint-chain-survival.v1"
    candidate_events = [
        event
        for event in events
        if event.get("candidate_identity") == identity
        and event.get("event")
        in {"tier_joint_store_plan", "tier_joint_store_plan_closed"}
    ]
    count_fields = (
        "callback_count",
        "fallback_count",
        "incoming_physical_group_count",
        "admitted_physical_group_count",
        "dropped_physical_group_count",
        "baseline_victim_physical_group_count",
        "candidate_victim_physical_group_count",
        "victim_difference_callback_count",
        "non_lru_tier_action_count",
        "applied_non_lru_tier_action_count",
        "terminal_success_count",
        "applied_callback_count",
        "applied_victim_physical_group_count",
        "malformed_callback_count",
        "duplicate_plan_id_count",
        "orphan_closure_count",
    )
    if not candidate_events:
        return {
            "available": False,
            **{field: None for field in count_fields},
            "fallback_reasons": None,
        }

    def strict_id(event: dict[str, Any], field: str) -> str | None:
        value = event.get(field)
        return value if isinstance(value, str) and value else None

    def strict_count(event: dict[str, Any], field: str) -> int | None:
        value = event.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return None
        return value

    def optional_key_ids(
        event: dict[str, Any], field: str, expected: int
    ) -> tuple[str, ...] | None | bool:
        """Return ``False`` when an explicitly present diagnostic list is bad."""

        if field not in event:
            return None
        values = event.get(field)
        if not isinstance(values, list):
            return False
        normalized = tuple(values)
        if (
            len(normalized) != expected
            or len(set(normalized)) != len(normalized)
            or any(not isinstance(value, str) or not value for value in normalized)
        ):
            return False
        return normalized

    proposals: dict[str, list[dict[str, Any]]] = {}
    closures: dict[str, list[dict[str, Any]]] = {}
    malformed_callback_count = 0
    orphan_closure_count = 0
    callback_count = 0
    for event in candidate_events:
        plan_id = strict_id(event, "plan_id")
        if event.get("event") == "tier_joint_store_plan":
            callback_count += 1
            if plan_id is None:
                malformed_callback_count += 1
                continue
            proposals.setdefault(plan_id, []).append(event)
        else:
            if plan_id is None:
                orphan_closure_count += 1
                continue
            closures.setdefault(plan_id, []).append(event)

    duplicate_plan_ids = {
        plan_id
        for plan_id in set(proposals) | set(closures)
        if len(proposals.get(plan_id, ())) > 1
        or len(closures.get(plan_id, ())) > 1
    }
    duplicate_plan_id_count = len(duplicate_plan_ids)

    fallback_reasons: dict[str, int] = {}
    incoming_groups = 0
    admitted_groups = 0
    dropped_groups = 0
    baseline_victim_groups = 0
    candidate_victim_groups = 0
    victim_difference_count = 0
    non_lru_action_count = 0
    applied_non_lru_action_count = 0
    terminal_success_count = 0
    applied_callback_count = 0
    applied_victim_groups = 0

    valid_proposals: dict[str, dict[str, Any]] = {}
    non_lru_plan_ids: set[str] = set()
    for plan_id, rows in proposals.items():
        if plan_id in duplicate_plan_ids:
            malformed_callback_count += len(rows)
            continue
        event = rows[0]
        request_id = strict_id(event, "request_id")
        fallback = event.get("fallback")
        expected_groups = strict_count(event, "expected_kv_groups")
        counts = {
            field: strict_count(event, field)
            for field in (
                "incoming_blocks",
                "incoming_group_count",
                "baseline_accepted_blocks",
                "baseline_victim_blocks",
                "accepted_blocks",
                "accepted_group_count",
                "rejected_blocks",
                "rejected_group_count",
                "admitted_group_count",
                "dropped_group_count",
                "candidate_victim_blocks",
            )
        }
        if (
            request_id is None
            or not isinstance(fallback, bool)
            or expected_groups is None
            or expected_groups <= 0
            or any(value is None for value in counts.values())
        ):
            malformed_callback_count += 1
            continue
        if fallback:
            reason = event.get("reason")
            reason_text = reason if isinstance(reason, str) and reason else "unknown"
            fallback_reasons[reason_text] = fallback_reasons.get(reason_text, 0) + 1
        incoming_count = counts["incoming_group_count"]
        accepted_count = counts["accepted_group_count"]
        rejected_count = counts["rejected_group_count"]
        admitted_count = counts["admitted_group_count"]
        dropped_count = counts["dropped_group_count"]
        assert incoming_count is not None
        assert accepted_count is not None
        assert rejected_count is not None
        assert admitted_count is not None
        assert dropped_count is not None
        block_fields = (
            "incoming_blocks",
            "baseline_accepted_blocks",
            "baseline_victim_blocks",
            "accepted_blocks",
            "rejected_blocks",
            "candidate_victim_blocks",
        )
        if (
            any(counts[field] % expected_groups for field in block_fields)
            or counts["incoming_blocks"] != incoming_count * expected_groups
            or counts["accepted_blocks"] != accepted_count * expected_groups
            or counts["rejected_blocks"] != rejected_count * expected_groups
            or accepted_count + rejected_count != incoming_count
            or admitted_count + dropped_count != incoming_count
            or admitted_count != accepted_count
            or dropped_count != rejected_count
        ):
            malformed_callback_count += 1
            continue

        diagnostic_fields = {
            "incoming_key_ids": counts["incoming_blocks"],
            "baseline_accepted_key_ids": counts["baseline_accepted_blocks"],
            "baseline_victim_key_ids": counts["baseline_victim_blocks"],
            "accepted_key_ids": counts["accepted_blocks"],
            "rejected_key_ids": counts["rejected_blocks"],
            "candidate_victim_key_ids": counts["candidate_victim_blocks"],
        }
        diagnostic_ids = {
            field: optional_key_ids(event, field, expected)
            for field, expected in diagnostic_fields.items()
        }
        diagnostic_present = [
            value is not None and value is not False
            for value in diagnostic_ids.values()
        ]
        if (
            any(value is False for value in diagnostic_ids.values())
            or any(diagnostic_present) and not all(diagnostic_present)
        ):
            malformed_callback_count += 1
            continue
        incoming_ids = diagnostic_ids["incoming_key_ids"]
        accepted_ids = diagnostic_ids["accepted_key_ids"]
        rejected_ids = diagnostic_ids["rejected_key_ids"]
        baseline_accepted_ids = diagnostic_ids["baseline_accepted_key_ids"]
        if isinstance(incoming_ids, tuple):
            assert isinstance(accepted_ids, tuple)
            assert isinstance(rejected_ids, tuple)
            assert isinstance(baseline_accepted_ids, tuple)
            if (
                set(accepted_ids) & set(rejected_ids)
                or set(accepted_ids) | set(rejected_ids) != set(incoming_ids)
                or not set(baseline_accepted_ids).issubset(incoming_ids)
            ):
                malformed_callback_count += 1
                continue
            incoming_group_rows = event.get("incoming_groups")
            if not isinstance(incoming_group_rows, list) or len(
                incoming_group_rows
            ) != incoming_count:
                malformed_callback_count += 1
                continue
            flattened_group_ids: list[str] = []
            for row in incoming_group_rows:
                if not isinstance(row, dict) or row.get("complete") is not True:
                    break
                row_ids = row.get("key_ids")
                if (
                    not isinstance(row_ids, list)
                    or len(row_ids) != expected_groups
                    or len(set(row_ids)) != len(row_ids)
                    or any(
                        not isinstance(value, str) or not value
                        for value in row_ids
                    )
                ):
                    break
                flattened_group_ids.extend(row_ids)
            if (
                len(flattened_group_ids) != len(set(flattened_group_ids))
                or set(flattened_group_ids) != set(incoming_ids)
            ):
                malformed_callback_count += 1
                continue

        baseline_victim_ids = diagnostic_ids["baseline_victim_key_ids"]
        candidate_victim_ids = diagnostic_ids["candidate_victim_key_ids"]
        victim_difference = (
            counts["baseline_victim_blocks"]
            != counts["candidate_victim_blocks"]
        )
        if isinstance(baseline_victim_ids, tuple) and isinstance(
            candidate_victim_ids, tuple
        ):
            victim_difference = set(baseline_victim_ids) != set(
                candidate_victim_ids
            )

        valid_proposals[plan_id] = event
        incoming_groups += incoming_count
        admitted_groups += admitted_count
        dropped_groups += dropped_count
        baseline_victim_groups += (
            counts["baseline_victim_blocks"] // expected_groups
        )
        candidate_victim_groups += (
            counts["candidate_victim_blocks"] // expected_groups
        )
        if victim_difference:
            victim_difference_count += 1
        if not fallback and (
            counts["accepted_blocks"] != counts["baseline_accepted_blocks"]
            or victim_difference
        ):
            non_lru_action_count += 1
            non_lru_plan_ids.add(plan_id)

    for plan_id, proposal in valid_proposals.items():
        closure_rows = closures.get(plan_id, ())
        if len(closure_rows) != 1:
            if not closure_rows:
                continue
            malformed_callback_count += 1
            continue
        closure = closure_rows[0]
        closure_counts = {
            field: strict_count(closure, field)
            for field in (
                "accepted_blocks",
                "rejected_blocks",
                "admitted_group_count",
                "dropped_group_count",
                "selected_blocks",
                "applied_blocks",
                "stored_blocks",
            )
        }
        selected = closure_counts["selected_blocks"]
        applied = closure_counts["applied_blocks"]
        selected_ids = optional_key_ids(
            closure, "selected_key_ids", selected if selected is not None else -1
        )
        applied_ids = optional_key_ids(
            closure, "applied_key_ids", applied if applied is not None else -1
        )
        terminal_success = (
            closure.get("success") is True
            and strict_id(closure, "request_id") == proposal.get("request_id")
            and closure.get("fallback") == proposal.get("fallback")
            and all(value is not None for value in closure_counts.values())
            and selected == applied
            and selected_ids is not False
            and applied_ids is not False
            and (
                selected_ids is None
                and applied_ids is None
                or isinstance(selected_ids, tuple)
                and isinstance(applied_ids, tuple)
                and selected_ids == applied_ids
            )
        )
        if not terminal_success:
            continue
        terminal_success_count += 1
        proposal_victim_field = (
            "baseline_victim_key_ids"
            if proposal.get("fallback") is True
            else "candidate_victim_key_ids"
        )
        proposal_victim_blocks = (
            proposal.get("baseline_victim_blocks")
            if proposal.get("fallback") is True
            else proposal.get("candidate_victim_blocks")
        )
        exact_proposal = (
            closure_counts["accepted_blocks"] == proposal.get("accepted_blocks")
            and closure_counts["rejected_blocks"] == proposal.get("rejected_blocks")
            and closure_counts["admitted_group_count"]
            == proposal.get("admitted_group_count")
            and closure_counts["dropped_group_count"]
            == proposal.get("dropped_group_count")
            and selected == proposal_victim_blocks
            and (
                selected_ids is None
                and proposal_victim_field not in proposal
                or isinstance(selected_ids, tuple)
                and selected_ids
                == tuple(proposal.get(proposal_victim_field, ()))
            )
        )
        if not exact_proposal:
            continue
        applied_callback_count += 1
        applied_victim_groups += applied // proposal["expected_kv_groups"]
        if plan_id in non_lru_plan_ids:
            applied_non_lru_action_count += 1

    orphan_closure_count += sum(
        len(rows) for plan_id, rows in closures.items() if plan_id not in proposals
    )
    return {
        "available": True,
        "callback_count": callback_count,
        "fallback_count": sum(fallback_reasons.values()),
        "fallback_reasons": fallback_reasons,
        "incoming_physical_group_count": incoming_groups,
        "admitted_physical_group_count": admitted_groups,
        "dropped_physical_group_count": dropped_groups,
        "baseline_victim_physical_group_count": baseline_victim_groups,
        "candidate_victim_physical_group_count": candidate_victim_groups,
        "victim_difference_callback_count": victim_difference_count,
        "non_lru_tier_action_count": non_lru_action_count,
        "applied_non_lru_tier_action_count": applied_non_lru_action_count,
        "terminal_success_count": terminal_success_count,
        "applied_callback_count": applied_callback_count,
        "applied_victim_physical_group_count": applied_victim_groups,
        "malformed_callback_count": malformed_callback_count,
        "duplicate_plan_id_count": duplicate_plan_id_count,
        "orphan_closure_count": orphan_closure_count,
    }


def _promotion_execution_funnel(
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a fail-closed request/key promotion chain.

    Aggregate external-hit counters deliberately do not enter this consumer.
    A key is causal only when its source flight has an ordered SSD validation,
    CPU publication, request-scoped preparation, and GPU completion.
    """

    invalid_reasons: list[str] = []
    submitted: dict[tuple[int, int], dict[str, Any]] = {}
    active_consumers: dict[tuple[int, int], set[str]] = {}
    ssd_completed: dict[int, dict[str, Any]] = {}
    cpu_completed: dict[tuple[int, int], dict[str, Any]] = {}
    request_cpu_keys: set[tuple[str, str, int, int]] = set()
    prepared_keys: dict[tuple[str, str, int, int], int] = {}
    stage_counts = {
        "plans_reserved": 0,
        "physical_flights": 0,
        "ssd_validated_jobs": 0,
        "cpu_committed_flights": 0,
        "gpu_prepared_requests": 0,
        "gpu_completed_requests": 0,
        "consumer_detach_events": 0,
    }
    zero_increment_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    producer_rows: list[dict[str, Any]] = []
    # Preserve source-file append order for poll records.  The cumulative
    # protocol must never infer sequence from wall-clock timestamps, which can
    # be reordered across process telemetry files.
    poll_events = [
        event
        for event in events
        if str(event.get("event", "") or "")
        in {
            "ssd_completion_poll_snapshot",
            "ssd_completion_poll_summary",
        }
    ]

    def interval_union_us(intervals: list[tuple[int, int]]) -> float:
        ordered = sorted(
            (start, finish)
            for start, finish in intervals
            if start > 0 and finish > start
        )
        if not ordered:
            return 0.0
        total_ns = 0
        active_start, active_finish = ordered[0]
        for start, finish in ordered[1:]:
            if start <= active_finish:
                active_finish = max(active_finish, finish)
                continue
            total_ns += active_finish - active_start
            active_start, active_finish = start, finish
        total_ns += active_finish - active_start
        return total_ns / 1_000.0

    def strictly_increasing(values: tuple[int | None, ...]) -> bool:
        return bool(
            values
            and all(value is not None for value in values)
            and all(
                int(left) < int(right)
                for left, right in zip(values, values[1:])
            )
        )

    def integer(event: dict[str, Any], field: str) -> int | None:
        value = event.get(field)
        if isinstance(value, bool):
            return None
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric >= 0 else None

    def number(event: dict[str, Any], field: str) -> float | None:
        value = event.get(field)
        if isinstance(value, bool):
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric >= 0.0 else None

    def key_ids(event: dict[str, Any], field: str) -> tuple[str, ...]:
        values = event.get(field)
        if not isinstance(values, (list, tuple)):
            return ()
        normalized = tuple(str(value) for value in values if str(value))
        return normalized if len(normalized) == len(set(normalized)) else ()

    def flight(event: dict[str, Any]) -> tuple[int, int] | None:
        job_id = integer(event, "job_id")
        generation = integer(event, "flight_generation")
        if job_id is None or generation is None or generation <= 0:
            return None
        return job_id, generation

    def timestamp(event: dict[str, Any]) -> int | None:
        value = integer(event, "timestamp_ns")
        return value if value is not None and value > 0 else None

    def key_sources(event: dict[str, Any]) -> tuple[tuple[str, int, int], ...]:
        rows = event.get("key_source_flights")
        if not isinstance(rows, list):
            return ()
        parsed: list[tuple[str, int, int]] = []
        for row in rows:
            if not isinstance(row, dict):
                return ()
            key_id = str(row.get("key_id", "") or "")
            job_id = integer(row, "job_id")
            generation = integer(row, "flight_generation")
            if not key_id or job_id is None or generation is None or generation <= 0:
                return ()
            parsed.append((key_id, job_id, generation))
        return tuple(parsed) if len(parsed) == len(set(parsed)) else ()

    ordered_events = sorted(
        events,
        key=lambda event: int(event.get("timestamp_ns", 0) or 0),
    )
    for event in ordered_events:
        name = str(event.get("event", "") or "")
        if name == "promotion_plan_reserved":
            stage_counts["plans_reserved"] += 1
        elif name == "promotion_flight_submitted":
            source = flight(event)
            keys = key_ids(event, "key_ids")
            request_id = str(event.get("request_id", "") or "")
            raw_consumers = event.get("consumer_request_ids")
            consumers = (
                {
                    str(value)
                    for value in raw_consumers
                    if str(value)
                }
                if isinstance(raw_consumers, list)
                else set()
            )
            submitted_ns = integer(event, "submitted_monotonic_ns")
            if (
                source is None
                or not keys
                or not request_id
                or request_id not in consumers
                or timestamp(event) is None
                or submitted_ns is None
                or submitted_ns <= 0
            ):
                invalid_reasons.append("malformed promotion_flight_submitted")
                continue
            if source in submitted:
                invalid_reasons.append(f"duplicate flight submission {source}")
                continue
            submitted[source] = event
            active_consumers[source] = consumers
            stage_counts["physical_flights"] += 1
        elif name == "promotion_waiter_joined":
            source = flight(event)
            request_id = str(event.get("request_id", "") or "")
            if (
                source is None
                or source not in submitted
                or not request_id
                or timestamp(event) is None
            ):
                invalid_reasons.append("malformed promotion_waiter_joined")
                continue
            active_consumers[source].add(request_id)
        elif name == "ssd_load_complete" and event.get("success") is True:
            job_id = integer(event, "job_id")
            keys = key_ids(event, "completed_key_ids")
            load_stages = tuple(
                integer(event, field)
                for field in (
                    "validation_completed_monotonic_ns",
                    "cpu_commit_started_monotonic_ns",
                    "cpu_commit_completed_monotonic_ns",
                )
            )
            if (
                job_id is None
                or not keys
                or timestamp(event) is None
                or any(value is None or value <= 0 for value in load_stages)
                or not strictly_increasing(load_stages)
            ):
                invalid_reasons.append("malformed successful ssd_load_complete")
                continue
            if job_id in ssd_completed:
                invalid_reasons.append(f"duplicate successful SSD completion {job_id}")
                continue
            ssd_completed[job_id] = event
            stage_counts["ssd_validated_jobs"] += 1
        elif name == "promotion_job_completed" and event.get("success") is True:
            source = flight(event)
            request_id = str(event.get("request_id", "") or "")
            keys = key_ids(event, "key_ids")
            if source is None or not request_id or not keys or timestamp(event) is None:
                invalid_reasons.append("malformed promotion_job_completed")
                continue
            if request_id not in active_consumers.get(source, set()):
                invalid_reasons.append(
                    "promotion_job_completed request was never an active consumer "
                    f"request={request_id},job={source[0]},generation={source[1]}"
                )
                continue
            request_cpu_keys.update(
                (request_id, key_id, source[0], source[1]) for key_id in keys
            )
        elif name == "promotion_flight_completed" and event.get("success") is True:
            source = flight(event)
            keys = key_ids(event, "completed_key_ids")
            published_ns = integer(event, "cpu_published_monotonic_ns")
            if (
                source is None
                or not keys
                or timestamp(event) is None
                or published_ns is None
                or published_ns <= 0
            ):
                invalid_reasons.append("malformed successful promotion_flight_completed")
                continue
            if source in cpu_completed:
                invalid_reasons.append(f"duplicate CPU flight completion {source}")
                continue
            cpu_completed[source] = event
            stage_counts["cpu_committed_flights"] += 1
        elif name == "promotion_gpu_load_prepared" and event.get("success") is True:
            request_id = str(event.get("request_id", "") or "")
            sources = key_sources(event)
            if not request_id or not sources or timestamp(event) is None:
                invalid_reasons.append("GPU prepare lacks per-key source attribution")
                continue
            prepared_ts = int(timestamp(event) or 0)
            for key_id, job_id, generation in sources:
                identity = (request_id, key_id, job_id, generation)
                source = (job_id, generation)
                if request_id not in active_consumers.get(source, set()):
                    invalid_reasons.append(
                        "GPU prepare request was not an active flight consumer "
                        f"request={request_id},key={key_id},job={job_id},"
                        f"generation={generation}"
                    )
                    continue
                if identity in prepared_keys:
                    invalid_reasons.append(
                        "duplicate GPU prepare attribution "
                        f"request={request_id},key={key_id},job={job_id},"
                        f"generation={generation}"
                    )
                    continue
                prepared_keys[identity] = prepared_ts
            stage_counts["gpu_prepared_requests"] += 1
        elif name == "promotion_consumer_detached":
            stage_counts["consumer_detach_events"] += 1
            source = flight(event)
            request_id = str(event.get("request_id", "") or "")
            if (
                source is None
                or source not in active_consumers
                or not request_id
                or request_id not in active_consumers[source]
            ):
                invalid_reasons.append("consumer detached without active flight")
                continue
            active_consumers[source].discard(request_id)
        elif name == "promotion_shadow_zero_increment_join":
            zero_increment_rows.append(event)
        elif name == "promotion_resource_blocked":
            resource_rows.append(event)
        elif name == "promotion_producer_overlap":
            producer_rows.append(event)
    poll_calls = 0
    poll_jobs_examined = 0
    poll_completed_jobs = 0
    poll_cpu_us = 0.0
    poll_observation_elapsed_us = 0.0
    poll_summary_seen: bool | None = None
    poll_snapshot_count = 0
    poll_final_summary_seen = False
    poll_pre_shutdown_snapshot_seen = False
    poll_protocol_invalid = False
    poll_source_ids: list[str] = []

    def strict_nonnegative_int(event: dict[str, Any], field: str) -> int | None:
        value = event.get(field)
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        ):
            return value
        return None

    def strict_nonnegative_number(
        event: dict[str, Any], field: str
    ) -> float | None:
        value = event.get(field)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            return None
        numeric = float(value)
        return numeric if math.isfinite(numeric) and numeric >= 0.0 else None

    # A legacy shutdown summary predates source/sequence fields.  Accept one
    # such complete record only when there are no new-style records; any mix
    # or duplicate would make an aggregate ambiguous and is therefore invalid.
    legacy_poll_events: list[dict[str, Any]] = []
    new_poll_events: list[dict[str, Any]] = []
    new_poll_fields = {
        "source_id",
        "snapshot_seq",
        "observation_started_monotonic_ns",
        "snapshot_monotonic_ns",
        "final",
    }
    for event in poll_events:
        name = str(event.get("event", "") or "")
        if name == "ssd_completion_poll_summary" and not (
            new_poll_fields & set(event)
        ):
            legacy_poll_events.append(event)
        else:
            new_poll_events.append(event)
            if name == "ssd_completion_poll_snapshot":
                poll_snapshot_count += 1

    if legacy_poll_events and new_poll_events:
        invalid_reasons.append("mixed legacy and sequenced completion poll records")
        poll_protocol_invalid = True
    elif len(legacy_poll_events) > 1:
        invalid_reasons.append("duplicate legacy completion poll summary")
        poll_protocol_invalid = True
    elif legacy_poll_events:
        legacy = legacy_poll_events[0]
        calls = strict_nonnegative_int(legacy, "calls")
        if calls is None:
            calls = strict_nonnegative_int(legacy, "poll_calls")
        examined = strict_nonnegative_int(legacy, "jobs_examined")
        completed = strict_nonnegative_int(legacy, "completed_jobs")
        cpu_us = strict_nonnegative_number(legacy, "poll_cpu_us")
        observation_us = strict_nonnegative_number(
            legacy, "observation_elapsed_us"
        )
        if (
            legacy.get("success") is not True
            or None in {calls, examined, completed, cpu_us, observation_us}
            or calls <= 0
            or observation_us <= 0.0
            or examined < completed
            or cpu_us > observation_us
        ):
            invalid_reasons.append("malformed legacy ssd_completion_poll_summary")
            poll_protocol_invalid = True
            poll_summary_seen = False
        else:
            poll_summary_seen = True
            poll_source_ids = ["legacy-unattributed"]
            poll_final_summary_seen = True
            poll_calls = int(calls)
            poll_jobs_examined = int(examined)
            poll_completed_jobs = int(completed)
            poll_cpu_us = float(cpu_us)
            poll_observation_elapsed_us = float(observation_us)
    elif new_poll_events:
        by_source: dict[str, list[dict[str, Any]]] = {}
        source_input_sequences: dict[str, int] = {}
        valid_new_snapshots = 0
        for event in new_poll_events:
            name = str(event.get("event", "") or "")
            source_id = event.get("source_id")
            sequence = strict_nonnegative_int(event, "snapshot_seq")
            started_ns = strict_nonnegative_int(
                event, "observation_started_monotonic_ns"
            )
            snapshot_ns = strict_nonnegative_int(event, "snapshot_monotonic_ns")
            calls = strict_nonnegative_int(event, "calls")
            examined = strict_nonnegative_int(event, "jobs_examined")
            completed = strict_nonnegative_int(event, "completed_jobs")
            cpu_us = strict_nonnegative_number(event, "poll_cpu_us")
            elapsed_us = strict_nonnegative_number(
                event, "observation_elapsed_us"
            )
            final = event.get("final")
            if (
                not isinstance(source_id, str)
                or not source_id
                or sequence is None
                or sequence <= 0
                or started_ns is None
                or started_ns <= 0
                or snapshot_ns is None
                or snapshot_ns <= started_ns
                or None in {calls, examined, completed, cpu_us, elapsed_us}
                or event.get("success") is not True
                or calls <= 0
                or elapsed_us <= 0.0
                or examined < completed
                or cpu_us > elapsed_us
                or not isinstance(final, bool)
                or (name == "ssd_completion_poll_snapshot" and final)
                or (name == "ssd_completion_poll_summary" and not final)
            ):
                invalid_reasons.append("malformed sequenced completion poll snapshot")
                poll_protocol_invalid = True
                continue
            expected_elapsed_us = (snapshot_ns - started_ns) / 1_000.0
            if abs(float(elapsed_us) - expected_elapsed_us) > max(
                1.0, expected_elapsed_us * 1e-6
            ):
                invalid_reasons.append(
                    "completion poll elapsed disagrees with monotonic window"
                )
                poll_protocol_invalid = True
                continue
            normalized = {
                "source_id": source_id,
                "snapshot_seq": sequence,
                "observation_started_monotonic_ns": started_ns,
                "snapshot_monotonic_ns": snapshot_ns,
                "calls": calls,
                "jobs_examined": examined,
                "completed_jobs": completed,
                "poll_cpu_us": cpu_us,
                "observation_elapsed_us": elapsed_us,
                "final": final,
            }
            previous_input_sequence = source_input_sequences.get(source_id)
            if (
                previous_input_sequence is not None
                and sequence <= previous_input_sequence
            ):
                invalid_reasons.append(
                    f"duplicate or reversed completion poll sequence for {source_id}"
                )
                poll_protocol_invalid = True
            source_input_sequences[source_id] = sequence
            by_source.setdefault(source_id, []).append(normalized)

        latest_by_source: dict[str, dict[str, Any]] = {}
        for source_id, rows in by_source.items():
            previous: dict[str, Any] | None = None
            final_seen_for_source = False
            for row in sorted(rows, key=lambda item: int(item["snapshot_seq"])):
                if previous is not None:
                    if row["snapshot_seq"] <= previous["snapshot_seq"]:
                        invalid_reasons.append(
                            f"duplicate or reversed completion poll sequence for {source_id}"
                        )
                        poll_protocol_invalid = True
                        continue
                    if (
                        row["observation_started_monotonic_ns"]
                        != previous["observation_started_monotonic_ns"]
                        or row["snapshot_monotonic_ns"]
                        <= previous["snapshot_monotonic_ns"]
                        or row["calls"] < previous["calls"]
                        or (
                            not row["final"]
                            and row["calls"] == previous["calls"]
                        )
                        or row["jobs_examined"] < previous["jobs_examined"]
                        or row["completed_jobs"] < previous["completed_jobs"]
                        or row["poll_cpu_us"] < previous["poll_cpu_us"]
                        or row["observation_elapsed_us"]
                        <= previous["observation_elapsed_us"]
                    ):
                        invalid_reasons.append(
                            f"non-monotonic completion poll cumulative snapshot for {source_id}"
                        )
                        poll_protocol_invalid = True
                        continue
                    if final_seen_for_source:
                        invalid_reasons.append(
                            f"completion poll snapshot follows final summary for {source_id}"
                        )
                        poll_protocol_invalid = True
                        continue
                if row["final"]:
                    if final_seen_for_source:
                        invalid_reasons.append(
                            f"duplicate completion poll final summary for {source_id}"
                        )
                        poll_protocol_invalid = True
                        continue
                    final_seen_for_source = True
                previous = row
                valid_new_snapshots += 1
            if previous is not None:
                latest_by_source[source_id] = previous

        poll_source_ids = sorted(latest_by_source)
        if len(latest_by_source) > 1:
            invalid_reasons.append(
                "multiple completion poll sources require an explicit "
                "multi-tier observation contract"
            )
            poll_protocol_invalid = True
        if valid_new_snapshots and not poll_protocol_invalid:
            poll_summary_seen = True
            for row in latest_by_source.values():
                poll_calls += int(row["calls"])
                poll_jobs_examined += int(row["jobs_examined"])
                poll_completed_jobs += int(row["completed_jobs"])
                poll_cpu_us += float(row["poll_cpu_us"])
                poll_observation_elapsed_us = max(
                    poll_observation_elapsed_us,
                    float(row["observation_elapsed_us"]),
                )
            poll_final_summary_seen = any(
                row["final"] for row in latest_by_source.values()
            )
            poll_pre_shutdown_snapshot_seen = any(
                not row["final"]
                for rows in by_source.values()
                for row in rows
            )
        else:
            poll_summary_seen = False

    if poll_protocol_invalid:
        poll_summary_seen = False
        poll_calls = 0
        poll_jobs_examined = 0
        poll_completed_jobs = 0
        poll_cpu_us = 0.0
        poll_observation_elapsed_us = 0.0
        poll_final_summary_seen = False
        poll_pre_shutdown_snapshot_seen = False

    causal_keys: set[tuple[str, str, int, int]] = set()
    causal_tokens = 0
    completed_requests: set[str] = set()
    for event in ordered_events:
        if (
            event.get("event") != "promotion_gpu_load_completed"
            or event.get("success") is not True
        ):
            continue
        request_id = str(event.get("request_id", "") or "")
        sources = key_sources(event)
        completed = key_ids(event, "completed_key_ids")
        event_ts = timestamp(event)
        if not request_id or not sources or not completed or event_ts is None:
            invalid_reasons.append("GPU completion lacks per-key source attribution")
            continue
        source_keys = {key_id for key_id, _job, _generation in sources}
        if source_keys != set(completed) or len(sources) != len(completed):
            invalid_reasons.append(
                f"GPU completion source/key mismatch for request {request_id}"
            )
            continue
        event_causal: set[tuple[str, str, int, int]] = set()
        for key_id, job_id, generation in sources:
            identity = (request_id, key_id, job_id, generation)
            source = (job_id, generation)
            submitted_event = submitted.get(source)
            ssd_event = ssd_completed.get(job_id)
            cpu_event = cpu_completed.get(source)
            prepared_ts = prepared_keys.get(identity)
            submitted_keys = key_ids(submitted_event or {}, "key_ids")
            ssd_keys = key_ids(ssd_event or {}, "completed_key_ids")
            cpu_keys = key_ids(cpu_event or {}, "completed_key_ids")
            if (
                submitted_event is None
                or ssd_event is None
                or cpu_event is None
                or identity not in request_cpu_keys
                or prepared_ts is None
                or key_id not in submitted_keys
                or key_id not in ssd_keys
                or key_id not in cpu_keys
            ):
                invalid_reasons.append(
                    "incomplete physical promotion chain "
                    f"request={request_id},key={key_id},job={job_id},"
                    f"generation={generation}"
                )
                continue
            times = (
                timestamp(submitted_event),
                timestamp(ssd_event),
                timestamp(cpu_event),
                prepared_ts,
                event_ts,
            )
            if not strictly_increasing(times):
                invalid_reasons.append(
                    "out-of-order physical promotion chain "
                    f"request={request_id},key={key_id},job={job_id},"
                    f"generation={generation}"
                )
                continue
            monotonic_times = (
                integer(submitted_event, "submitted_monotonic_ns"),
                integer(ssd_event, "validation_completed_monotonic_ns"),
                integer(ssd_event, "cpu_commit_started_monotonic_ns"),
                integer(ssd_event, "cpu_commit_completed_monotonic_ns"),
                integer(cpu_event, "cpu_published_monotonic_ns"),
            )
            if not strictly_increasing(monotonic_times):
                invalid_reasons.append(
                    "out-of-order monotonic promotion stages "
                    f"request={request_id},key={key_id},job={job_id},"
                    f"generation={generation}"
                )
                continue
            event_causal.add(identity)
        if len(event_causal) == len(completed):
            duplicates = event_causal & causal_keys
            if duplicates:
                invalid_reasons.append(
                    f"duplicate GPU completion attribution for request {request_id}"
                )
                continue
            tokens = integer(event, "tokens")
            if tokens is None or tokens <= 0:
                invalid_reasons.append(
                    f"GPU completion lacks positive tokens for request {request_id}"
                )
                continue
            causal_keys.update(event_causal)
            causal_tokens += tokens
            completed_requests.add(request_id)
            stage_counts["gpu_completed_requests"] += 1

    shared_join_intervals: list[tuple[int, int]] = []
    shared_join_observations: list[dict[str, Any]] = []
    shared_join_unresolved = 0
    for event in zero_increment_rows:
        event_ts = timestamp(event)
        request_id = str(event.get("request_id", "") or "")
        jobs = event.get("source_job_ids")
        if (
            event_ts is None
            or not request_id
            or not isinstance(jobs, list)
            or not jobs
        ):
            shared_join_unresolved += 1
            continue
        source_publish_times: list[int] = []
        for raw_job_id in jobs:
            try:
                job_id = int(raw_job_id)
            except (TypeError, ValueError):
                source_publish_times = []
                break
            matches = [
                timestamp(row)
                for (candidate_job, _generation), row in cpu_completed.items()
                if candidate_job == job_id
            ]
            if not matches or any(value is None for value in matches):
                source_publish_times = []
                break
            source_publish_times.append(
                max(int(value) for value in matches if value is not None)
            )
        if not source_publish_times:
            shared_join_unresolved += 1
            continue
        terminal_times = [
            int(candidate_ts)
            for candidate in ordered_events
            if candidate.get("event")
            in {
                "promotion_waiter_joined",
                "promotion_plan_reserved",
                "promotion_fallback",
            }
            and str(candidate.get("request_id", "") or "") == request_id
            and (candidate_ts := timestamp(candidate)) is not None
            and candidate_ts > event_ts
        ]
        if not terminal_times:
            shared_join_unresolved += 1
            continue
        # Joining a shared flight cannot remove its SSD read.  If the current
        # request joined before CPU publication, an earlier join has no endpoint
        # benefit.  Only delay that remains *after* every source flight has
        # published is an eliminable shared-join ceiling.
        publish_ts = max(source_publish_times)
        terminal_ts = min(terminal_times)
        if terminal_ts > publish_ts:
            interval = (max(event_ts, publish_ts), terminal_ts)
            shared_join_intervals.append(interval)
            shared_join_observations.append(
                {
                    "request_id": request_id,
                    "start_timestamp_ns": interval[0],
                    "finish_timestamp_ns": interval[1],
                }
            )
    shared_join_us = interval_union_us(shared_join_intervals)

    late_bind_intervals: list[tuple[int, int]] = []
    late_bind_unknown_cost = 0
    late_bind_rows = [
        event
        for event in resource_rows
        if str(event.get("reason", "") or "")
        in {"cpu_reserve_limit", "cpu_allocation_unavailable"}
    ]
    for event in late_bind_rows:
        recompute_us = number(event, "recompute_cost_us")
        load_us = number(event, "load_cost_us")
        event_ts = timestamp(event)
        if recompute_us is None or load_us is None or event_ts is None:
            late_bind_unknown_cost += 1
            continue
        benefit_us = max(0.0, recompute_us - load_us)
        late_bind_intervals.append(
            (event_ts, event_ts + int(benefit_us * 1_000.0))
        )
    late_bind_us = interval_union_us(late_bind_intervals)

    producer_intervals: list[tuple[int, int]] = []
    producer_interval_observations: list[dict[str, Any]] = []
    producer_unresolved = 0
    producer_partial_excluded = 0
    earliest_producer_by_flight: dict[tuple[int, int], dict[str, Any]] = {}
    for event in producer_rows:
        observed_ts = timestamp(event)
        job_id = integer(event, "job_id")
        generation = integer(event, "flight_generation")
        if observed_ts is None or job_id is None or generation is None:
            producer_unresolved += 1
            continue
        if str(event.get("overlap_scope", "") or "") != "entire_flight":
            producer_partial_excluded += 1
            continue
        source = (job_id, generation)
        previous = earliest_producer_by_flight.get(source)
        if previous is None or observed_ts < int(timestamp(previous) or observed_ts):
            earliest_producer_by_flight[source] = event
    for (job_id, generation), event in earliest_producer_by_flight.items():
        observed_ts = int(timestamp(event) or 0)
        completion = cpu_completed.get((job_id, generation))
        completion_ts = timestamp(completion or {})
        if completion_ts is None:
            producer_unresolved += 1
            continue
        producer_intervals.append((observed_ts, completion_ts))
        raw_beneficiaries = event.get("consumer_request_ids")
        beneficiary_request_ids = (
            sorted(
                {
                    str(value)
                    for value in raw_beneficiaries
                    if str(value)
                }
            )
            if isinstance(raw_beneficiaries, list)
            else []
        )
        if not beneficiary_request_ids:
            producer_unresolved += 1
            producer_intervals.pop()
            continue
        producer_interval_observations.append(
            {
                "beneficiary_request_ids": beneficiary_request_ids,
                "start_timestamp_ns": observed_ts,
                "finish_timestamp_ns": completion_ts,
            }
        )
    producer_us = interval_union_us(producer_intervals)

    opportunities = {
        "shared_zero_increment_join": {
            "event_count": len(zero_increment_rows),
            "conservative_potential_us": (
                shared_join_us if shared_join_unresolved == 0 else None
            ),
            "unresolved_event_count": shared_join_unresolved,
            "interval_observations": shared_join_observations,
        },
        "late_cpu_binding": {
            "event_count": len(late_bind_rows),
            "conservative_potential_us": (
                late_bind_us if late_bind_unknown_cost == 0 else None
            ),
            "unknown_cost_event_count": late_bind_unknown_cost,
            "non_cpu_block_event_count_excluded": (
                len(resource_rows) - len(late_bind_rows)
            ),
            "observations": [
                {
                    key: event.get(key)
                    for key in (
                        "request_id",
                        "reason",
                        "saved_tokens",
                        "load_blocks",
                        "recompute_cost_us",
                        "load_cost_us",
                        "timestamp_ns",
                    )
                }
                for event in late_bind_rows
            ],
        },
        "producer_supersession": {
            "event_count": len(producer_rows),
            "conservative_potential_us": (
                producer_us if producer_unresolved == 0 else None
            ),
            "unresolved_event_count": producer_unresolved,
            "partial_flight_event_count_excluded": producer_partial_excluded,
            "interval_observations": producer_interval_observations,
        },
        "completion_queue": {
            "summary_seen": poll_summary_seen,
            "snapshot_count": poll_snapshot_count,
            "source_count": len(poll_source_ids),
            "source_ids": poll_source_ids,
            "final_summary_seen": poll_final_summary_seen,
            "pre_shutdown_snapshot_seen": poll_pre_shutdown_snapshot_seen,
            "poll_calls": poll_calls if poll_summary_seen else None,
            "jobs_examined": poll_jobs_examined if poll_summary_seen else None,
            "completed_jobs": poll_completed_jobs if poll_summary_seen else None,
            "conservative_potential_us": poll_cpu_us if poll_summary_seen else None,
            "observation_elapsed_us": (
                poll_observation_elapsed_us if poll_summary_seen else None
            ),
        },
    }
    external_gpu_source_attribution = _external_gpu_source_attribution(events)
    if external_gpu_source_attribution["valid"] is False:
        invalid_reasons.extend(
            "external GPU source attribution: " + reason
            for reason in external_gpu_source_attribution["invalid_reasons"]
        )
    return {
        "schema_version": "saver.promotion-execution-funnel.v1",
        "available": bool(events),
        "valid": not invalid_reasons,
        "invalid_reasons": sorted(set(invalid_reasons)),
        "stages": stage_counts,
        "causal_gpu_completed_requests": sorted(completed_requests),
        "causal_gpu_completed_keys": len(causal_keys),
        "causal_gpu_completed_tokens": causal_tokens,
        "aggregate_external_hit_excluded": True,
        "external_gpu_source_attribution": external_gpu_source_attribution,
        "opportunities": opportunities,
    }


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
    pace_weight_updates = 0
    policy_eviction_learner_commits = 0
    pace_logical_eviction_commits = 0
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
    promotion_execution_events: list[dict[str, Any]] = []
    chain_eviction_events: list[dict[str, Any]] = []
    tier_joint_store_events: list[dict[str, Any]] = []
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
            if name in _PROMOTION_EXECUTION_EVENTS:
                promotion_execution_events.append(event)
            if name in {
                "policy_eviction_decision",
                "policy_eviction_decision_closed",
            }:
                chain_eviction_events.append(event)
            if name in {
                "tier_joint_store_plan",
                "tier_joint_store_plan_closed",
            }:
                tier_joint_store_events.append(event)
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
                if (
                    feedback == "eviction"
                    and event.get("learner_committed") is True
                ):
                    policy_eviction_learner_commits += event_count
                    if (
                        event.get("policy_mode") == "pace"
                        and event.get("ghost_feedback_scope")
                        == "logical_content"
                    ):
                        pace_logical_eviction_commits += event_count
            elif name == "policy_feedback_transaction_closed":
                learner_commit_count = event.get("learner_commit_count", 0)
                if (
                    isinstance(learner_commit_count, int)
                    and not isinstance(learner_commit_count, bool)
                    and learner_commit_count > 0
                ):
                    policy_eviction_learner_commits += learner_commit_count
                    if event.get("policy_mode") == "pace":
                        pace_logical_eviction_commits += learner_commit_count
            elif name == "policy_fallback":
                reason = str(event.get("reason", "unknown"))
                policy_fallbacks[reason] = policy_fallbacks.get(reason, 0) + 1
            elif name == "policy_weight_update":
                policy_weight_updates += 1
                if event.get("policy_mode") == "pace":
                    pace_weight_updates += 1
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
    promotion_execution_funnel = _promotion_execution_funnel(
        promotion_execution_events
    )
    chain_eviction_funnel = _chain_eviction_funnel(chain_eviction_events)
    tier_joint_store_funnel = _tier_joint_store_funnel(tier_joint_store_events)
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
        "pace_weight_updates": pace_weight_updates,
        "policy_eviction_learner_commits": (
            policy_eviction_learner_commits
        ),
        "pace_logical_eviction_commits": pace_logical_eviction_commits,
        "policy_feature_summary": policy_feature_summary,
        "backing_admissions": backing_admissions,
        "backing_admission_reasons": backing_admission_reasons,
        "sticky_store_upgrades": sticky_store_upgrades,
        "backing_deferred_reasons": backing_deferred_reasons,
        "store_prefix_admission": store_prefix_admission,
        "promotion_timeline": promotion_timeline,
        "promotion_execution_funnel": promotion_execution_funnel,
        "chain_eviction_funnel": chain_eviction_funnel,
        "tier_joint_store_funnel": tier_joint_store_funnel,
        "backing_execution": backing_execution,
        "ssd_job_origins": ssd_job_origins,
        "observed_window_backing_utility": backing_utility,
        "observed_window_tier_chain": observed_tier_chain,
        "ghost_hits": {"policy": policy_feedback.get("ghost_hit", 0)},
        "ghost_total": policy_feedback.get("ghost_hit", 0),
        # Historical name retained for result compatibility.  PACE uses
        # negative-entropy multiplicative weights and must not be mislabeled
        # as FTRL.
        "ftrl_updates": policy_weight_updates - pace_weight_updates,
        "eviction_count": policy_feedback.get("eviction", 0),
    }
