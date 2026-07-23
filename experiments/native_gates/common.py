"""Pure parsing and judgement helpers for native data-path gates.

These helpers intentionally know nothing about CLI parsing, subprocess
execution, artifact-directory ownership, or gate ordering.  Keeping those
concerns in :mod:`experiments.run_native_data_gates` preserves the runner's
public behavior while making its evidence judgements independently testable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.runtime.artifacts import load_jsonl_objects


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected a JSON object: {path}")
    return payload


def _load_events(run_dir: Path) -> list[dict[str, Any]]:
    events, parse_errors = load_jsonl_objects(
        sorted((run_dir / "raw_metrics").glob("*.jsonl"))
    )
    if parse_errors:
        rendered = "; ".join(
            f"{error['path']}:{error['line']}: {error['error']}"
            for error in parse_errors[:8]
        )
        raise RuntimeError(
            f"raw metrics contain {len(parse_errors)} malformed records: {rendered}"
        )
    return sorted(events, key=lambda event: int(event.get("timestamp_ns", 0) or 0))


def _load_samples(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "request_samples.jsonl"
    if not path.is_file():
        return []
    samples, parse_errors = load_jsonl_objects([path])
    if parse_errors:
        rendered = "; ".join(
            f"{error['path']}:{error['line']}: {error['error']}"
            for error in parse_errors[:8]
        )
        raise RuntimeError(
            "request samples contain "
            f"{len(parse_errors)} malformed records: {rendered}"
        )
    return samples


def _key_ids(event: dict[str, Any], field: str) -> tuple[str, ...]:
    value = event.get(field, [])
    if not isinstance(value, list):
        raise AssertionError(f"{event.get('event')}: {field} must be a list")
    keys = tuple(str(item) for item in value)
    if len(keys) != len(set(keys)):
        raise AssertionError(f"{event.get('event')}: {field} contains duplicates")
    return keys


def _causal_three_tier_roundtrip_keys(
    events: list[dict[str, Any]],
    *,
    not_before_ns: int = 0,
) -> set[str]:
    """Return keys with an observed store -> load -> GPU completion chain."""
    timestamps: dict[str, dict[str, list[int]]] = {}
    stages = {
        "ssd_store_complete": "store",
        "ssd_load_complete": "load",
        "promotion_gpu_load_completed": "gpu",
    }
    for event in events:
        stage = stages.get(str(event.get("event", "")))
        if stage is None:
            continue
        keys = _key_ids(event, "completed_key_ids")
        if stage == "store":
            completed = int(event.get("completed_blocks", 0) or 0)
            completed_bytes = int(event.get("completed_bytes", 0) or 0)
            if not keys or completed != len(keys) or completed_bytes <= 0:
                continue
        elif stage == "load":
            completed = int(event.get("completed_blocks", 0) or 0)
            completed_bytes = int(event.get("completed_bytes", 0) or 0)
            if (
                event.get("success") is not True
                or not keys
                or completed != len(keys)
                or completed_bytes <= 0
            ):
                continue
        elif event.get("success") is not True or not keys:
            continue
        elif (
            int(
                event.get(
                    "completed_blocks",
                    event.get("blocks", 0),
                )
                or 0
            )
            != len(keys)
        ):
            continue
        timestamp_ns = int(event.get("timestamp_ns", 0) or 0)
        if timestamp_ns <= 0:
            continue
        if stage == "store" and timestamp_ns < not_before_ns:
            continue
        for key in keys:
            per_key = timestamps.setdefault(
                key, {"store": [], "load": [], "gpu": []}
            )
            per_key[stage].append(timestamp_ns)
    causal: set[str] = set()
    for key, per_key in timestamps.items():
        if any(
            store_ns <= load_ns <= gpu_ns
            for store_ns in per_key["store"]
            for load_ns in per_key["load"]
            for gpu_ns in per_key["gpu"]
        ):
            causal.add(key)
    return causal


def _post_fault_load_to_gpu_key_sets(
    events: list[dict[str, Any]],
    fault_timestamp_ns: int,
) -> set[frozenset[str]]:
    """Return complete key sets loaded from SSD and then committed to GPU."""
    loaded: dict[int, tuple[frozenset[str], int]] = {}
    flights: list[tuple[frozenset[str], frozenset[str], int]] = []
    completed: set[frozenset[str]] = set()
    for event in sorted(events, key=lambda item: int(item.get("timestamp_ns", 0))):
        timestamp_ns = int(event.get("timestamp_ns", 0) or 0)
        if timestamp_ns <= fault_timestamp_ns:
            continue
        if (
            event.get("event") == "ssd_load_complete"
            and event.get("success") is True
        ):
            keys = _key_ids(event, "completed_key_ids")
            job_id = event.get("job_id")
            if (
                keys
                and job_id is not None
                and int(event.get("completed_blocks", 0) or 0) == len(keys)
                and int(event.get("completed_bytes", 0) or 0) > 0
            ):
                loaded[int(job_id)] = (frozenset(keys), timestamp_ns)
        elif (
            event.get("event") == "promotion_flight_completed"
            and event.get("success") is True
            and event.get("job_id") is not None
        ):
            job_id = int(event["job_id"])
            keys = frozenset(_key_ids(event, "completed_key_ids"))
            consumers = frozenset(
                str(value) for value in event.get("consumer_request_ids", [])
            )
            load = loaded.get(job_id)
            if (
                keys
                and consumers
                and load is not None
                and load[0] == keys
                and load[1] <= timestamp_ns
            ):
                flights.append((keys, consumers, timestamp_ns))
        elif (
            event.get("event") == "promotion_gpu_load_completed"
            and event.get("success") is True
        ):
            keys = _key_ids(event, "completed_key_ids")
            completed_blocks = int(
                event.get("completed_blocks", event.get("blocks", 0)) or 0
            )
            if not keys or completed_blocks != len(keys):
                continue
            key_set = frozenset(keys)
            if any(
                flight_keys == key_set
                and str(event.get("request_id", "")) in consumers
                and flight_ns <= timestamp_ns
                for flight_keys, consumers, flight_ns in flights
            ):
                completed.add(key_set)
    return completed


def _common_service_checks(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    diagnostic_only_required: bool = False,
) -> dict[str, bool]:
    config = result.get("config", {})
    run_id = str(config.get("run_id", ""))
    metrics_run_id = str(config.get("metrics_run_id", ""))
    event_run_ids = {
        str(event.get("run_id")) for event in events if event.get("run_id")
    }
    checks = {
        "connector_mode=saver-offload": (
            config.get("connector_mode") == "saver-offload"
        ),
        "request_errors=0": int(result.get("phase", {}).get("num_errors", 0) or 0)
        == 0,
        "exact_match=true": result.get("validation", {}).get("exact_match") is True,
        "run_identity_present": bool(run_id and metrics_run_id),
        "run_identity_consistent": bool(run_id and run_id == metrics_run_id),
        "clean_identified_commit": (
            bool(config.get("metrics_git_commit"))
            and config.get("metrics_git_dirty") is False
        ),
        "raw_metrics_present": bool(events),
        "raw_metrics_run_scoped": bool(events and event_run_ids == {run_id}),
    }
    if diagnostic_only_required:
        checks.update(
            {
                "diagnostic_only=true": result.get("diagnostic_only") is True,
                "performance_claim_eligible=false": (
                    result.get("performance_claim_eligible") is False
                ),
            }
        )
    return checks


def _judgement(
    *, checks: dict[str, bool], evidence: dict[str, Any], scope: str
) -> dict[str, Any]:
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "passed" if not failed else "failed",
        "passed": not failed,
        "scope": scope,
        "checks": checks,
        "failed_checks": failed,
        "evidence": evidence,
        "performance_claim_eligible": False,
    }


def _unsupported(scope: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "status": "unsupported",
        "passed": False,
        "scope": scope,
        "value": None,
        "unit": "N/A",
        "unavailable_reason": reason,
        "performance_claim_eligible": False,
        **extra,
    }


def _service_gate_client_facts(
    result: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    payload = result.get("service_gate_evidence", {})
    if not isinstance(payload, dict):
        return {}
    nested = payload.get(kind)
    if isinstance(nested, dict):
        return nested
    expected_kind = f"{kind}_client"
    if payload.get("kind") == expected_kind:
        return payload
    return {}


def _request_id_matches(manager_request_id: object, client_request_id: object) -> bool:
    manager_id = str(manager_request_id or "")
    client_id = str(client_request_id or "")
    if not client_id:
        return False
    if manager_id in {client_id, f"cmpl-{client_id}"}:
        return True
    return bool(
        re.fullmatch(
            rf"cmpl-{re.escape(client_id)}-0-[0-9a-fA-F]{{8}}",
            manager_id,
        )
    )


def _client_records(
    service: dict[str, Any],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    bool,
]:
    records = service.get("request_identity", [])
    if not isinstance(records, list) or not records:
        return {}, [], [], {}, False
    if any(not isinstance(item, dict) for item in records):
        return {}, [], [], {}, False

    by_request_id: dict[str, dict[str, Any]] = {}
    valid = True
    for item in records:
        request_id = str(item.get("request_id", ""))
        if (
            not request_id
            or request_id in by_request_id
            or str(item.get("rid", "")) != request_id
        ):
            valid = False
            continue
        by_request_id[request_id] = item

    reference_id = str(service.get("reference_request_id", ""))
    raw_recovery_ids = service.get("recovery_request_ids", [])
    recovery_ids = (
        [str(item) for item in raw_recovery_ids]
        if isinstance(raw_recovery_ids, list)
        else []
    )
    primer_id = str(service.get("primer_request_id", ""))
    if (
        not reference_id
        or not recovery_ids
        or len(set(recovery_ids)) != len(recovery_ids)
        or reference_id in recovery_ids
    ):
        valid = False

    reference = by_request_id.get(reference_id, {})
    recovery = [by_request_id.get(request_id, {}) for request_id in recovery_ids]
    primer = by_request_id.get(primer_id, {}) if primer_id else {}
    kind = str(service.get("kind", ""))
    expected_phases = {
        "partial_prefix_client": ("reference", "partial_recovery", "primer"),
        "shared_flight_client": ("reference", "shared_recovery", None),
    }.get(kind)
    valid = bool(
        valid
        and expected_phases is not None
        and len(by_request_id) == len(records)
        and reference
        and all(recovery)
        and str(reference.get("phase", "")) == expected_phases[0]
        and all(
            str(item.get("phase", "")) == expected_phases[1]
            for item in recovery
        )
        and (
            (
                expected_phases[2] is None
                and not primer_id
            )
            or (
                expected_phases[2] is not None
                and bool(primer)
                and str(primer.get("phase", "")) == expected_phases[2]
            )
        )
        # Schema v2 has one canonical ledger. Detached copies would re-open
        # the evidence-splicing ambiguity this contract removes.
        and not any(key in service for key in ("reference", "recovery", "primer"))
    )
    return reference, recovery, records, primer, valid


def _client_identity_valid(record: dict[str, Any]) -> bool:
    request_id = str(record.get("request_id", ""))
    response_id = str(record.get("response_request_id", ""))
    declared = record.get("request_id_match", record.get("match"))
    return bool(
        record.get("success", True)
        and request_id
        and response_id == request_id
        and declared is True
    )


def _client_same_boundary(
    reference: dict[str, Any],
    recovery: list[dict[str, Any]],
) -> bool:
    if not _client_identity_valid(reference) or not recovery:
        return False
    prompt_sha = str(reference.get("prompt_sha256", ""))
    output_sha = str(reference.get("output_sha256", ""))
    prompt_tokens = int(reference.get("prompt_tokens", 0) or 0)
    cached_tokens = int(reference.get("cached_tokens", 0) or 0)
    return bool(
        prompt_sha
        and output_sha
        and prompt_tokens > 0
        and cached_tokens > 0
        and all(
            _client_identity_valid(item)
            and str(item.get("prompt_sha256", "")) == prompt_sha
            and str(item.get("output_sha256", "")) == output_sha
            and int(item.get("prompt_tokens", 0) or 0) == prompt_tokens
            and int(item.get("cached_tokens", 0) or 0) == cached_tokens
            for item in recovery
        )
    )


def _latest_finished_state(
    events: list[dict[str, Any]],
    client_request_ids: set[str],
    *,
    after_ns: int,
) -> dict[str, Any]:
    snapshots = [
        event
        for event in events
        if event.get("event") == "promotion_state_snapshot"
        and event.get("trigger") == "request_finished"
        and any(
            _request_id_matches(event.get("request_id"), request_id)
            for request_id in client_request_ids
        )
        and int(event.get("timestamp_ns", 0) or 0) >= after_ns
    ]
    return max(
        snapshots,
        key=lambda event: int(event.get("timestamp_ns", 0) or 0),
        default={},
    )


def _state_is_zero(state: dict[str, Any]) -> bool:
    return bool(state) and all(
        int(state.get(field, -1)) == 0
        for field in (
            "active_plans",
            "promotion_scans",
            "waiting_requests",
            "key_flights",
            "physical_flight_jobs",
            "job_tokens",
            "promotion_transfer_jobs",
            "deferred_requests",
            "reserved_ref_keys",
            "reserved_refs",
            "gpu_load_tracking_requests",
            "staging_blocks",
            "secondary_pending_read_jobs",
            "secondary_pending_read_bytes",
            "secondary_active_read_refs",
            "secondary_queued_read_blocks",
        )
    )
