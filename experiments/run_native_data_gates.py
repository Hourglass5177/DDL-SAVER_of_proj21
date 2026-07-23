#!/usr/bin/env python3
"""Orchestrate the minimal native-Linux SAVER data-path gates.

This runner deliberately delegates service lifecycle ownership to
``saver_bench.py`` and ``run_competition_metrics.py``.  It only builds public
CLI commands and judges their run-scoped artifacts.  A missing deterministic
workload or fault hook is reported as ``unsupported``/``N/A``; it is never
substituted with a weaker workload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.runtime.adaptive_trace import load_trace
from src.runtime.artifacts import (
    load_jsonl_objects,
    write_sha256_manifest as _write_sha256_manifest,
)


GATES = (
    "expected-ssd-fault",
    "shared-flight",
    "partial-prefix",
    "trace-connectivity",
)

FAULT_CASES: dict[str, dict[str, Any]] = {
    "enospc": {
        "hook": "enospc_before_write",
        "direction": "store",
        "failure_code": "enospc",
        "execution_supported": True,
        "requires_resource_skipped": True,
        "description": "one-shot ENOSPC before payload write",
    },
    "after-publish": {
        "hook": "error_after_publish",
        "direction": "store",
        "failure_code": "after_publish",
        "execution_supported": True,
        "requires_resource_skipped": False,
        "description": "one-shot error after file rename but before catalog publication",
        "limitation": (
            "this point proves non-publication in the live service; exact orphan "
            "restart reconciliation remains a separate persistence gate"
        ),
    },
    "load-cancel": {
        "hook": "cancel_before_load_commit",
        "direction": "load",
        "failure_code": "canceled",
        "execution_supported": True,
        "requires_resource_skipped": False,
        "description": "one-shot cancellation after staged read and before CPU commit",
    },
    "short-write": {
        "hook": None,
        "execution_supported": False,
        "description": "short physical write",
        "unavailable_reason": "saver_bench exposes no service-safe short-write hook",
    },
    "queue-saturation": {
        "hook": None,
        "execution_supported": False,
        "description": "deterministic SSD write-queue saturation",
        "unavailable_reason": (
            "queue pressure is configurable but no deterministic service-safe "
            "saturation hook identifies the expected skipped keys"
        ),
    },
    "crash-reconciliation": {
        "hook": None,
        "execution_supported": False,
        "description": "crash between SSD transaction phases followed by restart",
        "unavailable_reason": "no runner-owned crash-phase hook is exposed",
    },
}


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty path: {path}")
    path.mkdir(parents=True, exist_ok=True)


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


def _aggregate_metrics(run_dir: Path, run_id: str) -> dict[str, Any]:
    from src.integration.vllm.offloading.metrics import aggregate_metrics

    return aggregate_metrics(run_dir / "raw_metrics", run_id)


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


def _evaluate_expected_fault(
    case: str,
    result: dict[str, Any],
    events: list[dict[str, Any]],
    aggregate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract = FAULT_CASES[case]
    direction = str(contract["direction"])
    failure_code = str(contract["failure_code"])
    fault_events = [
        event
        for event in events
        if event.get("event") == f"ssd_{direction}_complete"
        and event.get("failure_code") == failure_code
    ]
    attempted_keys: set[str] = set()
    completed_keys: set[str] = set()
    ordinary_skipped_keys: set[str] = set()
    failed_attempts: list[tuple[str, int]] = []
    fault_event_partitions_valid = True
    for event in fault_events:
        event_attempted = set(_key_ids(event, "attempted_key_ids"))
        event_completed = set(_key_ids(event, "completed_key_ids"))
        skip_sets = [
            set(_key_ids(event, field))
            for field in (
                "skipped_existing_key_ids",
                "skipped_pending_key_ids",
                "policy_skipped_key_ids",
            )
        ]
        event_skipped = set().union(*skip_sets)
        event_resource_skipped = set(
            _key_ids(event, "resource_skipped_key_ids")
        )
        event_failed = event_attempted - event_completed - event_skipped
        partitions = [event_completed, *skip_sets, event_resource_skipped]
        pairwise_disjoint = all(
            not (left & right)
            for index, left in enumerate(partitions)
            for right in partitions[index + 1 :]
        )
        fault_event_partitions_valid = fault_event_partitions_valid and (
            pairwise_disjoint
            and set().union(*partitions) <= event_attempted
            and (
                not contract.get("requires_resource_skipped")
                or event_resource_skipped == event_failed
            )
        )
        attempted_keys.update(event_attempted)
        completed_keys.update(event_completed)
        ordinary_skipped_keys.update(event_skipped)
        failed_attempts.extend(
            (key, int(event.get("timestamp_ns", 0) or 0))
            for key in event_failed
        )
    failed_keys = {key for key, _timestamp_ns in failed_attempts}
    latest_fault_timestamp_ns = max(
        (timestamp_ns for _key, timestamp_ns in failed_attempts),
        default=0,
    )
    publication_events = [
        event
        for event in events
        if event.get("event") == "ssd_store_published"
        and event.get("success") is True
    ]
    gpu_completion_events = [
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
        and event.get("success") is True
    ]
    invalid_publications: set[str] = set()
    invalid_external_hits: set[str] = set()
    recovered_after_fault: set[str] = set()
    for key, fault_timestamp_ns in failed_attempts:
        if direction == "store":
            recovery_events = [
                event
                for event in publication_events
                if str(event.get("key_id", "")) == key
                and int(event.get("timestamp_ns", 0) or 0) > fault_timestamp_ns
            ]
            invalid_publications.update(
                {key}
                if any(
                    str(event.get("key_id", "")) == key
                    and int(event.get("timestamp_ns", 0) or 0)
                    <= fault_timestamp_ns
                    for event in publication_events
                )
                else set()
            )
        else:
            recovery_events = [
                event
                for event in events
                if event.get("event") == "ssd_load_complete"
                and event.get("success") is True
                and key in _key_ids(event, "completed_key_ids")
                and int(event.get("timestamp_ns", 0) or 0) > fault_timestamp_ns
            ]
        recovery_timestamp_ns = min(
            (
                int(event.get("timestamp_ns", 0) or 0)
                for event in recovery_events
            ),
            default=None,
        )
        if recovery_timestamp_ns is not None:
            recovered_after_fault.add(key)
        if any(
            key in _key_ids(event, "completed_key_ids")
            and int(event.get("timestamp_ns", 0) or 0) >= fault_timestamp_ns
            and (
                recovery_timestamp_ns is None
                or int(event.get("timestamp_ns", 0) or 0)
                < recovery_timestamp_ns
            )
            for event in gpu_completion_events
        ):
            invalid_external_hits.add(key)
    unaffected_roundtrip_keys = (
        _causal_three_tier_roundtrip_keys(
            events,
            not_before_ns=latest_fault_timestamp_ns,
        )
        - failed_keys
    )
    post_fault_load_to_gpu_key_sets = _post_fault_load_to_gpu_key_sets(
        events, latest_fault_timestamp_ns
    )
    failed_key_set = frozenset(failed_keys)
    complete_post_cancel_retry = (
        bool(failed_key_set)
        and failed_key_set in post_fault_load_to_gpu_key_sets
    )
    post_fault_load_to_gpu_keys = set().union(
        *(set(key_set) for key_set in post_fault_load_to_gpu_key_sets)
    ) if post_fault_load_to_gpu_key_sets else set()
    resource_skipped_keys = {
        key
        for event in fault_events
        for key in _key_ids(event, "resource_skipped_key_ids")
    }
    event_name = f"ssd_{direction}_complete"
    aggregate = aggregate or {}
    aggregated_failure_count = int(
        aggregate.get("event_failure_codes", {})
        .get(event_name, {})
        .get(failure_code, len(fault_events))
        or 0
    )
    aggregated_resource_skips = int(
        aggregate.get("resource_skipped_key_counts", {}).get(
            event_name, len(resource_skipped_keys)
        )
        or 0
    )
    functional_gate = result.get("functional_evidence_gate", {})
    expected_gate_failure = (
        "ssd_store_failures=0" if direction == "store" else "ssd_load_failures=0"
    )
    functional_predicates = functional_gate.get("predicates", {})
    failed_functional_predicates = set(
        str(value) for value in functional_gate.get("failed_predicates", [])
    )
    checks = _common_service_checks(result, events)
    checks.update(
        {
            "expected_fault_observed": bool(fault_events),
            "one_shot_fault_event": len(fault_events) == 1,
            "aggregated_failure_code_observed": aggregated_failure_count > 0,
            "ordinary_roundtrip_gate_was_requested": (
                functional_gate.get("requested") == "offload-roundtrip"
            ),
            "ordinary_gate_failed_only_expected_fault_predicate": (
                functional_gate.get("passed") is False
                and functional_predicates.get(expected_gate_failure) is False
                and failed_functional_predicates == {expected_gate_failure}
                and all(
                    value is True
                    for name, value in functional_predicates.items()
                    if name != expected_gate_failure
                )
            ),
            "failed_keys_identified": bool(failed_keys),
            "completed_key_counts_consistent": all(
                len(_key_ids(event, "completed_key_ids"))
                == int(event.get("completed_blocks", 0) or 0)
                for event in fault_events
            ),
            "fault_event_key_partitions_valid": fault_event_partitions_valid,
            "load_cancel_staged_all_or_nothing": (
                case != "load-cancel"
                or bool(fault_events)
                and all(
                    int(event.get("completed_blocks", 0) or 0) == 0
                    and int(event.get("completed_bytes", event.get("bytes", 0)) or 0)
                    == 0
                    and not _key_ids(event, "completed_key_ids")
                    for event in fault_events
                )
            ),
            "load_cancel_recovery_outputs_exact": (
                case != "load-cancel"
                or result.get("validation", {}).get(
                    "all_recovery_phases_exact"
                )
                is True
            ),
            "fault_keys_not_reported_physical_store": (
                direction != "store" or not invalid_publications
            ),
            "fault_keys_not_reported_external_hit_before_retry": (
                not invalid_external_hits
            ),
            "unaffected_same_run_three_tier_roundtrip": bool(
                unaffected_roundtrip_keys or case == "load-cancel"
            ),
            "load_cancel_retried_complete_failed_set_to_gpu": (
                case != "load-cancel" or complete_post_cancel_retry
            ),
            "gpu_reference_cached_tokens>0": int(
                result.get("validation", {}).get("reference_cached_tokens", 0) or 0
            )
            > 0,
            "physical_external_hit_tokens>0": int(
                result.get("saver", {}).get("external_hit_tokens", 0) or 0
            )
            > 0,
            "load_cancel_not_quarantined": (
                case != "load-cancel"
                or all(event.get("quarantined") is False for event in fault_events)
            ),
            "resource_skip_attribution": (
                not contract.get("requires_resource_skipped")
                or bool(failed_keys)
                and failed_keys == resource_skipped_keys
                and aggregated_resource_skips >= len(failed_keys)
            ),
        }
    )
    return _judgement(
        checks=checks,
        scope="expected SSD fault fail-open correctness",
        evidence={
            "case": case,
            "hook": contract["hook"],
            "failure_code": failure_code,
            "fault_event_count": len(fault_events),
            "aggregated_failure_count": aggregated_failure_count,
            "aggregated_resource_skipped_key_count": aggregated_resource_skips,
            "attempted_key_ids": sorted(attempted_keys),
            "completed_key_ids": sorted(completed_keys),
            "failed_key_ids": sorted(failed_keys),
            "ordinary_skipped_key_ids": sorted(ordinary_skipped_keys),
            "resource_skipped_key_ids": sorted(resource_skipped_keys),
            "fault_keys_published_before_failure": sorted(invalid_publications),
            "fault_keys_gpu_completed_before_retry": sorted(invalid_external_hits),
            "fault_keys_recovered_after_retry": sorted(recovered_after_fault),
            "unaffected_roundtrip_key_ids": sorted(unaffected_roundtrip_keys),
            "post_fault_load_to_gpu_key_ids": sorted(
                post_fault_load_to_gpu_keys
            ),
            "post_fault_load_to_gpu_key_sets": sorted(
                sorted(key_set) for key_set in post_fault_load_to_gpu_key_sets
            ),
            "post_cancel_complete_retry": complete_post_cancel_retry,
            "ordinary_roundtrip_gate_exit_semantics": (
                "the public gate is deliberately requested and must reject the "
                "expected SSD failure predicate; every other physical predicate "
                "must pass and this evaluator additionally binds failed/unaffected keys"
            ),
            "limitation": contract.get("limitation", ""),
        },
    )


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


def _evaluate_partial_prefix(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    scope = "largest continuous complete prefix plus recomputed tail"
    service = _service_gate_client_facts(result, "partial_prefix")
    if not service:
        return _unsupported(
            scope,
            "artifact lacks diagnostic same-boundary client request evidence",
        )
    reference, recoveries, _records, primer, canonical_records_valid = (
        _client_records(service)
    )
    recovery_client = recoveries[-1] if len(recoveries) == 1 else {}
    recovery_client_id = str(recovery_client.get("request_id", ""))
    truncations = [
        event
        for event in events
        if event.get("event") == "promotion_prefix_truncated"
        and event.get("success") is True
        and _request_id_matches(event.get("request_id"), recovery_client_id)
    ]
    truncation = truncations[-1] if truncations else {}
    manager_request_id = str(truncation.get("request_id", ""))
    completions = [
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
        and event.get("success") is True
        and str(event.get("request_id", "")) == manager_request_id
        and int(event.get("timestamp_ns", 0) or 0)
        >= int(truncation.get("timestamp_ns", 0) or 0)
    ]
    completion = completions[-1] if completions else {}
    block_tokens = int(truncation.get("block_tokens", 0) or 0)
    selected_blocks = int(truncation.get("selected_logical_blocks", 0) or 0)
    recompute_blocks = int(truncation.get("recompute_full_blocks", 0) or 0)
    requested_blocks = int(truncation.get("requested_logical_blocks", 0) or 0)
    selected_positions = [
        int(value) for value in truncation.get("selected_logical_positions", [])
    ]
    completed_positions = [
        int(value) for value in completion.get("completed_logical_positions", [])
    ]
    completed_tokens = int(completion.get("tokens", 0) or 0)
    completed_key_ids = (
        _key_ids(completion, "completed_key_ids") if completion else []
    )
    completed_keys = set(completed_key_ids)
    selected_key_ids = _key_ids(truncation, "selected_key_ids") if truncation else []
    selected_keys = set(selected_key_ids)
    job_events = [
        event
        for event in events
        if event.get("event") == "promotion_job_completed"
        and event.get("success") is True
        and str(event.get("request_id", "")) == manager_request_id
        and event.get("job_id") is not None
    ]
    job_ids = {int(event["job_id"]) for event in job_events}
    load_events = [
        event
        for event in events
        if event.get("event") == "ssd_load_complete"
        and event.get("success") is True
        and event.get("job_id") is not None
        and int(event["job_id"]) in job_ids
    ]
    load_key_counts: dict[str, int] = {}
    for event in load_events:
        for key in _key_ids(event, "completed_key_ids"):
            load_key_counts[key] = load_key_counts.get(key, 0) + 1
    physical_keys = {
        key
        for event in load_events
        for key in _key_ids(event, "completed_key_ids")
    }
    store_events = [
        event
        for event in events
        if event.get("event") == "ssd_store_complete"
        and event.get("success") is True
    ]
    published_events = [
        event
        for event in events
        if event.get("event") == "ssd_store_published"
        and event.get("success") is True
        and str(event.get("key_id", ""))
    ]
    flight_events = [
        event
        for event in events
        if event.get("event") == "promotion_flight_completed"
        and event.get("success") is True
        and event.get("job_id") is not None
        and int(event["job_id"]) in job_ids
    ]
    job_events_by_id = {
        job_id: [
            event for event in job_events if int(event["job_id"]) == job_id
        ]
        for job_id in job_ids
    }
    load_events_by_job = {
        job_id: [
            event for event in load_events if int(event["job_id"]) == job_id
        ]
        for job_id in job_ids
    }
    flight_events_by_job = {
        job_id: [
            event for event in flight_events if int(event["job_id"]) == job_id
        ]
        for job_id in job_ids
    }
    single_job_id = next(iter(job_ids)) if len(job_ids) == 1 else None
    single_job = (
        job_events_by_id[single_job_id][0]
        if single_job_id is not None
        and len(job_events_by_id[single_job_id]) == 1
        else {}
    )
    single_load = (
        load_events_by_job[single_job_id][0]
        if single_job_id is not None
        and len(load_events_by_job[single_job_id]) == 1
        else {}
    )
    single_flight = (
        flight_events_by_job[single_job_id][0]
        if single_job_id is not None
        and len(flight_events_by_job[single_job_id]) == 1
        else {}
    )
    load_key_ids = _key_ids(single_load, "completed_key_ids")
    flight_key_ids = _key_ids(single_flight, "completed_key_ids")
    load_keys = set(load_key_ids)
    flight_keys = set(flight_key_ids)
    # promotion_job_completed has no key-id field in the vLLM adapter.  Once
    # one load is bound to one job, that load is the job's auditable key set.
    direct_job_keys = set(_key_ids(single_job, "completed_key_ids"))
    job_keys = direct_job_keys or load_keys
    job_key_source = (
        "promotion_job_completed"
        if direct_job_keys
        else "unique_bound_ssd_load"
    )
    completion_ns = int(completion.get("timestamp_ns", 0) or 0)
    selected_block_key_contract = (
        selected_blocks == 1
        and selected_positions == [0]
        and len(selected_key_ids) == 1
        and len(selected_keys) == 1
    )
    one_terminal_event_per_job = bool(job_ids) and all(
        len(job_events_by_id[job_id]) == 1
        and len(flight_events_by_job[job_id]) == 1
        for job_id in job_ids
    )
    one_physical_load_per_job = bool(job_ids) and all(
        len(load_events_by_job[job_id]) == 1 for job_id in job_ids
    )
    unique_load_job_flight_binding = (
        len(job_ids) == 1
        and one_terminal_event_per_job
        and one_physical_load_per_job
    )
    load_geometry_valid = bool(single_load) and (
        int(single_load.get("completed_blocks", 0) or 0) == selected_blocks
        and int(single_load.get("completed_bytes", 0) or 0) > 0
        and len(load_key_ids) == selected_blocks
        and load_keys == selected_keys
    )
    job_geometry_valid = bool(single_job) and (
        int(single_job.get("blocks", 0) or 0) == selected_blocks
        and job_keys == selected_keys
    )
    flight_geometry_valid = bool(single_flight) and (
        int(single_flight.get("blocks", 0) or 0) == selected_blocks
        and len(flight_key_ids) == selected_blocks
        and flight_keys == selected_keys
    )
    load_job_flight_causality = bool(
        unique_load_job_flight_binding
        and single_load
        and single_job
        and single_flight
        and int(single_load.get("timestamp_ns", 0) or 0)
        <= int(single_job.get("timestamp_ns", 0) or 0)
        <= int(single_flight.get("timestamp_ns", 0) or 0)
        <= completion_ns
    )
    selected_key = next(iter(selected_keys), "")
    store_load_gpu_causality = bool(
        selected_key
        and load_job_flight_causality
        and any(
            str(published.get("key_id", "")) == selected_key
            and int(published.get("timestamp_ns", 0) or 0) > 0
            and int(published.get("timestamp_ns", 0) or 0)
            <= int(store.get("timestamp_ns", 0) or 0)
            <= int(truncation.get("timestamp_ns", 0) or 0)
            <= int(single_load.get("timestamp_ns", 0) or 0)
            and set(_key_ids(store, "completed_key_ids")) == selected_keys
            and int(store.get("completed_blocks", 0) or 0) == selected_blocks
            and int(store.get("completed_bytes", 0) or 0) > 0
            for published in published_events
            for store in store_events
        )
    )
    token_boundary = service.get("token_boundary", {})
    token_boundary = token_boundary if isinstance(token_boundary, dict) else {}
    prompt_tokens = int(recovery_client.get("prompt_tokens", 0) or 0)
    open_tail_tokens = prompt_tokens % block_tokens if block_tokens else 0
    config = result.get("config", {})
    config = config if isinstance(config, dict) else {}
    cpu_budget_fields = {
        "requested_gib": config.get("service_gate_cpu_pool_requested_gib"),
        "effective_gib": config.get("service_gate_cpu_pool_effective_gib"),
        "minimum_gib": config.get("service_gate_cpu_pool_minimum_gib"),
        "reference_blocks": config.get("service_gate_cpu_pool_reference_blocks"),
        "reserved_blocks": config.get("service_gate_cpu_pool_reserved_blocks"),
        "geometry_source": config.get("service_gate_cpu_pool_geometry_source"),
        "geometry_dtype": config.get("service_gate_cpu_pool_geometry_dtype"),
        "geometry_bytes_per_token": config.get(
            "service_gate_cpu_pool_geometry_bytes_per_token"
        ),
        "geometry_block_tokens": config.get(
            "service_gate_cpu_pool_geometry_block_tokens"
        ),
    }
    numeric_budget_fields = (
        "requested_gib",
        "effective_gib",
        "minimum_gib",
        "reference_blocks",
        "reserved_blocks",
        "geometry_bytes_per_token",
        "geometry_block_tokens",
    )
    integral_budget_fields = (
        "reference_blocks",
        "reserved_blocks",
        "geometry_bytes_per_token",
        "geometry_block_tokens",
    )
    cpu_budget_fields_present = (
        all(
            isinstance(cpu_budget_fields[name], (int, float))
            and not isinstance(cpu_budget_fields[name], bool)
            and math.isfinite(float(cpu_budget_fields[name]))
            for name in numeric_budget_fields
        )
        and all(
            float(cpu_budget_fields[name]).is_integer()
            and int(cpu_budget_fields[name]) > 0
            for name in integral_budget_fields
        )
        and cpu_budget_fields["geometry_source"] == "local_huggingface_config"
        and cpu_budget_fields["geometry_dtype"]
        in {"float16", "bfloat16", "float32"}
        and isinstance(config.get("lmcache_cpu_gb"), (int, float))
        and not isinstance(config.get("lmcache_cpu_gb"), bool)
        and math.isfinite(float(config.get("lmcache_cpu_gb")))
        and isinstance(config.get("context_len"), int)
        and int(config.get("context_len")) > 0
    )
    cpu_budget_contract_valid = False
    expected_selected_bytes = 0
    if cpu_budget_fields_present and block_tokens > 0:
        configured_context_tokens = max(
            int(config["context_len"]), block_tokens * 3 + 1
        )
        if configured_context_tokens % block_tokens == 0:
            configured_context_tokens -= 1
        expected_reference_blocks = configured_context_tokens // block_tokens
        expected_reserved_blocks = max(
            expected_reference_blocks + 8,
            math.ceil(expected_reference_blocks * 1.10),
        )
        expected_minimum_gib = (
            expected_reserved_blocks
            * block_tokens
            * int(cpu_budget_fields["geometry_bytes_per_token"])
            / 1024**3
        )
        requested_gib = float(cpu_budget_fields["requested_gib"])
        effective_gib = float(cpu_budget_fields["effective_gib"])
        minimum_gib = float(cpu_budget_fields["minimum_gib"])
        cpu_budget_contract_valid = bool(
            requested_gib >= 0
            and effective_gib >= requested_gib
            and effective_gib >= minimum_gib
            and int(cpu_budget_fields["reference_blocks"])
            == expected_reference_blocks
            and int(cpu_budget_fields["reserved_blocks"])
            == expected_reserved_blocks
            and int(cpu_budget_fields["geometry_block_tokens"]) == block_tokens
            and math.isclose(
                minimum_gib, expected_minimum_gib, rel_tol=1e-9, abs_tol=1e-12
            )
            and math.isclose(
                float(config["lmcache_cpu_gb"]),
                effective_gib,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        )
        expected_selected_bytes = (
            selected_blocks
            * block_tokens
            * int(cpu_budget_fields["geometry_bytes_per_token"])
        )
    selected_payload_bytes_match_geometry = bool(
        cpu_budget_contract_valid
        and expected_selected_bytes > 0
        and int(single_load.get("completed_bytes", 0) or 0)
        == expected_selected_bytes
        and any(
            str(published.get("key_id", "")) == selected_key
            and int(published.get("blocks", 0) or 0) == selected_blocks
            and int(published.get("bytes", 0) or 0) == expected_selected_bytes
            and int(store.get("completed_blocks", 0) or 0) == selected_blocks
            and int(store.get("completed_bytes", 0) or 0)
            == expected_selected_bytes
            and set(_key_ids(store, "completed_key_ids")) == selected_keys
            and int(published.get("timestamp_ns", 0) or 0) > 0
            and int(published.get("timestamp_ns", 0) or 0)
            <= int(store.get("timestamp_ns", 0) or 0)
            <= int(truncation.get("timestamp_ns", 0) or 0)
            <= int(single_load.get("timestamp_ns", 0) or 0)
            for published in published_events
            for store in store_events
        )
    )
    external_tokens = int(result.get("saver", {}).get("external_hit_tokens", 0) or 0)
    recovery_samples = [
        sample
        for sample in samples
        if (
            str(sample.get("rid", "")) == str(recovery_client.get("rid", ""))
            and str(sample.get("phase", ""))
            == str(recovery_client.get("phase", ""))
            and int(sample.get("prompt_tokens", 0) or 0)
            == int(recovery_client.get("prompt_tokens", 0) or 0)
            and int(sample.get("cached_tokens", 0) or 0)
            == int(recovery_client.get("cached_tokens", 0) or 0)
        )
    ]
    final_state = _latest_finished_state(
        events,
        {recovery_client_id},
        after_ns=completion_ns,
    )
    expected_positions = list(range(selected_blocks))
    checks = _common_service_checks(
        result,
        events,
        diagnostic_only_required=True,
    )
    checks.update(
        {
            "client_service_schema": (
                service.get("schema_version") == 2
                and service.get("kind") == "partial_prefix_client"
                and service.get("diagnostic_only") is True
            ),
            "controlled_lru_eviction_profile": (
                config.get("ablation")
                == "no_ghost_ftrl"
                and config.get("effective_policy_mode")
                == "lru"
            ),
            "partial_cpu_pool_budget_fields_present": cpu_budget_fields_present,
            "partial_cpu_pool_budget_contract_valid": cpu_budget_contract_valid,
            "client_request_identity_bound": (
                canonical_records_valid
                and len(recoveries) == 1
                and _client_identity_valid(reference)
                and _client_identity_valid(recovery_client)
            ),
            "same_boundary_outputs_exact": (
                service.get("same_boundary_exact") is True
                and _client_same_boundary(reference, recoveries)
            ),
            "primer_is_selected_complete_prefix": (
                _client_identity_valid(primer)
                and int(primer.get("prompt_tokens", 0) or 0)
                == selected_blocks * block_tokens
                and int(primer.get("prompt_token_count_exact", 0) or 0)
                == selected_blocks * block_tokens
                and int(token_boundary.get("block_tokens", 0) or 0)
                == block_tokens
                and int(token_boundary.get("primer_token_count", 0) or 0)
                == selected_blocks * block_tokens
                and bool(token_boundary.get("primer_token_ids_sha256"))
                and token_boundary.get("primer_token_ids_sha256")
                == primer.get("prompt_token_ids_sha256")
                == token_boundary.get("reference_prefix_token_ids_sha256")
                and token_boundary.get("recovery_prefix_token_ids_sha256")
                == [token_boundary.get("primer_token_ids_sha256")]
            ),
            "token_id_prompt_digests_self_consistent": all(
                int(item.get("prompt_token_count_exact", 0) or 0) > 0
                and item.get("prompt_token_ids_sha256")
                == item.get("prompt_sha256")
                for item in [primer, reference, recovery_client]
            ),
            "truncation_observed": bool(truncation),
            "truncation_event_contract": (
                truncation.get("evidence_contract") == "saver.partial-prefix.v1"
                and truncation.get("position_source") == "vllm_prefix_lookup_order"
            ),
            "truncation_reached_gpu": bool(completion),
            "one_gpu_completion_for_selected_prefix": len(completions) == 1,
            "selected_positions_contiguous_from_zero": (
                selected_blocks > 0
                and selected_positions == expected_positions
            ),
            "unique_selected_block_key_contract": selected_block_key_contract,
            "completed_positions_match_selected": (
                completed_positions == expected_positions
            ),
            "first_recomputed_block_follows_prefix": int(
                truncation.get("first_recomputed_block_position", -1)
            )
            == selected_blocks,
            "logical_block_counts_consistent": (
                requested_blocks == selected_blocks + recompute_blocks
                and recompute_blocks > 0
            ),
            "selected_keys_reached_gpu": (
                bool(selected_keys) and completed_keys == selected_keys
            ),
            "selected_key_sets_match_load_job_flight_gpu": (
                selected_block_key_contract
                and len(completed_key_ids) == selected_blocks
                and len(load_key_ids) == selected_blocks
                and len(flight_key_ids) == selected_blocks
                and completed_keys == selected_keys
                and load_keys == selected_keys
                and job_keys == selected_keys
                and flight_keys == selected_keys
            ),
            "gpu_completion_geometry_valid": (
                int(completion.get("blocks", 0) or 0) == selected_blocks
                and int(completion.get("tokens", 0) or 0)
                == selected_blocks * block_tokens
            ),
            "request_promotion_jobs_identified": bool(job_ids),
            "one_job_and_flight_completion_per_job": (
                one_terminal_event_per_job
            ),
            "one_physical_ssd_load_per_promotion_job": (
                one_physical_load_per_job
            ),
            "unique_load_job_flight_binding": unique_load_job_flight_binding,
            "load_job_flight_causality": load_job_flight_causality,
            "job_completion_geometry_valid": job_geometry_valid,
            "promotion_flight_geometry_valid": flight_geometry_valid,
            "physical_ssd_load_bound_to_request_jobs": (
                bool(load_events) and physical_keys == completed_keys
            ),
            "physical_ssd_load_geometry_valid": load_geometry_valid,
            "selected_payload_bytes_match_recorded_geometry": (
                selected_payload_bytes_match_geometry
            ),
            "one_physical_ssd_read_per_selected_key": (
                set(load_key_counts) == selected_keys
                and all(count == 1 for count in load_key_counts.values())
            ),
            "selected_key_store_load_flight_gpu_causality": (
                store_load_gpu_causality
            ),
            "request_scoped_physical_tokens_consistent": (
                block_tokens > 0
                and completed_tokens == selected_blocks * block_tokens
            ),
            "reference_and_recovery_cache_boundary_match": (
                int(reference.get("cached_tokens", 0) or 0)
                == int(recovery_client.get("cached_tokens", 0) or 0)
                == completed_tokens
            ),
            "full_blocks_and_open_tail_accounted": (
                block_tokens > 0
                and prompt_tokens // block_tokens == requested_blocks
                and open_tail_tokens > 0
            ),
            "recovery_sample_matches_client": len(recovery_samples) == 1,
            "run_external_tokens_cover_request_completion": (
                completed_tokens > 0 and external_tokens >= completed_tokens
            ),
            "final_promotion_state_at_baseline": _state_is_zero(final_state),
        }
    )
    return _judgement(
        checks=checks,
        scope=scope,
        evidence={
            "request_id": manager_request_id,
            "client_request_id": recovery_client_id,
            "selected_blocks": selected_blocks,
            "recompute_tail_blocks": recompute_blocks,
            "requested_logical_blocks": requested_blocks,
            "block_tokens": block_tokens or None,
            "selected_logical_positions": selected_positions,
            "completed_logical_positions": completed_positions,
            "first_recomputed_block_position": truncation.get(
                "first_recomputed_block_position"
            ),
            "open_tail_tokens": open_tail_tokens,
            "completed_tokens": completed_tokens,
            "completed_key_ids": sorted(completed_keys),
            "selected_key_ids": sorted(selected_keys),
            "physical_load_key_ids": sorted(physical_keys),
            "physical_load_key_counts": dict(sorted(load_key_counts.items())),
            "request_promotion_job_ids": sorted(job_ids),
            "bound_job_key_ids": sorted(job_keys),
            "bound_job_key_source": job_key_source,
            "promotion_flight_job_ids": sorted(
                int(event["job_id"]) for event in flight_events
            ),
            "partial_cpu_pool": cpu_budget_fields,
            "expected_selected_payload_bytes": expected_selected_bytes or None,
            "final_state": final_state,
            "service_gate_evidence": service,
        },
    )


def _evaluate_shared_flight(
    result: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, Any]:
    scope = "overlapping shared promotion flight"
    service = _service_gate_client_facts(result, "shared_flight")
    if not service:
        return _unsupported(
            scope,
            "artifact lacks same-boundary concurrent client request evidence",
        )
    reference, recovery, _records, _primer, canonical_records_valid = (
        _client_records(service)
    )
    recovery_ids = {
        str(item.get("request_id", ""))
        for item in recovery
        if str(item.get("request_id", ""))
    }
    joins = [
        event
        for event in events
        if event.get("event") == "promotion_waiter_joined"
        and event.get("job_id") is not None
        and any(
            _request_id_matches(event.get("request_id"), request_id)
            for request_id in recovery_ids
        )
    ]
    successful_flight_events_by_job: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        if (
            event.get("event") == "promotion_flight_completed"
            and event.get("success") is True
            and event.get("job_id") is not None
        ):
            successful_flight_events_by_job.setdefault(
                int(event["job_id"]), []
            ).append(event)
    qualified_flight_events_by_job = {
        job_id: [
            event
            for event in job_events
            if int(event.get("consumer_count", 0) or 0) >= 2
        ]
        for job_id, job_events in successful_flight_events_by_job.items()
    }
    flights = {
        job_id: job_events[0]
        for job_id, job_events in qualified_flight_events_by_job.items()
        if job_events
    }
    candidate_ids = {int(event["job_id"]) for event in joins} & set(flights)
    shared_job_ids = {
        job_id
        for job_id in candidate_ids
        if any(
            0 < int(join.get("timestamp_ns", 0) or 0)
            < int(flights[job_id].get("timestamp_ns", 0) or 0)
            for join in joins
            if int(join["job_id"]) == job_id
        )
    }
    duplicate_shared_flight_job_ids = {
        job_id
        for job_id in shared_job_ids
        if len(successful_flight_events_by_job[job_id]) != 1
    }
    shared_keys = {
        key
        for job_id in shared_job_ids
        for key in _key_ids(flights[job_id], "completed_key_ids")
    }
    flight_key_sets = {
        job_id: frozenset(
            _key_ids(flights[job_id], "completed_key_ids")
        )
        for job_id in shared_job_ids
    }
    flight_key_geometry_valid = bool(flight_key_sets) and all(
        key_set
        and int(flights[job_id].get("blocks", 0) or 0) == len(key_set)
        for job_id, key_set in flight_key_sets.items()
    )
    consumer_manager_ids = {
        str(request_id)
        for job_id in shared_job_ids
        for request_id in flights[job_id].get("consumer_request_ids", [])
    }
    consumer_ids_match = bool(consumer_manager_ids) and (
        len(consumer_manager_ids) == len(recovery_ids)
        and all(
            sum(
                _request_id_matches(manager_id, client_id)
                for manager_id in consumer_manager_ids
            )
            == 1
            for client_id in recovery_ids
        )
        and all(
            sum(
                _request_id_matches(manager_id, client_id)
                for client_id in recovery_ids
            )
            == 1
            for manager_id in consumer_manager_ids
        )
    )
    flight_consumer_lists_valid = all(
        (
            isinstance(flights[job_id].get("consumer_request_ids"), list)
            and len(flights[job_id].get("consumer_request_ids", []))
            == int(flights[job_id].get("consumer_count", 0) or 0)
            == len(recovery_ids)
            and len(set(flights[job_id].get("consumer_request_ids", [])))
            == len(recovery_ids)
            and {
                client_id
                for manager_id in flights[job_id].get(
                    "consumer_request_ids", []
                )
                for client_id in recovery_ids
                if _request_id_matches(manager_id, client_id)
            }
            == recovery_ids
        )
        for job_id in shared_job_ids
    )
    physical_counts: dict[str, int] = {}
    load_events: list[dict[str, Any]] = []
    for event in events:
        if (
            event.get("event") != "ssd_load_complete"
            or event.get("success") is not True
            or event.get("job_id") is None
            or int(event["job_id"]) not in shared_job_ids
        ):
            continue
        load_events.append(event)
        for key in _key_ids(event, "completed_key_ids"):
            physical_counts[key] = physical_counts.get(key, 0) + 1
    load_events_by_job = {
        job_id: [
            event
            for event in load_events
            if int(event["job_id"]) == job_id
        ]
        for job_id in shared_job_ids
    }
    load_matches_flight_per_job = bool(load_events_by_job) and all(
        len(job_loads) == 1
        and frozenset(_key_ids(job_loads[0], "completed_key_ids"))
        == flight_key_sets[job_id]
        and int(job_loads[0].get("completed_blocks", 0) or 0)
        == len(flight_key_sets[job_id])
        and int(job_loads[0].get("completed_bytes", 0) or 0) > 0
        for job_id, job_loads in load_events_by_job.items()
    )
    causal_load = bool(load_events) and all(
        0 < int(event.get("timestamp_ns", 0) or 0)
        <= int(flights[int(event["job_id"])].get("timestamp_ns", 0) or 0)
        for event in load_events
    )
    last_flight_ns = max(
        (
            int(flights[job_id].get("timestamp_ns", 0) or 0)
            for job_id in shared_job_ids
        ),
        default=0,
    )
    gpu_events = [
        event
        for event in events
        if event.get("event") == "promotion_gpu_load_completed"
        and event.get("success") is True
        and int(event.get("timestamp_ns", 0) or 0) >= last_flight_ns > 0
        and any(
            _request_id_matches(event.get("request_id"), request_id)
            for request_id in recovery_ids
        )
    ]
    gpu_by_client = {
        client_id: [
            event
            for event in gpu_events
            if _request_id_matches(event.get("request_id"), client_id)
        ]
        for client_id in recovery_ids
    }
    gpu_observed_ids = {
        client_id
        for client_id, request_events in gpu_by_client.items()
        if request_events
    }
    gpu_completed_ids = {
        client_id
        for client_id, request_events in gpu_by_client.items()
        if len(request_events) == 1
        and all(
            set(_key_ids(event, "completed_key_ids")) == shared_keys
            for event in request_events
        )
    }
    expected_gpu_tokens = int(reference.get("cached_tokens", 0) or 0)
    reported_reference_cached_tokens = int(
        service.get("reference_cached_tokens", 0) or 0
    )
    direct_gpu_tokens = sum(
        int(event.get("tokens", 0) or 0)
        for client_id in gpu_completed_ids
        for event in gpu_by_client[client_id]
    )
    gpu_completion_counters_valid = bool(gpu_completed_ids) and all(
        int(event.get("blocks", 0) or 0) == len(shared_keys)
        and int(event.get("tokens", 0) or 0) == expected_gpu_tokens > 0
        for client_id in gpu_completed_ids
        for event in gpu_by_client[client_id]
    )
    external_tokens_cover_direct_gpu = int(
        result.get("saver", {}).get("external_hit_tokens", 0) or 0
    ) >= direct_gpu_tokens > 0
    job_completion_events = [
        event
        for event in events
        if event.get("event") == "promotion_job_completed"
        and event.get("success") is True
        and event.get("job_id") is not None
        and int(event["job_id"]) in shared_job_ids
    ]
    expected_job_consumer_pairs = {
        (job_id, client_id)
        for job_id in shared_job_ids
        for client_id in recovery_ids
    }
    job_completed_pairs = {
        (int(event["job_id"]), client_id)
        for event in job_completion_events
        for client_id in recovery_ids
        if _request_id_matches(event.get("request_id"), client_id)
    }
    job_completion_matrix_valid = (
        bool(expected_job_consumer_pairs)
        and job_completed_pairs == expected_job_consumer_pairs
        and len(job_completion_events) == len(expected_job_consumer_pairs)
        and all(
            sum(
                _request_id_matches(event.get("request_id"), client_id)
                for client_id in recovery_ids
            )
            == 1
            and int(event.get("blocks", 0) or 0)
            == len(flight_key_sets[int(event["job_id"])])
            for event in job_completion_events
        )
    )
    job_completion_causal = bool(job_completion_events) and all(
        any(
            int(load.get("job_id")) == int(event.get("job_id"))
            and int(load.get("timestamp_ns", 0) or 0)
            <= int(event.get("timestamp_ns", 0) or 0)
            <= int(flights[int(event["job_id"])].get("timestamp_ns", 0) or 0)
            for load in load_events
        )
        for event in job_completion_events
    )
    last_gpu_ns = max(
        (int(event.get("timestamp_ns", 0) or 0) for event in gpu_events),
        default=0,
    )
    gpu_resident_reuse_ids = recovery_ids - gpu_observed_ids
    finished_after_gpu_ids = {
        client_id
        for client_id in recovery_ids
        if any(
            event.get("event") == "promotion_state_snapshot"
            and event.get("trigger") == "request_finished"
            and _request_id_matches(event.get("request_id"), client_id)
            and int(event.get("timestamp_ns", 0) or 0) >= last_gpu_ns > 0
            for event in events
        )
    }
    final_state = _latest_finished_state(
        events,
        recovery_ids,
        after_ns=last_gpu_ns,
    )
    invalid_competition = [
        event
        for event in events
        if event.get("event")
        in {
            "promotion_fallback",
            "promotion_submit_failed",
            "promotion_late_completion_dropped",
        }
        and any(
            _request_id_matches(event.get("request_id"), request_id)
            for request_id in recovery_ids
        )
    ]
    checks = _common_service_checks(
        result,
        events,
        diagnostic_only_required=True,
    )
    checks.update(
        {
            "client_service_schema": (
                service.get("schema_version") == 2
                and service.get("kind") == "shared_flight_client"
                and service.get("diagnostic_only") is True
            ),
            "client_request_identity_bound": (
                canonical_records_valid
                and len(recovery) >= 2
                and len(recovery_ids) == len(recovery)
                and _client_identity_valid(reference)
                and all(_client_identity_valid(item) for item in recovery)
            ),
            "same_boundary_outputs_exact": (
                service.get("same_boundary_exact") is True
                and _client_same_boundary(reference, recovery)
            ),
            "reference_cached_tokens_match_canonical_ledger": (
                expected_gpu_tokens > 0
                and reported_reference_cached_tokens == expected_gpu_tokens
            ),
            "overlapping_requests>=2": int(
                service.get("concurrent_request_count", 0) or 0
            )
            == len(recovery)
            >= 2,
            "waiter_joined_existing_flight": bool(shared_job_ids),
            "waiter_join_precedes_flight_completion": bool(shared_job_ids),
            "one_successful_flight_completion_per_job": (
                not duplicate_shared_flight_job_ids
            ),
            "flight_consumers_match_client_requests": consumer_ids_match,
            "flight_consumer_lists_well_formed": flight_consumer_lists_valid,
            "request_job_completion_matrix": job_completion_matrix_valid,
            "request_job_completion_causality": job_completion_causal,
            "shared_physical_keys_identified": bool(shared_keys),
            "flight_key_geometry_valid": flight_key_geometry_valid,
            "load_matches_flight_per_job": load_matches_flight_per_job,
            "one_physical_read_per_shared_key": (
                set(physical_counts) == shared_keys
                and all(count == 1 for count in physical_counts.values())
            ),
            "physical_ssd_load_precedes_flight_completion": causal_load,
            "shared_keys_restored_to_gpu_after_flight": (
                bool(gpu_completed_ids)
                and gpu_completed_ids <= recovery_ids
            ),
            "all_observed_gpu_completions_cover_exact_shared_keys_once": (
                gpu_observed_ids == gpu_completed_ids
            ),
            "gpu_completion_counters_match_cache_boundary": (
                gpu_completion_counters_valid
            ),
            "external_tokens_cover_direct_gpu_restores": (
                external_tokens_cover_direct_gpu
            ),
            "gpu_resident_reuse_consumers_finished_after_restore": (
                gpu_resident_reuse_ids <= finished_after_gpu_ids
            ),
            "competition_or_cancel_outcomes_valid": not invalid_competition,
            "final_promotion_state_at_baseline": _state_is_zero(final_state),
        }
    )
    return _judgement(
        checks=checks,
        scope=scope,
        evidence={
            "shared_job_ids": sorted(shared_job_ids),
            "shared_key_ids": sorted(shared_keys),
            "physical_key_read_counts": dict(sorted(physical_counts.items())),
            "flight_key_ids_by_job": {
                str(job_id): sorted(key_set)
                for job_id, key_set in sorted(flight_key_sets.items())
            },
            "load_key_ids_by_job": {
                str(job_id): [
                    sorted(_key_ids(event, "completed_key_ids"))
                    for event in job_loads
                ]
                for job_id, job_loads in sorted(load_events_by_job.items())
            },
            "candidate_job_ids": sorted(candidate_ids),
            "duplicate_shared_flight_job_ids": sorted(
                duplicate_shared_flight_job_ids
            ),
            "consumer_request_ids": sorted(recovery_ids),
            "consumer_manager_request_ids": sorted(consumer_manager_ids),
            "direct_external_gpu_consumer_ids": sorted(gpu_completed_ids),
            "gpu_event_consumer_ids": sorted(gpu_observed_ids),
            "gpu_resident_reuse_consumer_ids": sorted(gpu_resident_reuse_ids),
            "finished_after_gpu_request_ids": sorted(finished_after_gpu_ids),
            "expected_gpu_tokens_per_direct_consumer": (
                expected_gpu_tokens or None
            ),
            "reported_reference_cached_tokens": (
                reported_reference_cached_tokens or None
            ),
            "direct_gpu_tokens": direct_gpu_tokens,
            "expected_job_consumer_pairs": [
                [job_id, client_id]
                for job_id, client_id in sorted(expected_job_consumer_pairs)
            ],
            "job_completed_pairs": [
                [job_id, client_id]
                for job_id, client_id in sorted(job_completed_pairs)
            ],
            "final_state_request_id": final_state.get("request_id"),
            "final_state": final_state,
            "invalid_competition_events": [
                event.get("event") for event in invalid_competition
            ],
            "reuse_path_boundary": (
                "direct_external_gpu consumers have physical SAVER GPU-load "
                "evidence; gpu_resident_reuse consumers are not counted as "
                "additional external transfers or physical hits"
            ),
            "service_gate_evidence": service,
        },
    )


def _evaluate_connectivity_report(report: dict[str, Any]) -> dict[str, Any]:
    connectivity = report.get("connectivity", {})
    evidence = connectivity.get("evidence", {})
    checks = {
        "connectivity_schema": report.get("schema_version")
        == "saver.trace-connectivity.v1",
        "one_point": int(connectivity.get("point_count", 0) or 0) == 1,
        "no_search": connectivity.get("search_performed") is False,
        "no_cross_mode_comparison": (
            connectivity.get("cross_mode_comparison_performed") is False
        ),
        "original_offsets": connectivity.get("arrival_offsets_rescaled") is False,
        "strict_evidence_passed": evidence.get("passed") is True,
        "performance_claim_disabled": (
            connectivity.get("performance_claim_eligible") is False
            and evidence.get("performance_claim_eligible") is False
        ),
        "actual_reuse_tier_recorded": bool(connectivity.get("actual_reuse_tier")),
    }
    return _judgement(
        checks=checks,
        scope="locked v2 low-pressure trace connectivity",
        evidence={
            "actual_reuse_tier": connectivity.get("actual_reuse_tier"),
            "offered_rps": connectivity.get("offered_rps"),
            "connectivity_evidence": evidence,
        },
    )


def _base_saver_command(
    args: argparse.Namespace,
    output_dir: Path,
    ssd_root: Path,
    *,
    workload: str = "tier_stress",
) -> list[str]:
    command = [
        sys.executable,
        str(REPO / "src/runtime/saver_bench.py"),
        "--connector-mode",
        "saver-offload",
        "--workload",
        workload,
        "--model",
        args.model,
        "--context-len",
        str(args.context_len),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--output-len",
        str(args.output_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--lmcache-cpu-gb",
        str(args.cpu_gb),
        "--saver-ssd-gb",
        str(args.ssd_gb),
        "--saver-ssd-root",
        str(ssd_root),
        "--saver-backing-mode",
        "eager",
        "--saver-store-admission-mode",
        "all",
        "--metrics-mode",
        "diagnostic",
        "--mlt-mode",
        "off",
        "--promotion-max-owners",
        str(args.promotion_max_owners),
        "--promotion-reserve-ratio",
        "1.0",
        "--seed",
        str(args.seed),
        "--port",
        str(args.port_base),
        "--output-dir",
        str(output_dir),
        "--require-offload-roundtrip",
    ]
    if args.model_path:
        command.extend(["--model-path", args.model_path])
    if args.served_model_name:
        command.extend(["--served-model-name", args.served_model_name])
    if args.workload_gpu_blocks is not None:
        command.extend(["--workload-gpu-blocks", str(args.workload_gpu_blocks)])
    if args.wsl:
        command.append("--wsl")
    return command


def _fault_command(
    args: argparse.Namespace, case: str, output_dir: Path, ssd_root: Path
) -> list[str]:
    workload = (
        "load_cancel_recovery" if case == "load-cancel" else "tier_stress"
    )
    command = _base_saver_command(
        args, output_dir, ssd_root, workload=workload
    )
    command.extend(["--saver-ssd-fault-mode", str(FAULT_CASES[case]["hook"])])
    return command


def _partial_prefix_command(
    args: argparse.Namespace, output_dir: Path, ssd_root: Path
) -> list[str]:
    command = _base_saver_command(
        args,
        output_dir,
        ssd_root,
        workload="partial_prefix",
    )
    index = command.index("--promotion-reserve-ratio") + 1
    command[index] = str(args.partial_reserve_ratio)
    command.extend(
        [
            "--ablation",
            "no_ghost_ftrl",
            "--service-gate-evidence",
            "--service-gate-block-tokens",
            "16",
        ]
    )
    return command


def _shared_flight_command(
    args: argparse.Namespace,
    output_dir: Path,
    ssd_root: Path,
) -> list[str]:
    command = _base_saver_command(
        args,
        output_dir,
        ssd_root,
        workload="shared_flight",
    )
    command.extend(
        [
            "--service-gate-evidence",
            "--service-gate-block-tokens",
            "16",
        ]
    )
    return command


def _trace_shape(trace_path: Path) -> dict[str, Any]:
    requests, manifest = load_trace(trace_path)
    if not requests:
        raise RuntimeError("connectivity trace is empty")
    context_lens = {int(request["prompt_tokens"]) for request in requests}
    output_lens = {int(request["output_tokens"]) for request in requests}
    if len(context_lens) != 1 or len(output_lens) != 1:
        raise RuntimeError("connectivity trace must have uniform prompt/output lengths")
    return {
        "requests": requests,
        "manifest": manifest,
        "context_len": next(iter(context_lens)),
        "suffix_len": min(int(request["suffix_tokens"]) for request in requests),
        "output_len": next(iter(output_lens)),
    }


def _connectivity_command(
    args: argparse.Namespace, trace_path: Path, output_root: Path
) -> list[str]:
    shape = _trace_shape(trace_path)
    command = [
        sys.executable,
        str(REPO / "experiments/run_competition_metrics.py"),
        "--connectivity-only",
        "--phase",
        "throughput",
        "--model",
        args.model,
        "--model-path",
        args.model_path or args.model,
        "--served-model-name",
        args.served_model_name or Path(args.model).name,
        "--output-root",
        str(output_root),
        "--modes",
        "saver-offload",
        "--trace-path",
        str(trace_path),
        "--workload-scenario",
        "mixed",
        "--context-len",
        str(shape["context_len"]),
        "--suffix-len",
        str(shape["suffix_len"]),
        "--output-len",
        str(shape["output_len"]),
        "--max-model-len",
        str(max(args.max_model_len, shape["context_len"] + shape["output_len"] + 256)),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-concurrency",
        str(args.max_concurrency),
        "--cpu-gb",
        str(args.cpu_gb),
        "--ssd-gb",
        str(args.ssd_gb),
        "--mlt-mode",
        "off",
        "--port-base",
        str(args.port_base),
        "--point-timeout-s",
        str(args.point_timeout_s),
        "--resource-sample-interval-s",
        str(args.resource_sample_interval_s),
        "--max-dispatch-lag-ms",
        str(args.max_dispatch_lag_ms),
        "--seed",
        str(args.seed),
    ]
    if args.wsl:
        command.append("--wsl")
    return command


def _run_command(
    command: list[str], gate_dir: Path, *, hash_seed: str
) -> subprocess.CompletedProcess[str]:
    _atomic_json(gate_dir / "orchestrator_command.json", {"argv": command})
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
    env["SAVER_LOAD_VERIFY"] = "1"
    process = subprocess.run(
        command,
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    (gate_dir / "runner.stdout.log").write_text(process.stdout, encoding="utf-8")
    (gate_dir / "runner.stderr.log").write_text(process.stderr, encoding="utf-8")
    return process


def _execute_fault_case(args: argparse.Namespace, case: str, gate_dir: Path) -> dict[str, Any]:
    contract = FAULT_CASES[case]
    if not contract["execution_supported"]:
        return _unsupported(
            "expected SSD fault fail-open correctness",
            str(contract["unavailable_reason"]),
            case=case,
            hook=None,
        )
    artifacts = gate_dir / "artifacts"
    command = _fault_command(args, case, artifacts, gate_dir / "ssd")
    process = _run_command(command, gate_dir, hash_seed=args.hash_seed)
    result_path = artifacts / "single_result.json"
    if not result_path.is_file():
        return {
            "status": "failed",
            "passed": False,
            "scope": "expected SSD fault fail-open correctness",
            "case": case,
            "reason": (
                f"saver_bench exited {process.returncode} without a result artifact"
            ),
            "command": command,
            "performance_claim_eligible": False,
        }
    result = _read_json(result_path)
    judged = _evaluate_expected_fault(
        case,
        result,
        _load_events(artifacts),
        _aggregate_metrics(artifacts, str(result.get("config", {}).get("run_id", ""))),
    )
    judged["command"] = command
    judged["runner_exit_code"] = process.returncode
    judged["runner_nonzero_expected"] = process.returncode != 0
    judged["checks"]["runner_rejected_expected_fault"] = process.returncode != 0
    if process.returncode == 0:
        judged["status"] = "failed"
        judged["passed"] = False
        judged["failed_checks"].append("runner_rejected_expected_fault")
    return judged


def _execute_partial_prefix(args: argparse.Namespace, gate_dir: Path) -> dict[str, Any]:
    artifacts = gate_dir / "artifacts"
    command = _partial_prefix_command(args, artifacts, gate_dir / "ssd")
    process = _run_command(command, gate_dir, hash_seed=args.hash_seed)
    if process.returncode != 0:
        return {
            "status": "failed",
            "passed": False,
            "scope": "largest continuous complete prefix plus recomputed tail",
            "reason": f"saver_bench exited {process.returncode}",
            "command": command,
            "performance_claim_eligible": False,
        }
    result = _read_json(artifacts / "single_result.json")
    judged = _evaluate_partial_prefix(
        result, _load_events(artifacts), _load_samples(artifacts)
    )
    judged["command"] = command
    return judged


def _execute_shared_flight(
    args: argparse.Namespace,
    gate_dir: Path,
) -> dict[str, Any]:
    artifacts = gate_dir / "artifacts"
    command = _shared_flight_command(args, artifacts, gate_dir / "ssd")
    process = _run_command(command, gate_dir, hash_seed=args.hash_seed)
    if process.returncode != 0:
        return {
            "status": "failed",
            "passed": False,
            "scope": "overlapping shared promotion flight",
            "reason": f"saver_bench exited {process.returncode}",
            "command": command,
            "performance_claim_eligible": False,
        }
    result = _read_json(artifacts / "single_result.json")
    judged = _evaluate_shared_flight(result, _load_events(artifacts))
    judged["command"] = command
    return judged


def _execute_connectivity(args: argparse.Namespace, gate_dir: Path) -> dict[str, Any]:
    if args.trace_path is None:
        return _unsupported(
            "locked v2 low-pressure trace connectivity",
            "no reviewed, pre-materialized --trace-path was supplied",
        )
    output_root = gate_dir / "artifacts"
    command = _connectivity_command(args, args.trace_path.resolve(), output_root)
    process = _run_command(command, gate_dir, hash_seed=args.hash_seed)
    if process.returncode != 0:
        return {
            "status": "failed",
            "passed": False,
            "scope": "locked v2 low-pressure trace connectivity",
            "reason": f"run_competition_metrics exited {process.returncode}",
            "command": command,
            "performance_claim_eligible": False,
        }
    judged = _evaluate_connectivity_report(
        _read_json(output_root / "competition_metrics.json")
    )
    judged["command"] = command
    return judged


def _parse_csv(raw: str, allowed: set[str], label: str) -> list[str]:
    values = list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))
    invalid = sorted(set(values) - allowed)
    if invalid or not values:
        raise ValueError(f"invalid {label}: {invalid or values}")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--served-model-name")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--trace-path", type=Path)
    parser.add_argument("--gates", default=",".join(GATES))
    parser.add_argument(
        "--fault-cases",
        default=",".join(FAULT_CASES),
        help="comma-separated expected fault cases",
    )
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4608)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--output-len", type=int, default=4)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--cpu-gb", type=float, default=0.25)
    parser.add_argument("--ssd-gb", type=float, default=4.0)
    parser.add_argument("--workload-gpu-blocks", type=int)
    parser.add_argument("--promotion-max-owners", type=int, default=2)
    parser.add_argument(
        "--partial-reserve-ratio",
        type=float,
        default=1e-9,
        help=(
            "CPU promotion reserve ratio for the one-block partial-prefix gate; "
            "the default deliberately resolves to the manager minimum of one block"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-seed", default="0")
    parser.add_argument("--port-base", type=int, default=18910)
    parser.add_argument("--point-timeout-s", type=int, default=1800)
    parser.add_argument("--resource-sample-interval-s", type=float, default=0.5)
    parser.add_argument("--max-dispatch-lag-ms", type=float, default=250.0)
    parser.add_argument("--wsl", action="store_true")
    return parser.parse_args()


def _run(args: argparse.Namespace) -> dict[str, Any]:
    requested_gates = _parse_csv(args.gates, set(GATES), "gates")
    selected_gates = [gate for gate in GATES if gate in requested_gates]
    fault_cases = _parse_csv(args.fault_cases, set(FAULT_CASES), "fault cases")
    if not 0 < args.partial_reserve_ratio <= 1:
        raise ValueError("--partial-reserve-ratio must be in (0, 1]")
    results: dict[str, Any] = {}
    for index, gate in enumerate(selected_gates):
        gate_dir = args.output_root / f"{index + 1:02d}-{gate}"
        gate_dir.mkdir(parents=True, exist_ok=False)
        try:
            if gate == "trace-connectivity":
                blockers = {
                    name: result.get("status")
                    for name, result in results.items()
                    if result.get("status") != "passed"
                }
                if blockers:
                    results[gate] = {
                        "status": "blocked",
                        "passed": False,
                        "scope": "locked v2 low-pressure trace connectivity",
                        "reason": "selected prerequisite gates did not pass",
                        "blocking_gates": blockers,
                        "performance_claim_eligible": False,
                    }
                    _atomic_json(
                        args.output_root / "native_data_gates.progress.json",
                        results,
                    )
                    continue
            if gate == "expected-ssd-fault":
                cases: dict[str, Any] = {}
                for case_index, case in enumerate(fault_cases):
                    case_dir = gate_dir / f"{case_index + 1:02d}-{case}"
                    case_dir.mkdir(parents=True, exist_ok=False)
                    cases[case] = _execute_fault_case(args, case, case_dir)
                statuses = {case_result["status"] for case_result in cases.values()}
                results[gate] = {
                    "status": (
                        "failed" if "failed" in statuses
                        else "unsupported" if statuses == {"unsupported"}
                        else "incomplete" if "unsupported" in statuses
                        else "passed"
                    ),
                    "passed": statuses == {"passed"},
                    "cases": cases,
                    "capabilities": {
                        name: {
                            "hook": contract.get("hook"),
                            "execution_supported": contract["execution_supported"],
                            "unavailable_reason": contract.get("unavailable_reason", ""),
                        }
                        for name, contract in FAULT_CASES.items()
                    },
                    "performance_claim_eligible": False,
                }
            elif gate == "partial-prefix":
                results[gate] = _execute_partial_prefix(args, gate_dir)
            elif gate == "shared-flight":
                results[gate] = _execute_shared_flight(args, gate_dir)
            else:
                results[gate] = _execute_connectivity(args, gate_dir)
        except Exception as exc:
            results[gate] = {
                "status": "failed",
                "passed": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "performance_claim_eligible": False,
            }
        _atomic_json(args.output_root / "native_data_gates.progress.json", results)
    statuses = {result["status"] for result in results.values()}
    overall = (
        "failed" if "failed" in statuses
        else "incomplete" if statuses - {"passed"}
        else "passed"
    )
    return {
        "schema_version": "saver.native-data-gates.v1",
        "status": overall,
        "passed": overall == "passed",
        "selected_gates": selected_gates,
        "results": results,
        "evidence_boundary": (
            "service-level native qualification only; no result is a throughput, "
            "capacity, MLT-benefit, or competition claim"
        ),
    }


def main() -> None:
    args = _parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    _require_empty(args.output_root)
    report = _run(args)
    _atomic_json(args.output_root / "native_data_gates.json", report)
    manifest = _write_sha256_manifest(args.output_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest}")
    if report["status"] == "failed":
        raise SystemExit(1)
    if report["status"] == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
