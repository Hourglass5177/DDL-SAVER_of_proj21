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
import os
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
        if stage is None or event.get("success") is not True:
            continue
        timestamp_ns = int(event.get("timestamp_ns", 0) or 0)
        if timestamp_ns <= 0:
            continue
        for key in _key_ids(event, "completed_key_ids"):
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


def _common_service_checks(
    result: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, bool]:
    config = result.get("config", {})
    run_id = str(config.get("run_id", ""))
    metrics_run_id = str(config.get("metrics_run_id", ""))
    event_run_ids = {
        str(event.get("run_id")) for event in events if event.get("run_id")
    }
    return {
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
        _causal_three_tier_roundtrip_keys(events) - failed_keys
    )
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
            "fault_keys_not_reported_physical_store": (
                direction != "store" or not invalid_publications
            ),
            "fault_keys_not_reported_external_hit_before_retry": (
                not invalid_external_hits
            ),
            "unaffected_same_run_three_tier_roundtrip": bool(
                unaffected_roundtrip_keys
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
            "ordinary_roundtrip_gate_exit_semantics": (
                "the public gate is deliberately requested and must reject the "
                "expected SSD failure predicate; every other physical predicate "
                "must pass and this evaluator additionally binds failed/unaffected keys"
            ),
            "limitation": contract.get("limitation", ""),
        },
    )


def _evaluate_partial_prefix(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    truncations = [
        event
        for event in events
        if event.get("event") == "promotion_prefix_truncated"
        and event.get("success") is True
        and int(event.get("selected_blocks", 0) or 0) > 0
        and int(event.get("recompute_tail_blocks", 0) or 0) > 0
    ]
    matched: tuple[dict[str, Any], dict[str, Any]] | None = None
    for truncation in reversed(truncations):
        request_id = str(truncation.get("request_id", ""))
        completions = [
            event
            for event in events
            if event.get("event") == "promotion_gpu_load_completed"
            and event.get("success") is True
            and str(event.get("request_id", "")) == request_id
            and int(event.get("timestamp_ns", 0) or 0)
            >= int(truncation.get("timestamp_ns", 0) or 0)
        ]
        if completions:
            matched = (truncation, completions[-1])
            break
    recovery_samples = [sample for sample in samples if sample.get("phase") == "recovery"]
    truncation, completion = matched if matched else ({}, {})
    request_id = str(truncation.get("request_id", ""))
    recovery = recovery_samples[-1] if recovery_samples else {}
    selected_blocks = int(truncation.get("selected_blocks", 0) or 0)
    tail_blocks = int(truncation.get("recompute_tail_blocks", 0) or 0)
    completed_blocks = int(completion.get("blocks", 0) or 0)
    completed_tokens = int(completion.get("tokens", 0) or 0)
    completed_keys = set(_key_ids(completion, "completed_key_ids")) if completion else set()
    block_tokens = (
        completed_tokens // completed_blocks
        if completed_blocks > 0 and completed_tokens % completed_blocks == 0
        else 0
    )
    recovery_cached = int(recovery.get("cached_tokens", 0) or 0)
    recovery_prompt = int(recovery.get("prompt_tokens", 0) or 0)
    external_tokens = int(result.get("saver", {}).get("external_hit_tokens", 0) or 0)
    reference_cached = int(
        result.get("validation", {}).get("reference_cached_tokens", 0) or 0
    )
    request_job_events = [
        event
        for event in events
        if event.get("event") == "promotion_job_completed"
        and event.get("success") is True
        and str(event.get("request_id", "")) == request_id
        and event.get("job_id") is not None
    ]
    request_job_ids = {
        int(event.get("job_id")) for event in request_job_events
    }
    successful_load_events = [
        event
        for event in events
        if event.get("event") == "ssd_load_complete"
        and event.get("success") is True
        and int(event.get("completed_blocks", 0) or 0) > 0
        and event.get("job_id") is not None
        and int(event.get("job_id")) in request_job_ids
    ]
    physical_load_keys = {
        key
        for event in successful_load_events
        for key in _key_ids(event, "completed_key_ids")
    }
    completion_timestamp_ns = int(completion.get("timestamp_ns", 0) or 0)
    physical_load_precedes_gpu = bool(successful_load_events) and all(
        any(
            int(job_event.get("job_id")) == int(load_event.get("job_id"))
            and 0 < int(load_event.get("timestamp_ns", 0) or 0)
            <= int(job_event.get("timestamp_ns", 0) or 0)
            <= completion_timestamp_ns
            for job_event in request_job_events
        )
        for load_event in successful_load_events
    )
    accounted_full_tokens = (selected_blocks + tail_blocks) * block_tokens
    observable_checks = _common_service_checks(result, events)
    observable_checks.update(
        {
            "truncation_observed": bool(truncations),
            "truncation_reached_gpu": matched is not None,
            "recovery_sample_present": bool(recovery_samples),
            "block_geometry_integral": block_tokens > 0,
            "selected_blocks_match_gpu_completion": (
                selected_blocks > 0 and selected_blocks == completed_blocks
            ),
            "completed_key_count_matches_blocks": (
                bool(completed_keys) and len(completed_keys) == completed_blocks
            ),
            "request_promotion_jobs_identified": bool(request_job_ids),
            "physical_ssd_load_bound_to_request_jobs": (
                bool(successful_load_events) and physical_load_keys == completed_keys
            ),
            "physical_ssd_load_precedes_gpu_completion": physical_load_precedes_gpu,
            "request_scoped_physical_tokens_consistent": (
                completed_tokens > 0 and selected_blocks * block_tokens == completed_tokens
            ),
            "run_external_tokens_cover_request_completion": (
                completed_tokens > 0 and external_tokens >= completed_tokens
            ),
            "gpu_reference_cached_tokens>0": reference_cached > 0,
            "request_has_recompute_tail": recovery_prompt > completed_tokens > 0,
            "full_blocks_and_open_tail_accounted": (
                block_tokens > 0
                and accounted_full_tokens <= recovery_prompt
                and recovery_prompt < accounted_full_tokens + block_tokens
            ),
        }
    )
    observable = _judgement(
        checks=observable_checks,
        scope="largest continuous complete prefix plus recomputed tail",
        evidence={
            "request_id": truncation.get("request_id"),
            "selected_blocks": selected_blocks,
            "recompute_tail_blocks": tail_blocks,
            "block_tokens": block_tokens or None,
            "completed_tokens": completed_tokens,
            "recovery_api_cached_tokens_diagnostic_only": recovery_cached,
            "reference_api_cached_tokens": reference_cached,
            "recovery_prompt_tokens": recovery_prompt,
            "external_hit_tokens": external_tokens,
            "completed_key_ids": sorted(completed_keys),
            "request_promotion_job_ids": sorted(request_job_ids),
            "physical_load_key_ids": sorted(physical_load_keys),
        },
    )
    if not observable["passed"]:
        return observable

    service = result.get("service_gate_evidence", {}).get("partial_prefix", {})
    if not isinstance(service, dict) or not service:
        return _unsupported(
            "largest continuous complete prefix plus recomputed tail",
            (
                "raw service telemetry identifies truncation and request-scoped physical "
                "completion but does not expose logical block positions; continuity from "
                "block zero and the first recomputed gap cannot be independently proven"
            ),
            observable_evidence=observable,
            required_artifact_contract="service_gate_evidence.partial_prefix",
        )

    restored_positions = [int(value) for value in service.get("restored_block_positions", [])]
    token_lcp_tokens = int(service.get("token_lcp_tokens", 0) or 0)
    strict_checks = {
        "token_lcp_matches_request": token_lcp_tokens == recovery_prompt,
        "restored_positions_contiguous_from_zero": restored_positions
        == list(range(selected_blocks)),
        "first_recomputed_block_follows_prefix": int(
            service.get("first_recomputed_block_position", -1)
        )
        == selected_blocks,
        "full_prefix_block_geometry": (
            block_tokens > 0
            and token_lcp_tokens // block_tokens == selected_blocks + tail_blocks
        ),
        "open_tail_geometry": (
            block_tokens > 0
            and int(service.get("open_tail_tokens", -1))
            == token_lcp_tokens % block_tokens
        ),
    }
    strict = _judgement(
        checks={**observable_checks, **strict_checks},
        scope="largest continuous complete prefix plus recomputed tail",
        evidence={
            **observable["evidence"],
            "service_gate_evidence": service,
        },
    )
    return strict


def _evaluate_shared_flight(
    result: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, Any]:
    service = result.get("service_gate_evidence", {}).get("shared_flight", {})
    if not isinstance(service, dict) or not service:
        return _unsupported(
            "overlapping shared promotion flight",
            "artifact lacks same-boundary concurrent-reference and final-state evidence",
        )
    joins = [
        event
        for event in events
        if event.get("event") == "promotion_waiter_joined"
        and event.get("job_id") is not None
    ]
    flight_jobs = {
        int(event.get("job_id")): event
        for event in events
        if event.get("event") == "promotion_flight_completed"
        and event.get("success") is True
        and event.get("job_id") is not None
        and int(event.get("consumer_count", 0) or 0) >= 2
    }
    joined_job_ids = {int(event.get("job_id")) for event in joins}
    candidate_job_ids = joined_job_ids & set(flight_jobs)
    shared_job_ids = {
        job_id
        for job_id in candidate_job_ids
        if int(flight_jobs[job_id].get("timestamp_ns", 0) or 0) > 0
        and any(
            0 < int(event.get("timestamp_ns", 0) or 0)
            < int(flight_jobs[job_id].get("timestamp_ns", 0) or 0)
            for event in joins
            if int(event.get("job_id")) == job_id
        )
    }
    shared_keys = {str(key) for key in service.get("shared_key_ids", [])}
    flight_keys = {
        key
        for job_id in shared_job_ids
        for key in _key_ids(flight_jobs[job_id], "completed_key_ids")
    }
    physical_key_counts: dict[str, int] = {}
    matching_load_events: list[dict[str, Any]] = []
    for event in events:
        if (
            event.get("event") != "ssd_load_complete"
            or event.get("success") is not True
            or event.get("job_id") is None
            or int(event.get("job_id")) not in shared_job_ids
        ):
            continue
        matching_load_events.append(event)
        for key in _key_ids(event, "completed_key_ids"):
            if key in shared_keys:
                physical_key_counts[key] = physical_key_counts.get(key, 0) + 1
    causal_load_order = bool(matching_load_events) and all(
        0 < int(event.get("timestamp_ns", 0) or 0)
        <= int(flight_jobs[int(event.get("job_id"))].get("timestamp_ns", 0) or 0)
        for event in matching_load_events
    )
    final_state = service.get("final_state", {})
    checks = _common_service_checks(result, events)
    checks.update(
        {
            "same_boundary_outputs_exact": service.get("same_boundary_exact") is True,
            "gpu_reference_was_resident": int(service.get("reference_cached_tokens", 0) or 0)
            > 0,
            "overlapping_requests>=2": int(service.get("concurrent_request_count", 0) or 0)
            >= 2,
            "waiter_joined_existing_flight": bool(shared_job_ids),
            "waiter_join_precedes_flight_completion": bool(shared_job_ids),
            "shared_physical_keys_identified": bool(shared_keys),
            "flight_keys_match_service_snapshot": (
                bool(flight_keys) and flight_keys == shared_keys
            ),
            "one_physical_read_per_shared_key": (
                set(physical_key_counts) == shared_keys
                and all(count == 1 for count in physical_key_counts.values())
            ),
            "physical_ssd_load_precedes_flight_completion": causal_load_order,
            "competition_or_cancel_outcomes_valid": (
                service.get("competition_or_cancel_outcomes_valid") is True
                and int(service.get("failed_competitor_external_hit_tokens", -1)) == 0
                and service.get("cpu_ready_hits_preserved") is True
            ),
            "final_promotion_state_at_baseline": all(
                int(final_state.get(field, -1)) == 0
                for field in (
                    "active_plans",
                    "key_flights",
                    "job_tokens",
                    "deferred_requests",
                    "reserved_refs",
                    "staging_blocks",
                )
            ),
        }
    )
    return _judgement(
        checks=checks,
        scope="overlapping shared promotion flight",
        evidence={
            "shared_job_ids": sorted(shared_job_ids),
            "shared_key_ids": sorted(shared_keys),
            "flight_key_ids": sorted(flight_keys),
            "physical_key_read_counts": dict(sorted(physical_key_counts.items())),
            "candidate_job_ids": sorted(candidate_job_ids),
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
    args: argparse.Namespace, output_dir: Path, ssd_root: Path
) -> list[str]:
    command = [
        sys.executable,
        str(REPO / "src/runtime/saver_bench.py"),
        "--connector-mode",
        "saver-offload",
        "--workload",
        "tier_stress",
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
    command = _base_saver_command(args, output_dir, ssd_root)
    command.extend(["--saver-ssd-fault-mode", str(FAULT_CASES[case]["hook"])])
    return command


def _partial_prefix_command(
    args: argparse.Namespace, output_dir: Path, ssd_root: Path
) -> list[str]:
    command = _base_saver_command(args, output_dir, ssd_root)
    index = command.index("--promotion-reserve-ratio") + 1
    command[index] = str(args.partial_reserve_ratio)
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


def _execute_shared_flight(args: argparse.Namespace) -> dict[str, Any]:
    if args.shared_flight_artifact is None:
        return _unsupported(
            "overlapping shared promotion flight",
            (
                "the current public service runners do not generate a concurrent "
                "same-prefix recovery with GPU-resident same-boundary references and "
                "a final promotion/staging state snapshot"
            ),
            required_artifact_contract="service_gate_evidence.shared_flight",
        )
    artifact = args.shared_flight_artifact.resolve()
    return _evaluate_shared_flight(
        _read_json(artifact / "single_result.json"), _load_events(artifact)
    )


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
    parser.add_argument("--shared-flight-artifact", type=Path)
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
    parser.add_argument("--partial-reserve-ratio", type=float, default=0.001)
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
                results[gate] = _execute_shared_flight(args)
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
