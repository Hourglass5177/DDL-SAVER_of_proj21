"""Pure expected-SSD-fault contracts and evidence judgement."""

from __future__ import annotations

from typing import Any

from experiments.native_gates.common import (
    _causal_three_tier_roundtrip_keys,
    _common_service_checks,
    _key_ids,
    _judgement,
    _post_fault_load_to_gpu_key_sets,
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
        "hook": "short_write_after_partial",
        "direction": "store",
        "failure_code": "short_write",
        "execution_supported": True,
        "requires_resource_skipped": False,
        "expected_runner_nonzero": True,
        "description": "one-shot terminal short write after a positive partial write",
    },
    "queue-saturation": {
        "hook": "queue_saturation",
        "direction": "store",
        "failure_code": "write_backpressure",
        "execution_supported": True,
        "requires_resource_skipped": True,
        "expected_runner_nonzero": False,
        "expected_gate_failure": None,
        "description": "deterministic SSD write-queue saturation",
        "limitation": (
            "resource-skipped backing is a successful fail-open parent outcome, "
            "not a physical SSD store failure"
        ),
    },
    "crash-reconciliation": {
        "hook": None,
        "execution_supported": False,
        "description": "crash between SSD transaction phases followed by restart",
        "unavailable_reason": "no runner-owned crash-phase hook is exposed",
    },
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
    aggregate_supplied = aggregate is not None
    aggregate = aggregate or {}
    aggregated_failure_count = int(
        aggregate.get("event_failure_codes", {})
        .get(event_name, {})
        .get(failure_code, 0 if aggregate_supplied else len(fault_events))
        or 0
    )
    aggregated_resource_skips = int(
        aggregate.get("resource_skipped_key_counts", {}).get(
            event_name, len(resource_skipped_keys)
        )
        or 0
    )
    functional_gate = result.get("functional_evidence_gate", {})
    expected_gate_failure = contract.get(
        "expected_gate_failure",
        "ssd_store_failures=0" if direction == "store" else "ssd_load_failures=0",
    )
    functional_predicates = functional_gate.get("predicates", {})
    failed_functional_predicates = set(
        str(value) for value in functional_gate.get("failed_predicates", [])
    )
    if expected_gate_failure is None:
        ordinary_gate_matches_contract = (
            functional_gate.get("passed") is True
            and not failed_functional_predicates
            and functional_predicates
            and all(value is True for value in functional_predicates.values())
        )
    else:
        ordinary_gate_matches_contract = (
            functional_gate.get("passed") is False
            and functional_predicates.get(expected_gate_failure) is False
            and failed_functional_predicates == {expected_gate_failure}
            and all(
                value is True
                for name, value in functional_predicates.items()
                if name != expected_gate_failure
            )
        )
    checks = _common_service_checks(result, events)
    checks.update(
        {
            "expected_fault_observed": bool(fault_events),
            "one_shot_fault_event": len(fault_events) == 1,
            "aggregated_failure_code_observed": (
                aggregated_failure_count > 0
                if expected_gate_failure is not None
                else aggregated_resource_skips > 0
            ),
            "ordinary_roundtrip_gate_was_requested": (
                functional_gate.get("requested") == "offload-roundtrip"
            ),
            "ordinary_gate_matches_expected_fault_semantics": (
                ordinary_gate_matches_contract
            ),
            # Preserve the historical check name for existing failure cases.
            "ordinary_gate_failed_only_expected_fault_predicate": (
                ordinary_gate_matches_contract
                if expected_gate_failure is not None
                else True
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
