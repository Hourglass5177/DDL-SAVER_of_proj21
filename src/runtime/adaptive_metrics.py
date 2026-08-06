"""Analysis helpers for adaptive trace benchmark results."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from copy import deepcopy
from pathlib import Path
from typing import Any

from src.runtime.artifacts import load_jsonl_objects
from src.runtime.prefix_reuse_metrics import (
    PHYSICAL_PREFIX_REUSE_SCHEMA_VERSION,
    build_physical_prefix_reuse,
)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _latency_summary_ms(values_s: list[float]) -> dict[str, Any]:
    values_ms = [value * 1000.0 for value in values_s]
    return {
        "count": len(values_ms),
        "mean": statistics.mean(values_ms) if values_ms else None,
        "p50": _percentile(values_ms, 0.50),
        "p95": _percentile(values_ms, 0.95),
        "p99": _percentile(values_ms, 0.99),
    }


def _build_reuse_ledger(
    raw: dict[str, Any], requests: list[dict[str, Any]]
) -> dict[str, Any]:
    """Bind cache-eligible tokens and optional vLLM APC counters to each request."""
    input_lens = raw.get("input_lens", [])
    errors = raw.get("errors", [])
    cached_raw = raw.get("cached_tokens")
    cached_array_available = isinstance(cached_raw, list)
    cached_array_aligned = (
        cached_array_available and len(cached_raw) == len(requests)
    )
    rows: list[dict[str, Any]] = []
    invalid_reasons: list[str] = []
    if len(input_lens) != len(requests):
        invalid_reasons.append("input_lens does not align with the trace")
    if len(errors) != len(requests):
        invalid_reasons.append("errors does not align with the trace")
    if cached_array_available and not cached_array_aligned:
        invalid_reasons.append("cached_tokens array does not align with the trace")

    api_total = 0
    api_values_valid = cached_array_aligned
    eligible_total = 0
    for index, request in enumerate(requests):
        eligible_tokens = (
            int(input_lens[index]) if index < len(input_lens) else None
        )
        expected_reuse_class = str(request.get("expected_reuse_class") or "")
        logical_reuse_eligible_tokens = int(
            request.get("eligible_reuse_tokens", 0) or 0
        )
        row = {
            "request_id": str(request.get("request_id") or f"index-{index}"),
            "expected_reuse_class": expected_reuse_class,
            "eligible_tokens": eligible_tokens,
            "logical_reuse_eligible_tokens": logical_reuse_eligible_tokens,
            "logical_reuse_source_request_id": str(
                request.get("reuse_source_request_id") or ""
            ),
            "logical_reuse_lcp_token_ids_sha256": str(
                request.get("reuse_lcp_token_ids_sha256") or ""
            ),
            "apc_api_cached_tokens": None,
            "apc_api_cached_tokens_valid": False,
            "apc_api_cached_tokens_unavailable_reason": (
                "vLLM detailed result does not contain an aligned cached_tokens array"
            ),
            "physical_hit_tokens": None,
            "physical_hit_source": None,
            "physical_hit_tokens_valid": False,
            "physical_hit_tokens_unavailable_reason": (
                "connector physical counter has not been bound to the ledger"
            ),
        }
        if eligible_tokens is not None and eligible_tokens >= 0:
            eligible_total += eligible_tokens
        else:
            api_values_valid = False
            invalid_reasons.append(f"{row['request_id']} has invalid eligible_tokens")
        if expected_reuse_class not in {"cold", "shared_prefix"}:
            invalid_reasons.append(
                f"{row['request_id']} has unsupported expected_reuse_class"
            )
        if (
            logical_reuse_eligible_tokens < 0
            or (
                eligible_tokens is not None
                and logical_reuse_eligible_tokens > eligible_tokens
            )
        ):
            invalid_reasons.append(
                f"{row['request_id']} has invalid logical reuse eligibility"
            )
        if cached_array_aligned:
            value = cached_raw[index]
            valid_value = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and float(value).is_integer()
                and int(value) >= 0
                and eligible_tokens is not None
                and int(value) <= eligible_tokens
            )
            if valid_value:
                cached_tokens = int(value)
                row.update(
                    {
                        "apc_api_cached_tokens": cached_tokens,
                        "apc_api_cached_tokens_valid": True,
                        "apc_api_cached_tokens_unavailable_reason": "",
                    }
                )
                api_total += cached_tokens
            else:
                api_values_valid = False
                row["apc_api_cached_tokens_unavailable_reason"] = (
                    "cached_tokens is non-integral, negative, or exceeds eligible_tokens"
                )
                invalid_reasons.append(
                    f"{row['request_id']} has an invalid cached_tokens value"
                )
        rows.append(row)

    request_errors = [
        rows[index]["request_id"]
        for index, error in enumerate(errors[: len(rows)])
        if str(error or "")
    ]
    if request_errors:
        invalid_reasons.append("request errors are present")
    api_valid = bool(
        cached_array_aligned
        and api_values_valid
        and not request_errors
        and eligible_total > 0
    )
    return {
        "schema_version": "saver.reuse-ledger.v1",
        "denominator_definition": "sum of measured per-request input tokens",
        "rows": rows,
        "aggregate": {
            "request_count": len(rows),
            "eligible_tokens": eligible_total if len(input_lens) == len(requests) else None,
            "expected_reuse_class_counts": dict(
                sorted(
                    {
                        reuse_class: sum(
                            row["expected_reuse_class"] == reuse_class for row in rows
                        )
                        for reuse_class in {row["expected_reuse_class"] for row in rows}
                    }.items()
                )
            ),
            "logical_reuse_eligible_tokens": sum(
                row["logical_reuse_eligible_tokens"] for row in rows
            ),
            "apc_api_cached_tokens": api_total if api_valid else None,
            "apc_api_cached_tokens_valid": api_valid,
            "apc_api_cached_tokens_unavailable_reason": (
                ""
                if api_valid
                else (
                    "vLLM detailed result lacks a valid aligned cached_tokens array"
                )
            ),
            "physical_hit_tokens": None,
            "physical_hit_rate": None,
            "physical_hit_source": None,
            "physical_hit_tokens_valid": False,
            "physical_hit_tokens_unavailable_reason": (
                "connector physical counter has not been bound to the ledger"
            ),
            "per_request_physical_attribution_available": False,
            "denominator_compatible": None,
            "invalid_reasons": list(dict.fromkeys(invalid_reasons)),
        },
    }


def _finalize_reuse_ledger(
    ledger: dict[str, Any],
    mode: str,
    *,
    saver: dict[str, Any] | None = None,
    lmcache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach a mode's physical hit counter without fabricating request ownership."""
    result = deepcopy(ledger)
    aggregate = result["aggregate"]
    rows = result["rows"]
    eligible = aggregate.get("eligible_tokens")
    physical_tokens: int | None = None
    source: str | None = None
    unavailable_reason = ""
    per_request = False

    if mode == "apc":
        if aggregate.get("apc_api_cached_tokens_valid") is True:
            physical_tokens = int(aggregate["apc_api_cached_tokens"])
            source = "vllm_detailed_cached_tokens_array"
            per_request = True
            for row in rows:
                row.update(
                    {
                        "physical_hit_tokens": row["apc_api_cached_tokens"],
                        "physical_hit_source": source,
                        "physical_hit_tokens_valid": True,
                        "physical_hit_tokens_unavailable_reason": "",
                    }
                )
        else:
            unavailable_reason = aggregate.get(
                "apc_api_cached_tokens_unavailable_reason",
                "vLLM APC cached-token array is unavailable",
            )
    elif mode == "native":
        if aggregate.get("apc_api_cached_tokens_valid") is True:
            api_tokens = int(aggregate["apc_api_cached_tokens"])
            if api_tokens == 0:
                physical_tokens = 0
                source = "vllm_detailed_cached_tokens_array_native_no_apc"
                per_request = True
                for row in rows:
                    row.update(
                        {
                            "physical_hit_tokens": 0,
                            "physical_hit_source": source,
                            "physical_hit_tokens_valid": True,
                            "physical_hit_tokens_unavailable_reason": "",
                        }
                    )
            else:
                unavailable_reason = (
                    "native no-cache mode unexpectedly reported APC cached tokens"
                )
        else:
            unavailable_reason = (
                "native detailed result lacks an aligned cached_tokens array"
            )
    elif mode == "saver-offload":
        saver = saver or {}
        if "external_hit_tokens" in saver:
            physical_tokens = int(saver.get("external_hit_tokens", 0) or 0)
            source = "saver_run_scoped_external_hit_tokens"
            unavailable_reason = (
                "SAVER physical tokens are aggregate-only and cannot be assigned "
                "to individual trace requests"
            )
        else:
            unavailable_reason = "SAVER run-scoped physical token counter is unavailable"
    elif mode == "lmcache-cpu":
        lmcache = lmcache or {}
        if lmcache.get("available") is True and "hit_tokens" in lmcache:
            physical_tokens = int(lmcache.get("hit_tokens", 0) or 0)
            source = "lmcache_run_scoped_physical_hit_tokens"
            unavailable_reason = (
                "LMCache physical tokens are aggregate-only and cannot be assigned "
                "to individual trace requests"
            )
        else:
            unavailable_reason = str(
                lmcache.get("reason")
                or "LMCache run-scoped physical token counter is unavailable"
            )
    else:
        unavailable_reason = f"physical hit semantics are undefined for mode {mode}"

    denominator_compatible = bool(
        isinstance(eligible, int)
        and eligible > 0
        and physical_tokens is not None
        and 0 <= physical_tokens <= eligible
    )
    valid = bool(
        denominator_compatible
        and source
        and not aggregate.get("invalid_reasons")
    )
    if physical_tokens is not None and not denominator_compatible:
        unavailable_reason = (
            "physical hit tokens are negative or exceed the measured eligible-token "
            "denominator"
        )
    aggregate.update(
        {
            "physical_hit_tokens": physical_tokens if valid else None,
            "physical_hit_rate": physical_tokens / eligible if valid else None,
            "physical_hit_source": source if valid else None,
            "physical_hit_tokens_valid": valid,
            "physical_hit_tokens_unavailable_reason": (
                "" if valid else unavailable_reason
            ),
            "per_request_physical_attribution_available": per_request and valid,
            "per_request_physical_attribution_unavailable_reason": (
                "" if per_request and valid else unavailable_reason
            ),
            "denominator_compatible": denominator_compatible,
        }
    )
    return result


def _physical_prefix_na(*reasons: str) -> dict[str, Any]:
    return {
        "schema_version": PHYSICAL_PREFIX_REUSE_SCHEMA_VERSION,
        "valid": False,
        "invalid_reasons": list(reasons),
        "request_count": 0,
        "valid_request_count": 0,
        "eligible_tokens": None,
        "continuous_reused_tokens": None,
        "continuous_reuse_rate": None,
        "ordinary_reused_tokens": None,
        "ordinary_reuse_rate": None,
        "per_request": [],
    }


def build_native_physical_prefix_reuse(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
    saver: dict[str, Any],
) -> dict[str, Any]:
    """Bind GPU-local APC and completed external loads to one prefix reducer."""
    if not requests:
        return _physical_prefix_na("trace_requests_unavailable")
    cached_tokens = raw.get("cached_tokens")
    errors = raw.get("errors")
    input_lens = raw.get("input_lens")
    output_lens = raw.get("output_lens")
    if not all(
        isinstance(values, list) and len(values) == len(requests)
        for values in (cached_tokens, errors, input_lens, output_lens)
    ):
        return _physical_prefix_na("native_result_arrays_do_not_align")

    funnel = saver.get("promotion_execution_funnel")
    funnel = funnel if isinstance(funnel, dict) else {}
    attribution = funnel.get("external_gpu_source_attribution")
    attribution = attribution if isinstance(attribution, dict) else {}
    if attribution.get("available") is not True:
        return _physical_prefix_na("external_gpu_source_attribution_unavailable")
    if attribution.get("valid") is not True:
        return _physical_prefix_na("external_gpu_source_attribution_invalid")
    signatures = attribution.get("completed_request_signatures")
    if not isinstance(signatures, list) or not signatures:
        return _physical_prefix_na("completed_request_signatures_unavailable")

    request_index: dict[str, int] = {}
    for index, request in enumerate(requests):
        request_id = request.get("request_id")
        if (
            not isinstance(request_id, str)
            or not request_id
            or request_id in request_index
        ):
            return _physical_prefix_na("trace_request_ids_invalid")
        request_index[request_id] = index

    completions: list[dict[str, Any]] = []
    external_tokens_by_request: dict[str, int] = {}
    resolved_indices: set[int] = set()
    expected_groups_seen: set[int] = set()
    for signature in signatures:
        if not isinstance(signature, dict):
            return _physical_prefix_na("completed_request_signature_invalid")
        signature_id = signature.get("request_id")
        if not isinstance(signature_id, str) or not signature_id:
            return _physical_prefix_na("completed_request_signature_invalid")
        index, resolution = _trace_request_match(signature_id, request_index)
        if index is None or index in resolved_indices:
            return _physical_prefix_na(
                f"completed_request_signature_{resolution}",
            )
        resolved_indices.add(index)
        request = requests[index]
        position_basis = signature.get("position_basis")
        position_scope = signature.get("position_scope")
        if position_basis not in {
            "promotion_plan_prefix",
            "prepare_key_order",
        } or position_scope not in {"full_prefix", "load_batch_only"}:
            return _physical_prefix_na("completed_positions_are_not_full_prefix")
        expected_groups = signature.get("expected_kv_groups")
        block_tokens = signature.get("block_tokens")
        key_sources = signature.get("key_sources")
        if (
            not isinstance(expected_groups, int)
            or isinstance(expected_groups, bool)
            or expected_groups <= 0
            or not isinstance(block_tokens, int)
            or isinstance(block_tokens, bool)
            or block_tokens <= 0
            or request.get("block_tokens") != block_tokens
            or not isinstance(key_sources, list)
            or not key_sources
        ):
            return _physical_prefix_na("completed_request_geometry_invalid")
        expected_groups_seen.add(expected_groups)
        external_positions = {
            key_source.get("logical_position")
            for key_source in key_sources
            if isinstance(key_source, dict)
        }
        if (
            len(external_positions) * expected_groups != len(key_sources)
            or any(
                not isinstance(position, int)
                or isinstance(position, bool)
                or position < 0
                for position in external_positions
            )
        ):
            return _physical_prefix_na("completed_request_geometry_invalid")
        external_tokens = len(external_positions) * block_tokens
        api_cached_tokens = cached_tokens[index]
        if (
            not isinstance(api_cached_tokens, int)
            or isinstance(api_cached_tokens, bool)
            or api_cached_tokens < external_tokens
            or api_cached_tokens % block_tokens
        ):
            return _physical_prefix_na("cached_external_prefix_disagrees")
        gpu_local_prefix_tokens = api_cached_tokens - external_tokens
        position_offset = (
            gpu_local_prefix_tokens // block_tokens
            if position_scope == "load_batch_only"
            else 0
        )
        pairs: list[dict[str, Any]] = []
        for key_source in key_sources:
            if not isinstance(key_source, dict):
                return _physical_prefix_na("completed_key_source_invalid")
            pair = {
                field: key_source.get(field)
                for field in ("key_id", "group_index", "source")
            }
            pair["logical_position"] = (
                int(key_source["logical_position"]) + position_offset
            )
            pairs.append(pair)
        request_id = str(request["request_id"])
        external_tokens_by_request[request_id] = external_tokens
        completions.append(
            {
                "request_id": request_id,
                "success": True,
                "payload_complete": True,
                "gpu_load_completed": True,
                "expected_kv_groups": expected_groups,
                "key_position_pairs": pairs,
            }
        )
    if len(expected_groups_seen) != 1:
        return _physical_prefix_na("expected_kv_groups_disagree_across_requests")
    expected_groups = next(iter(expected_groups_seen))

    metric_requests: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        block_tokens = request.get("block_tokens")
        prompt_tokens = request.get("prompt_tokens")
        output_correct = bool(
            errors[index] in {None, ""}
            and input_lens[index] == prompt_tokens
            and output_lens[index] == request.get("output_tokens")
        )
        metric_requests.append(
            {
                "request_id": str(request["request_id"]),
                "block_tokens": block_tokens,
                "eligible_tokens": prompt_tokens,
                "gpu_local_prefix_tokens": (
                    cached_tokens[index]
                    - external_tokens_by_request.get(str(request["request_id"]), 0)
                ),
                "expected_kv_groups": expected_groups,
                "output_correct": output_correct,
            }
        )
    return build_physical_prefix_reuse(
        requests=metric_requests,
        completions=completions,
    )


def _analyze_trace_outputs(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
    *,
    ttft_slo_ms: float,
    e2e_slo_ms: float,
) -> dict[str, Any]:
    """Bind detailed vLLM results to immutable trace request identities."""
    fields = {
        "input_lens": raw.get("input_lens", []),
        "output_lens": raw.get("output_lens", []),
        "ttfts": raw.get("ttfts", []),
        "itls": raw.get("itls", []),
        "start_times": raw.get("start_times", []),
        "generated_texts": raw.get("generated_texts", []),
        "errors": raw.get("errors", []),
    }
    missing = [name for name, values in fields.items() if len(values) != len(requests)]
    if missing:
        raise RuntimeError(
            "detailed benchmark result does not align with trace: "
            + ", ".join(f"{name}={len(fields[name])}" for name in missing)
        )

    expected_request_ids = [str(request["request_id"]) for request in requests]
    raw_request_ids = raw.get("request_ids")
    raw_response_ids = raw.get("response_ids")
    request_identity_available = isinstance(raw_request_ids, list)
    request_identity_matches = (
        request_identity_available and raw_request_ids == expected_request_ids
    )
    response_identity_available = isinstance(raw_response_ids, list)
    response_identity_matches = (
        response_identity_available and raw_response_ids == expected_request_ids
    )

    rows: list[dict[str, Any]] = []
    phase_rows: dict[str, list[dict[str, Any]]] = {}
    scenario_state_rows: dict[str, list[dict[str, Any]]] = {}
    reference_outputs: dict[str, str] = {}
    validation_pairs = 0
    validation_mismatches: list[str] = []
    error_request_ids: list[str] = []
    input_length_mismatches: list[str] = []
    output_length_mismatches: list[str] = []
    request_output_sha256: dict[str, str] = {}
    for index, request in enumerate(requests):
        error = str(fields["errors"][index] or "")
        output = str(fields["generated_texts"][index] or "")
        output_digest = hashlib.sha256(output.encode("utf-8")).hexdigest()
        ttft_s = float(fields["ttfts"][index] or 0.0)
        itls = [float(value) for value in (fields["itls"][index] or [])]
        e2e_s = ttft_s + sum(itls)
        succeeded = not error
        slo_ok = (
            succeeded
            and ttft_s * 1000.0 <= ttft_slo_ms
            and e2e_s * 1000.0 <= e2e_slo_ms
        )
        row = {
            "request_id": request["request_id"],
            "scenario": request["scenario"],
            "phase": request["phase"],
            "prefix_group": request["prefix_group"],
            "expected_reuse_class": request["expected_reuse_class"],
            "state_id": request.get("state_id", request["phase"]),
            "scenario_mechanism": request.get("scenario_mechanism", "legacy"),
            "mechanism_role": request.get("mechanism_role", "legacy"),
            "prefix_family": request.get("prefix_family", ""),
            "reuse_intent": request.get("reuse_intent", "legacy"),
            "eligible_reuse_tokens": int(
                request.get("eligible_reuse_tokens", 0) or 0
            ),
            "input_tokens": int(fields["input_lens"][index]),
            "output_tokens": int(fields["output_lens"][index]),
            "ttft_s": ttft_s,
            "e2e_s": e2e_s,
            "start_time": float(fields["start_times"][index] or 0.0),
            "succeeded": succeeded,
            "slo_ok": slo_ok,
            "output_sha256": output_digest,
            "error": error,
        }
        rows.append(row)
        phase_rows.setdefault(request["phase"], []).append(row)
        scenario_state_key = "|".join(
            (
                str(row["scenario"]),
                str(row["state_id"]),
                str(row["reuse_intent"]),
            )
        )
        scenario_state_rows.setdefault(scenario_state_key, []).append(row)
        request_output_sha256[request["request_id"]] = output_digest
        if error:
            error_request_ids.append(str(request["request_id"]))
        if int(fields["input_lens"][index]) != int(request["prompt_tokens"]):
            input_length_mismatches.append(str(request["request_id"]))
        if int(fields["output_lens"][index]) != int(request["output_tokens"]):
            output_length_mismatches.append(str(request["request_id"]))

        group = str(request["validation_group"])
        if request["validation_role"] == "first_observation":
            reference_outputs[group] = output_digest
        else:
            validation_pairs += 1
            if reference_outputs.get(group) != output_digest:
                validation_mismatches.append(str(request["request_id"]))

    phase_summary: dict[str, Any] = {}
    def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
        successful = [sample for sample in samples if sample["succeeded"]]
        return {
            "request_count": len(samples),
            "completed": len(successful),
            "slo_success_count": sum(sample["slo_ok"] for sample in samples),
            "slo_success_fraction": sum(sample["slo_ok"] for sample in samples)
            / len(samples),
            "ttft_ms": _latency_summary_ms(
                [sample["ttft_s"] for sample in successful]
            ),
            "e2e_ms": _latency_summary_ms(
                [sample["e2e_s"] for sample in successful]
            ),
        }
    for phase, samples in phase_rows.items():
        phase_summary[phase] = summarize_samples(samples)
    scenario_state_summary = {
        key: summarize_samples(samples)
        for key, samples in scenario_state_rows.items()
    }

    shift_index = next(
        (index for index, row in enumerate(rows) if row["phase"] == "shift"), None
    )
    recovery_index: int | None = None
    consecutive = 0
    required_consecutive = min(3, len(rows))
    if shift_index is not None:
        for index in range(shift_index, len(rows)):
            consecutive = consecutive + 1 if rows[index]["slo_ok"] else 0
            if consecutive >= required_consecutive:
                recovery_index = index - required_consecutive + 1
                break
    adaptation: dict[str, Any] = {
        "definition": "first three consecutive requests meeting TTFT/E2E SLO after shift",
        "slo_recovery_lag_requests": (
            recovery_index - shift_index
            if shift_index is not None and recovery_index is not None
            else None
        ),
        "slo_recovery_lag_ms": (
            (rows[recovery_index]["start_time"] - rows[shift_index]["start_time"])
            * 1000.0
            if shift_index is not None and recovery_index is not None
            else None
        ),
        "transition_excess_misses": None,
        "transition_excess_misses_unavailable_reason": (
            "vLLM connector telemetry does not attribute physical misses per request"
        ),
    }
    if shift_index is not None:
        transition_end = recovery_index if recovery_index is not None else len(rows)
        transition_rows = rows[shift_index:transition_end]
        pre_shift_groups = {row["prefix_group"] for row in rows[:shift_index]}
        cyclic_returns = [
            row
            for row in rows[shift_index:]
            if row["prefix_group"] in pre_shift_groups
        ]
        adaptation.update(
            {
                "transition_request_count": len(transition_rows),
                "transition_slo_failures": sum(
                    not row["slo_ok"] for row in transition_rows
                ),
                "cyclic_return_request_count": len(cyclic_returns),
                "cyclic_return_slo_success_fraction": (
                    sum(row["slo_ok"] for row in cyclic_returns)
                    / len(cyclic_returns)
                    if cyclic_returns
                    else None
                ),
                "transition_recompute_tokens": None,
                "transition_recompute_tokens_unavailable_reason": (
                    "per-request recompute token attribution is not exposed"
                ),
            }
        )
    integrity_passed = bool(
        validation_pairs > 0
        and not error_request_ids
        and not input_length_mismatches
        and not output_length_mismatches
        and (not request_identity_available or request_identity_matches)
        and (not response_identity_available or response_identity_matches)
    )
    numerical_path_diagnostic = {
        "available": validation_pairs > 0,
        "scope": (
            "cold/full-prefill versus cache-hit/open-tail output comparison; "
            "not a payload correctness oracle"
        ),
        "pair_count": validation_pairs,
        "mismatch_count": len(validation_mismatches),
        "mismatch_request_ids": validation_mismatches,
        "strict_output_match": not validation_mismatches,
        "classification": (
            "observed" if validation_mismatches else "not_observed"
        ),
    }
    successful_rows = [row for row in rows if row["succeeded"]]
    return {
        "scope": (
            "trace/result integrity for serving goodput; payload recovery remains "
            "authoritative only at an equivalent cache boundary"
        ),
        # Keep ``passed`` as an integrity alias for existing result consumers.  A
        # cold-to-cached digest mismatch is retained below as a diagnostic because
        # the two requests need not execute the same numerical path.
        "passed": integrity_passed,
        "integrity_passed": integrity_passed,
        "same_boundary_correctness": {
            "available": False,
            "passed": None,
            "reason": (
                "vllm bench detailed results do not expose a per-request cache "
                "boundary; functional and capacity gates provide this evidence"
            ),
        },
        "numerical_path_diagnostic": numerical_path_diagnostic,
        "error_request_count": len(error_request_ids),
        "error_request_ids": error_request_ids,
        "validation_pair_count": validation_pairs,
        "validation_mismatch_count": len(validation_mismatches),
        "validation_mismatch_request_ids": validation_mismatches,
        "input_length_mismatch_count": len(input_length_mismatches),
        "input_length_mismatch_request_ids": input_length_mismatches,
        "output_length_mismatch_count": len(output_length_mismatches),
        "output_length_mismatch_request_ids": output_length_mismatches,
        "request_identity": {
            "available": request_identity_available,
            "matches": request_identity_matches if request_identity_available else None,
            "response_available": response_identity_available,
            "response_matches": (
                response_identity_matches if response_identity_available else None
            ),
        },
        "request_output_sha256": request_output_sha256,
        "latency": {
            "ttft_ms": _latency_summary_ms(
                [row["ttft_s"] for row in successful_rows]
            ),
            "e2e_ms": _latency_summary_ms(
                [row["e2e_s"] for row in successful_rows]
            ),
        },
        "reuse_ledger": _build_reuse_ledger(raw, requests),
        "phase_summary": phase_summary,
        "scenario_state_summary": scenario_state_summary,
        "adaptation": adaptation,
    }


def _system_overhead(
    resource: dict[str, Any], saver: dict[str, Any], completed: int
) -> dict[str, Any]:
    saver_metrics_available = bool(saver)
    save_bytes = int(saver.get("save_bytes", 0) or 0)
    load_bytes = int(saver.get("load_bytes", 0) or 0)
    demote_bytes = int(saver.get("demote_bytes", 0) or 0)
    promote_bytes = int(saver.get("promote_bytes", 0) or 0)
    movement_bytes = save_bytes + load_bytes + demote_bytes + promote_bytes
    denominator = max(1, completed)
    process_read_bytes = int(
        resource.get(
            "process_read_delta_bytes", resource.get("process_read_bytes", 0)
        )
        or 0
    )
    process_write_bytes = int(
        resource.get(
            "process_write_delta_bytes", resource.get("process_write_bytes", 0)
        )
        or 0
    )
    resource_valid = resource.get("valid") is True
    return {
        "resource_sample_valid": resource_valid,
        "resource_unavailable_reasons": resource.get("invalid_reasons", []),
        "cpu_core_seconds_per_request": (
            float(resource.get("cpu_core_seconds", 0) or 0) / denominator
            if resource_valid
            else None
        ),
        "process_read_bytes_per_request": (
            process_read_bytes / denominator if resource_valid else None
        ),
        "process_write_bytes_per_request": (
            process_write_bytes / denominator if resource_valid else None
        ),
        "saver_movement_metrics_available": saver_metrics_available,
        "physical_movement_bytes": movement_bytes if saver_metrics_available else None,
        "physical_movement_bytes_per_request": (
            movement_bytes / denominator if saver_metrics_available else None
        ),
        "useful_restore_bytes": load_bytes if saver_metrics_available else None,
        "movement_amplification_per_restore_byte": (
            movement_bytes / load_bytes
            if saver_metrics_available and load_bytes > 0
            else None
        ),
        "ssd_write_bytes": demote_bytes if saver_metrics_available else None,
        "ssd_read_bytes": promote_bytes if saver_metrics_available else None,
        "observed_ssd_read_write_ratio": (
            promote_bytes / demote_bytes if demote_bytes > 0 else None
        ),
        "observed_ssd_read_write_ratio_note": (
            "run-window reads divided by writes; not a key-lineage backing utility metric"
        ),
        "observed_window_backing_utility": saver.get(
            "observed_window_backing_utility"
        ),
    }


def _trace_request_match(
    request_id: str,
    request_index: dict[str, int],
) -> tuple[int | None, str]:
    """Resolve only exact client IDs or vLLM's bounded completion envelope."""
    matches: set[int] = set()
    methods: set[str] = set()
    direct = request_index.get(request_id)
    if direct is not None:
        matches.add(direct)
        methods.add("direct")
    if request_id.startswith("cmpl-"):
        body = request_id[len("cmpl-") :]
        wrapped = request_index.get(body)
        if wrapped is not None:
            matches.add(wrapped)
            methods.add("cmpl_exact")
        suffixed = re.fullmatch(r"(.+)-0-[0-9a-fA-F]{8}", body)
        if suffixed is not None:
            wrapped = request_index.get(suffixed.group(1))
            if wrapped is not None:
                matches.add(wrapped)
                methods.add("cmpl_envelope")
    if len(matches) != 1:
        return None, "ambiguous" if matches else "unmatched"
    return next(iter(matches)), next(iter(methods))


def _policy_events_by_phase(
    metrics_root: str,
    run_id: str,
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Attribute request-scoped raw policy events to trace phases when possible."""
    root = Path(metrics_root)
    by_phase: dict[str, dict[str, Any]] = {}
    by_scenario_state: dict[str, dict[str, Any]] = {}
    assigned = 0
    request_scoped_action_events = 0
    physical_completion_events = 0
    unassigned = 0
    policy_events = 0
    foreign_run_events = 0
    resolution_counts: dict[str, int] = {}
    telemetry_bytes = 0
    if not root.is_dir():
        return {
            "available": False,
            "reason": "run-scoped metrics directory is unavailable",
            "assigned_event_count": 0,
            "request_scoped_action_event_count": 0,
            "physical_completion_event_count": 0,
            "unassigned_event_count": 0,
            "foreign_run_event_count": 0,
            "resolution_counts": {},
            "telemetry_bytes": 0,
            "by_phase": {},
            "by_scenario_state": {},
        }
    request_index: dict[str, int] = {}
    duplicate_request_ids: set[str] = set()
    for index, request in enumerate(requests):
        request_id = str(request.get("request_id") or "")
        if not request_id:
            continue
        if request_id in request_index:
            duplicate_request_ids.add(request_id)
        else:
            request_index[request_id] = index
    invalid_id_count = sum(
        not str(request.get("request_id") or "") for request in requests
    )
    if invalid_id_count or duplicate_request_ids:
        return {
            "available": False,
            "reason": "trace request IDs must be non-empty and globally unique",
            "assigned_event_count": 0,
            "request_scoped_action_event_count": 0,
            "physical_completion_event_count": 0,
            "unassigned_event_count": 0,
            "foreign_run_event_count": 0,
            "resolution_counts": {},
            "invalid_request_id_count": invalid_id_count,
            "duplicate_request_ids": sorted(duplicate_request_ids),
            "telemetry_bytes": 0,
            "by_phase": {},
            "by_scenario_state": {},
        }
    paths = sorted(root.glob(f"{run_id}.*.jsonl"))
    telemetry_bytes = sum(path.stat().st_size for path in paths)
    events, parse_errors = load_jsonl_objects(paths)
    if parse_errors:
        return {
            "available": False,
            "reason": (
                "run-scoped policy metrics contain "
                f"{len(parse_errors)} malformed JSONL records"
            ),
            "assigned_event_count": 0,
            "request_scoped_action_event_count": 0,
            "physical_completion_event_count": 0,
            "unassigned_event_count": 0,
            "foreign_run_event_count": 0,
            "resolution_counts": {},
            "telemetry_bytes": telemetry_bytes,
            "parse_error_count": len(parse_errors),
            "parse_errors": parse_errors,
            "by_phase": {},
            "by_scenario_state": {},
        }
    for event in events:
        if str(event.get("run_id") or "") != run_id:
            foreign_run_events += 1
            continue
        event_name = str(event.get("event") or "")
        if not (
            event_name.startswith("policy_")
            or event_name
            in {
                "backing_admission",
                "recompute_profile_observed",
                "recompute_profile_rejected",
                "sticky_store_upgrade",
                "promotion_gpu_load_completed",
            }
        ):
            continue
        if (
            event_name == "promotion_gpu_load_completed"
            and event.get("success") is not True
        ):
            continue
        is_physical_completion = event_name == "promotion_gpu_load_completed"
        if is_physical_completion:
            physical_completion_events += 1
        else:
            policy_events += 1
        request_id = str(event.get("request_id") or "")
        index, resolution = _trace_request_match(request_id, request_index)
        resolution_counts[resolution] = resolution_counts.get(resolution, 0) + 1
        if index is None:
            unassigned += 1
            continue
        assigned += 1
        if event_name == "policy_decision":
            event_weight = max(
                1,
                int(event.get("decision_count", 1) or 1),
            )
        elif event_name == "policy_feedback":
            event_weight = max(
                1,
                int(event.get("event_count", 1) or 1),
            )
        else:
            event_weight = 1
        if event_name in {
            "policy_decision",
            "policy_feedback",
            "policy_weight_update",
            "policy_fallback",
            "backing_admission",
            "sticky_store_upgrade",
        }:
            request_scoped_action_events += event_weight
        request = requests[index]
        phase = str(request["phase"])
        state_key = "|".join(
            (
                str(request.get("scenario") or ""),
                str(request.get("state_id") or phase),
                str(request.get("reuse_intent") or "legacy"),
            )
        )

        def update_summary(
            target: dict[str, dict[str, Any]],
            key: str,
        ) -> None:
            summary = target.setdefault(
                key,
                {
                    "event_counts": {},
                    "reason_counts": {},
                    "action_counts": {},
                    "accepted": 0,
                    "rejected": 0,
                    "promotion_completed_key_ids": [],
                    "promotion_completed_logical_positions": [],
                    "promotion_completed_tokens": 0,
                },
            )
            summary["event_counts"][event_name] = (
                summary["event_counts"].get(event_name, 0) + event_weight
            )
            reason = str(event.get("reason") or "")
            if reason:
                summary["reason_counts"][reason] = (
                    summary["reason_counts"].get(reason, 0) + event_weight
                )
            action = str(event.get("action") or "")
            if action:
                summary["action_counts"][action] = (
                    summary["action_counts"].get(action, 0) + event_weight
                )
            if event.get("accepted") is True:
                summary["accepted"] += event_weight
            elif event.get("accepted") is False:
                summary["rejected"] += event_weight
            if event_name == "promotion_gpu_load_completed":
                for key_id in event.get("completed_key_ids") or []:
                    key_text = str(key_id)
                    if key_text not in summary["promotion_completed_key_ids"]:
                        summary["promotion_completed_key_ids"].append(key_text)
                for position in event.get("completed_logical_positions") or []:
                    if (
                        isinstance(position, int)
                        and not isinstance(position, bool)
                        and position
                        not in summary["promotion_completed_logical_positions"]
                    ):
                        summary["promotion_completed_logical_positions"].append(
                            position
                        )
                completed_tokens = event.get("tokens", 0)
                if (
                    isinstance(completed_tokens, (int, float))
                    and not isinstance(completed_tokens, bool)
                    and float(completed_tokens).is_integer()
                    and completed_tokens >= 0
                ):
                    summary["promotion_completed_tokens"] += int(completed_tokens)

        update_summary(by_phase, phase)
        update_summary(by_scenario_state, state_key)
    return {
        "available": policy_events > 0,
        "reason": "" if policy_events > 0 else "no policy telemetry events were observed",
        "assigned_event_count": assigned,
        "request_scoped_action_event_count": request_scoped_action_events,
        "physical_completion_event_count": physical_completion_events,
        "unassigned_event_count": unassigned,
        "foreign_run_event_count": foreign_run_events,
        "resolution_counts": resolution_counts,
        "telemetry_bytes": telemetry_bytes,
        "unassigned_note": (
            "events without a stable request_id remain aggregate-only" if unassigned else ""
        ),
        "by_phase": by_phase,
        "by_scenario_state": by_scenario_state,
    }


def _boundary_points(
    points: list[dict[str, Any]], rate: float | None
) -> list[dict[str, Any]]:
    if rate is None:
        return []
    return [
        point
        for point in points
        if point.get("passed")
        and abs(float(point.get("offered_rps", -1)) - rate) < 1e-6
    ]


def _median_point_fields(
    points: list[dict[str, Any]], section: str, fields: tuple[str, ...]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for field in fields:
        values = [
            float(point.get(section, {}).get(field))
            for point in points
            if isinstance(point.get(section, {}).get(field), (int, float))
            and not isinstance(point.get(section, {}).get(field), bool)
        ]
        summary[field] = statistics.median(values) if values else None
    summary["point_count"] = len(points)
    return summary


def _cross_mode_output_equivalence(
    mode_summaries: dict[str, Any],
    all_points: dict[str, list[dict[str, Any]]],
    baseline_mode: str,
) -> dict[str, Any]:
    """Report, but never validate, cross-mode output digest differences.

    Each mode's sustainable boundary can use a different RPS and dynamic batching
    pattern.  These output hashes are still valuable audit evidence, but cannot
    establish equivalent-cache-boundary payload correctness.
    """
    baseline_rate = mode_summaries.get(baseline_mode, {}).get("max_sustainable_rps")
    baseline_points = _boundary_points(all_points.get(baseline_mode, []), baseline_rate)
    if not baseline_points:
        return {
            "available": False,
            "diagnostic_only": True,
            "reason": f"baseline {baseline_mode} has no passing boundary point",
            "baseline_mode": baseline_mode,
            "modes": {},
        }
    baseline_outputs = baseline_points[-1].get("trace", {}).get(
        "request_output_sha256", {}
    )
    baseline_ids = set(baseline_outputs)
    result: dict[str, Any] = {
        "available": bool(baseline_outputs),
        "diagnostic_only": True,
        "scope": (
            "cross-mode boundary-point digest comparison; it does not validate "
            "payload correctness or formal performance evidence"
        ),
        "reason": "" if baseline_outputs else "baseline lacks detailed output digests",
        "baseline_mode": baseline_mode,
        "modes": {},
    }
    for mode, summary in mode_summaries.items():
        points = _boundary_points(
            all_points.get(mode, []), summary.get("max_sustainable_rps")
        )
        outputs = (
            points[-1].get("trace", {}).get("request_output_sha256", {})
            if points
            else {}
        )
        common = sorted(set(baseline_outputs) & set(outputs))
        missing = sorted(baseline_ids - set(outputs))
        extra = sorted(set(outputs) - baseline_ids)
        mismatches = [
            request_id
            for request_id in common
            if baseline_outputs[request_id] != outputs[request_id]
        ]
        result["modes"][mode] = {
            "available": bool(common),
            "compared_requests": len(common),
            "mismatch_count": len(mismatches),
            "mismatch_request_ids": mismatches,
            "missing_request_count": len(missing),
            "missing_request_ids": missing,
            "extra_request_count": len(extra),
            "extra_request_ids": extra,
            "passed": (
                bool(baseline_ids)
                and set(outputs) == baseline_ids
                and not mismatches
            ),
            "comparison_complete": bool(baseline_ids)
            and set(outputs) == baseline_ids,
            "strict_output_match": not mismatches,
            "classification": "observed" if mismatches else "not_observed",
        }
    return result


def _apply_cross_mode_output_diagnostics(
    mode_summaries: dict[str, Any], output_diagnostic: dict[str, Any]
) -> None:
    """Attach diagnostic hashes without treating numerical divergence as failure.

    A formal throughput boundary remains comparable only when every mode returned
    the locked request set. Its output digest may legitimately differ when its
    rate or cache execution boundary differs from the baseline, so that signal is
    retained as a warning rather than an evidence veto.
    """
    diagnostics = output_diagnostic.get("modes", {})
    for mode, summary in mode_summaries.items():
        diagnostic = diagnostics.get(mode, {})
        summary["cross_mode_output_equivalence"] = diagnostic
        summary["cross_mode_output_digest_diagnostic"] = {
            **diagnostic,
            "diagnostic_only": True,
        }
        summary["evidence_valid"] = bool(
            summary.get("max_sustainable_rps") is not None
            and diagnostic.get("comparison_complete") is True
        )
        summary["headline_improvement_valid"] = summary["evidence_valid"]


def _pareto_relations(mode_summaries: dict[str, Any]) -> dict[str, Any]:
    """Classify throughput/overhead tradeoffs without inventing one total score."""
    fields = {
        "benefit": ("request_goodput_rps", "max_sustainable_rps"),
        "cost": (
            "cpu_core_seconds_per_request",
            "process_read_bytes_per_request",
            "process_write_bytes_per_request",
            "cpu_rss_delta_mb",
            "gpu_mem_delta_mb",
        ),
    }
    relations: dict[str, Any] = {}
    for mode, candidate in mode_summaries.items():
        relations[mode] = {}
        for baseline_mode, baseline in mode_summaries.items():
            if mode == baseline_mode:
                continue
            candidate_values = {
                "request_goodput_rps": candidate.get("request_goodput_rps"),
                "max_sustainable_rps": candidate.get("max_sustainable_rps"),
                **candidate.get("system_overhead_at_boundary", {}),
                **candidate.get("resource_at_boundary", {}),
            }
            baseline_values = {
                "request_goodput_rps": baseline.get("request_goodput_rps"),
                "max_sustainable_rps": baseline.get("max_sustainable_rps"),
                **baseline.get("system_overhead_at_boundary", {}),
                **baseline.get("resource_at_boundary", {}),
            }
            required = fields["benefit"] + fields["cost"]
            if any(
                not isinstance(candidate_values.get(field), (int, float))
                or isinstance(candidate_values.get(field), bool)
                or not isinstance(baseline_values.get(field), (int, float))
                or isinstance(baseline_values.get(field), bool)
                for field in required
            ):
                relation = "N/A"
            else:
                benefits_not_worse = all(
                    candidate_values[field] >= baseline_values[field]
                    for field in fields["benefit"]
                )
                costs_not_worse = all(
                    candidate_values[field] <= baseline_values[field]
                    for field in fields["cost"]
                )
                candidate_strict = any(
                    candidate_values[field] > baseline_values[field]
                    for field in fields["benefit"]
                ) or any(
                    candidate_values[field] < baseline_values[field]
                    for field in fields["cost"]
                )
                baseline_benefits_not_worse = all(
                    baseline_values[field] >= candidate_values[field]
                    for field in fields["benefit"]
                )
                baseline_costs_not_worse = all(
                    baseline_values[field] <= candidate_values[field]
                    for field in fields["cost"]
                )
                all_equal = all(
                    candidate_values[field] == baseline_values[field]
                    for field in required
                )
                if all_equal:
                    relation = "equivalent"
                elif benefits_not_worse and costs_not_worse and candidate_strict:
                    relation = "dominates"
                elif baseline_benefits_not_worse and baseline_costs_not_worse:
                    relation = "dominated"
                else:
                    relation = "tradeoff"
            relations[mode][baseline_mode] = {
                "relation": relation,
                "benefit_fields": list(fields["benefit"]),
                "cost_fields": list(fields["cost"]),
            }
    return relations
