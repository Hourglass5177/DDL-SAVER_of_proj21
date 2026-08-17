"""Physical prefix metric bridge for native runs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from src.runtime.prefix_reuse_metrics import build_physical_prefix_reuse


def resolve_canonical_request_id(
    request_id: str, canonical_ids: set[str]
) -> str | None:
    """Resolve the OpenAI server request id back to one canonical request."""
    if request_id in canonical_ids:
        return request_id
    value = request_id.removeprefix("cmpl-")
    if value in canonical_ids:
        return value
    matches = [item for item in canonical_ids if value.startswith(f"{item}-0-")]
    if not matches:
        return None
    longest = max(len(item) for item in matches)
    best = [item for item in matches if len(item) == longest]
    return best[0] if len(best) == 1 else None


def _request_index(request_id: str, index: dict[str, int]) -> int | None:
    resolved = resolve_canonical_request_id(request_id, set(index))
    return index.get(resolved) if resolved is not None else None


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "schema_version": "saver.physical-prefix-reuse.v1",
        "valid": False,
        "invalid_reasons": [reason],
        "request_count": 0,
        "valid_request_count": 0,
        "eligible_tokens": None,
        "continuous_reused_tokens": None,
        "continuous_reuse_rate": None,
        "ordinary_reused_tokens": None,
        "ordinary_reuse_rate": None,
        "by_phase": {},
        "per_request": [],
    }


_EXTERNAL_KV_ACCESS_SOURCES = ("cpu_primary", "ssd_promotion")
_EXTERNAL_KV_ACCESS_SCHEMA = "saver.external-kv-access-latency.v2"
_EXTERNAL_KV_ACCESS_DEFINITION = (
    "external CPU/SSD-to-GPU recovery access latency from prepare_load entry "
    "through complete_load completion; not time to first token (TTFT)"
)


def _unavailable_external_kv_access_latency(reason: str) -> dict[str, Any]:
    return {
        "schema_version": _EXTERNAL_KV_ACCESS_SCHEMA,
        "definition": _EXTERNAL_KV_ACCESS_DEFINITION,
        "available": False,
        "valid": False,
        "invalid_reasons": [reason],
        "batch_count": 0,
        "physical_key_blocks": 0,
        "physical_key_tokens": 0,
        "sum_batch_latency_us": None,
        "mean": None,
        "physical_key_block_weighted_mean": None,
        "physical_key_token_weighted_mean": None,
        "batch_arithmetic_mean": None,
        "headline_unit": "us_per_physical_key_block",
        "batch_unit": "us_per_external_load_batch",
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


def build_native_external_kv_access_latency(
    requests: list[dict[str, Any]],
    saver: dict[str, Any],
    *,
    request_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a physical-unit-weighted external recovery latency metric."""
    external = saver.get("external_gpu_loads")
    if not isinstance(external, dict):
        return _unavailable_external_kv_access_latency(
            "external_gpu_load_telemetry_missing"
        )
    if external.get("valid") is not True:
        reasons = external.get("invalid_reasons") or ["external_gpu_loads_invalid"]
        return _unavailable_external_kv_access_latency(str(reasons[0]))
    signatures = external.get("completed_request_signatures")
    if not isinstance(signatures, list):
        return _unavailable_external_kv_access_latency(
            "completed_request_signatures_invalid"
        )

    canonical_ids = {str(request["request_id"]) for request in requests}
    if len(canonical_ids) != len(requests):
        return _unavailable_external_kv_access_latency(
            "canonical_request_ids_not_unique"
        )
    selected_ids = (
        None if request_ids is None else tuple(str(value) for value in request_ids)
    )
    if selected_ids is not None and (
        not selected_ids
        or len(set(selected_ids)) != len(selected_ids)
        or not set(selected_ids).issubset(canonical_ids)
    ):
        return _unavailable_external_kv_access_latency("selected_request_ids_invalid")
    selected_set = None if selected_ids is None else set(selected_ids)
    samples: list[dict[str, Any]] = []
    for signature in signatures:
        if not isinstance(signature, dict):
            return _unavailable_external_kv_access_latency(
                "completed_request_signature_invalid"
            )
        request_id = str(signature.get("request_id") or "")
        if request_id.removeprefix("cmpl-").startswith("probe-"):
            continue
        canonical_id = resolve_canonical_request_id(request_id, canonical_ids)
        if canonical_id is None:
            return _unavailable_external_kv_access_latency(
                "completed_request_signature_unmatched"
            )
        if selected_set is not None and canonical_id not in selected_set:
            continue
        latency = signature.get("external_kv_access_latency_us")
        if not isinstance(latency, dict) or latency.get("valid") is not True:
            reasons = (
                latency.get("invalid_reasons") if isinstance(latency, dict) else None
            )
            reason = str(reasons[0]) if reasons else "latency_missing"
            return _unavailable_external_kv_access_latency(f"{request_id}:{reason}")
        per_block = latency.get("per_physical_key_block_latency_us")
        batch_latency = latency.get("batch_latency_us")
        if (
            isinstance(per_block, bool)
            or not isinstance(per_block, (int, float))
            or not math.isfinite(float(per_block))
            or float(per_block) < 0
            or isinstance(batch_latency, bool)
            or not isinstance(batch_latency, (int, float))
            or not math.isfinite(float(batch_latency))
            or float(batch_latency) < 0
        ):
            return _unavailable_external_kv_access_latency(
                f"{request_id}:latency_value_invalid"
            )
        sources = signature.get("key_sources")
        block_tokens = signature.get("block_tokens")
        if (
            not isinstance(sources, list)
            or not sources
            or isinstance(block_tokens, bool)
            or not isinstance(block_tokens, int)
            or block_tokens <= 0
            or not all(
                isinstance(item, dict)
                and item.get("source") in _EXTERNAL_KV_ACCESS_SOURCES
                for item in sources
            )
        ):
            return _unavailable_external_kv_access_latency(
                f"{request_id}:physical_latency_geometry_invalid"
            )
        physical_blocks = len(sources)
        physical_tokens = physical_blocks * block_tokens
        if (
            latency.get("physical_key_blocks") != physical_blocks
            or latency.get("physical_key_tokens") != physical_tokens
            or not math.isclose(
                float(batch_latency),
                float(per_block) * physical_blocks,
                rel_tol=1e-9,
                abs_tol=1e-6,
            )
        ):
            return _unavailable_external_kv_access_latency(
                f"{request_id}:physical_latency_weight_mismatch"
            )
        source_counts = {
            source: sum(item["source"] == source for item in sources)
            for source in _EXTERNAL_KV_ACCESS_SOURCES
        }
        samples.append(
            {
                "request_id": canonical_id,
                "batch_latency_us": float(batch_latency),
                "per_block_latency_us": float(per_block),
                "physical_blocks": physical_blocks,
                "physical_tokens": physical_tokens,
                "source_counts": source_counts,
            }
        )

    if not samples:
        return _unavailable_external_kv_access_latency("no_external_physical_loads")

    physical_blocks = sum(sample["physical_blocks"] for sample in samples)
    physical_tokens = sum(sample["physical_tokens"] for sample in samples)
    sum_batch_latency = sum(sample["batch_latency_us"] for sample in samples)
    token_numerator = sum(
        sample["per_block_latency_us"] * sample["physical_tokens"] for sample in samples
    )
    by_source: dict[str, Any] = {}
    for source in _EXTERNAL_KV_ACCESS_SOURCES:
        source_blocks = sum(sample["source_counts"][source] for sample in samples)
        source_tokens = sum(
            sample["source_counts"][source]
            * (sample["physical_tokens"] // sample["physical_blocks"])
            for sample in samples
        )
        source_numerator = sum(
            sample["per_block_latency_us"] * sample["source_counts"][source]
            for sample in samples
        )
        by_source[source] = {
            "available": source_blocks > 0,
            "physical_key_blocks": source_blocks,
            "physical_key_tokens": source_tokens,
            "mean": source_numerator / source_blocks if source_blocks else None,
        }
    block_mean = sum_batch_latency / physical_blocks
    return {
        "schema_version": _EXTERNAL_KV_ACCESS_SCHEMA,
        "definition": _EXTERNAL_KV_ACCESS_DEFINITION,
        "available": True,
        "valid": True,
        "invalid_reasons": [],
        "batch_count": len(samples),
        "request_count": len({sample["request_id"] for sample in samples}),
        "selected_request_count": (
            len(requests) if selected_ids is None else len(selected_ids)
        ),
        "physical_key_blocks": physical_blocks,
        "physical_key_tokens": physical_tokens,
        "sum_batch_latency_us": sum_batch_latency,
        "mean": block_mean,
        "physical_key_block_weighted_mean": block_mean,
        "physical_key_token_weighted_mean": token_numerator / physical_tokens,
        "batch_arithmetic_mean": sum_batch_latency / len(samples),
        "headline_unit": "us_per_physical_key_block",
        "batch_unit": "us_per_external_load_batch",
        "by_source": by_source,
    }


def select_physical_prefix_reuse(
    metric: dict[str, Any],
    request_ids: Sequence[str],
    *,
    window_id: str,
) -> dict[str, Any]:
    """Derive one exact scored-window aggregate from physical per-request rows."""

    selected_ids = tuple(str(value) for value in request_ids)
    invalid_reasons: list[str] = []
    if not window_id:
        invalid_reasons.append("window_id_missing")
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        invalid_reasons.append("selected_request_ids_invalid")
    rows = metric.get("per_request")
    if not isinstance(rows, list):
        invalid_reasons.append("physical_per_request_missing")
        rows = []
    by_id: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            invalid_reasons.append("physical_per_request_invalid")
            continue
        request_id = str(row.get("request_id") or "")
        if not request_id:
            invalid_reasons.append("physical_request_id_missing")
        elif request_id in by_id:
            duplicates.add(request_id)
        else:
            by_id[request_id] = row
    if duplicates:
        invalid_reasons.append("physical_request_ids_not_unique")
    missing = [request_id for request_id in selected_ids if request_id not in by_id]
    if missing:
        invalid_reasons.append("selected_physical_requests_missing")
    selected = [by_id[request_id] for request_id in selected_ids if request_id in by_id]
    for row in selected:
        if row.get("valid") is not True:
            reasons = row.get("invalid_reasons") or ["invalid"]
            invalid_reasons.extend(
                f"{row.get('request_id')}:{reason}" for reason in reasons
            )
    valid = not invalid_reasons and len(selected) == len(selected_ids)
    eligible = sum(int(row["eligible_tokens"]) for row in selected) if valid else None
    continuous = (
        sum(int(row["continuous_reused_tokens"]) for row in selected) if valid else None
    )
    ordinary = (
        sum(int(row["ordinary_reused_tokens"]) for row in selected) if valid else None
    )
    return {
        "schema_version": "saver.scored-physical-prefix-reuse.v1",
        "window_id": window_id,
        "valid": valid,
        "invalid_reasons": invalid_reasons,
        "request_ids": list(selected_ids),
        "request_count": len(selected_ids),
        "eligible_tokens": eligible,
        "continuous_reused_tokens": continuous,
        "continuous_reuse_rate": (
            continuous / eligible if valid and eligible else None
        ),
        "ordinary_reused_tokens": ordinary,
        "ordinary_reuse_rate": ordinary / eligible if valid and eligible else None,
    }


def build_native_physical_prefix_reuse(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
    saver: dict[str, Any],
    *,
    active_kv_streaming: bool = False,
    required_active_request_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Combine GPU-local APC with completed CPU/SSD loads."""
    cached = raw.get("cached_tokens")
    errors = raw.get("errors")
    input_lens = raw.get("input_lens")
    output_lens = raw.get("output_lens")
    if not requests or not all(
        isinstance(values, list) and len(values) == len(requests)
        for values in (cached, errors, input_lens, output_lens)
    ):
        return _unavailable("native_result_arrays_do_not_align")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in cached
    ):
        return _unavailable("cached_tokens_detail_invalid")
    cached = list(cached)

    index = {str(row["request_id"]): offset for offset, row in enumerate(requests)}
    required_active_offsets = {
        index[request_id]
        for request_id in required_active_request_ids or ()
        if request_id in index
    }
    attribution = saver.get("external_gpu_loads")
    if not isinstance(attribution, dict):
        return _unavailable("external_gpu_load_telemetry_missing")
    if attribution.get("valid") is not True:
        reasons = attribution.get("invalid_reasons") or ["external_gpu_loads_invalid"]
        return _unavailable(str(reasons[0]))
    signatures = attribution.get("completed_request_signatures", [])
    if not isinstance(signatures, list):
        return _unavailable("completed_request_signatures_invalid")

    initial_gpu_prefix_blocks = saver.get(
        "initial_gpu_prefix_blocks", {}
    )
    if not isinstance(initial_gpu_prefix_blocks, dict):
        return _unavailable("preemption_prefix_snapshot_invalid")
    initial_gpu_tokens_by_offset: dict[int, int] = {}
    for request_id, blocks in initial_gpu_prefix_blocks.items():
        offset = _request_index(str(request_id), index)
        if (
            offset is None
            or isinstance(blocks, bool)
            or not isinstance(blocks, int)
            or blocks < 0
        ):
            return _unavailable("preemption_prefix_snapshot_invalid")
        initial_gpu_tokens_by_offset[offset] = blocks * int(
            requests[offset]["block_tokens"]
        )

    active_tokens: dict[int, int] = {}
    active = saver.get("active_kv_streaming")
    if active is not None:
        if not isinstance(active, dict):
            return _unavailable("active_kv_streaming_telemetry_invalid")
        if active.get("valid") is not True:
            reasons = active.get("invalid_reasons") or ["active_kv_streaming_invalid"]
            return _unavailable(str(reasons[0]))
        if active.get("available") is True:
            active_signatures = active.get("completed_request_signatures", [])
            if not isinstance(active_signatures, list):
                return _unavailable("active_kv_streaming_signatures_invalid")
            for signature in active_signatures:
                if not isinstance(signature, dict):
                    return _unavailable("active_kv_streaming_signature_invalid")
                native_request_id = str(signature.get("request_id") or "")
                offset = _request_index(native_request_id, index)
                if offset is None:
                    return _unavailable("active_kv_streaming_signature_unmatched")
                source_blocks = int(signature.get("source_blocks", 0) or 0)
                if signature.get("success") is not True or source_blocks <= 0:
                    return _unavailable("active_kv_streaming_signature_invalid")
                active_tokens[offset] = source_blocks * int(
                    requests[offset]["block_tokens"]
                )

    signatures_by_offset: dict[int, list[dict[str, Any]]] = {}
    for signature in signatures:
        if not isinstance(signature, dict):
            return _unavailable("completed_request_signature_invalid")
        native_request_id = str(signature.get("request_id") or "")
        if native_request_id.removeprefix("cmpl-").startswith("probe-"):
            continue
        offset = _request_index(native_request_id, index)
        if offset is None:
            return _unavailable("completed_request_signature_unmatched")
        block_tokens = int(signature.get("block_tokens", 0) or 0)
        groups = int(signature.get("expected_kv_groups", 0) or 0)
        prefill_scope = str(signature.get("prefill_scope") or "")
        sources = signature.get("key_sources")
        if (
            block_tokens <= 0
            or groups <= 0
            or prefill_scope not in {"initial", "post_preemption"}
            or not isinstance(sources, list)
            or not sources
        ):
            return _unavailable("completed_request_geometry_invalid")
        if not all(
            isinstance(item, dict)
            and isinstance(item.get("logical_position"), int)
            and not isinstance(item.get("logical_position"), bool)
            and isinstance(item.get("group_index"), int)
            and not isinstance(item.get("group_index"), bool)
            and item.get("source") in {"cpu_primary", "ssd_promotion"}
            for item in sources
        ):
            return _unavailable("completed_request_source_invalid")
        by_position: dict[int, list[dict[str, Any]]] = {}
        for item in sources:
            position = int(item["logical_position"])
            if position < 0:
                return _unavailable("completed_request_source_invalid")
            by_position.setdefault(position, []).append(item)
        expected_group_indices = set(range(groups))
        if not all(
            len(items) == groups
            and {int(item["group_index"]) for item in items}
            == expected_group_indices
            and len({str(item["source"]) for item in items}) == 1
            for items in by_position.values()
        ):
            return _unavailable("incomplete_external_kv_group")
        if prefill_scope == "post_preemption":
            continue
        signatures_by_offset.setdefault(offset, []).append(signature)

    completions = []
    external_tokens: dict[int, int] = {}
    external_positions_by_offset: dict[int, set[int]] = {}
    expected_groups_by_offset: dict[int, int] = {}
    for offset, grouped_signatures in signatures_by_offset.items():
        request = requests[offset]
        request_block_tokens = int(request["block_tokens"])
        geometries = {
            (int(item["block_tokens"]), int(item["expected_kv_groups"]))
            for item in grouped_signatures
        }
        if len(geometries) != 1:
            return _unavailable("external_request_geometry_mismatch")
        block_tokens, groups = next(iter(geometries))
        if block_tokens != request_block_tokens:
            return _unavailable("external_trace_block_size_mismatch")
        merged_pairs: list[dict[str, Any]] = []
        occupied: set[tuple[int, int]] = set()
        for signature in grouped_signatures:
            if signature.get("position_scope") != "full_prefix":
                return _unavailable("external_logical_position_unavailable")
            sources = list(signature["key_sources"])
            for item in sources:
                position = int(item["logical_position"])
                pair_identity = (position, int(item["group_index"]))
                if pair_identity in occupied:
                    return _unavailable("duplicate_external_key_position")
                occupied.add(pair_identity)
                merged_pairs.append(
                    {
                        "key_id": str(item["key_id"]),
                        "logical_position": position,
                        "group_index": int(item["group_index"]),
                        "source": str(item["source"]),
                    }
                )
        positions = {int(item["logical_position"]) for item in merged_pairs}
        initial_external_tokens = len(positions) * block_tokens
        if offset in initial_gpu_tokens_by_offset:
            external_prefix_base = min(positions) * block_tokens
            # vLLM may revisit the connector both before and after external
            # blocks become GPU-resident.  For an initial full-prefix load,
            # its first logical position is the exact GPU-local boundary;
            # the terminal snapshot remains useful only when no external
            # recovery occurred.
            initial_gpu_tokens_by_offset[offset] = external_prefix_base
            api_cached = external_prefix_base + initial_external_tokens
        else:
            api_cached = int(cached[offset] or 0)
        cached[offset] = api_cached
        if api_cached < 0 or api_cached % block_tokens:
            return _unavailable("api_cached_tokens_geometry_invalid")
        # ``cached_tokens`` and initial external-load batches describe the same
        # first scheduled prefill. Post-preemption batches were validated and
        # excluded above; this boundary remains a strict consistency check.
        api_cached_blocks = api_cached // block_tokens
        if any(
            int(item["logical_position"]) >= api_cached_blocks
            for item in merged_pairs
        ):
            return _unavailable(
                "initial_external_position_exceeds_api_cached_tokens"
            )
        total = initial_external_tokens
        external_tokens[offset] = total
        external_positions_by_offset[offset] = positions
        if merged_pairs:
            expected_groups_by_offset[offset] = groups
            completions.append(
                {
                    "request_id": str(requests[offset]["request_id"]),
                    "success": True,
                    "payload_complete": True,
                    "gpu_load_completed": True,
                    "expected_kv_groups": groups,
                    "key_position_pairs": merged_pairs,
                }
            )

    for offset, initial_gpu_tokens in initial_gpu_tokens_by_offset.items():
        cached[offset] = initial_gpu_tokens + external_tokens.get(offset, 0)

    metric_requests = []
    for offset, request in enumerate(requests):
        block_tokens = int(request["block_tokens"])
        eligible = int(request.get("eligible_reuse_tokens", -1))
        if eligible < 0:
            return _unavailable("eligible_reuse_tokens_missing")
        eligible = eligible // block_tokens * block_tokens
        api_cached = int(cached[offset] or 0)
        attributed_tokens = external_tokens.get(offset, 0) + active_tokens.get(
            offset, 0
        )
        if attributed_tokens > api_cached:
            return _unavailable("active_streamed_tokens_exceed_cached_tokens")
        if active_kv_streaming and offset in required_active_offsets:
            active_complete = (
                api_cached > 0
                and active_tokens.get(offset, 0) == api_cached
                and external_tokens.get(offset, 0) == 0
            )
            if not active_complete:
                return _unavailable("active_kv_physical_source_incomplete")
        metric_requests.append(
            {
                "request_id": str(request["request_id"]),
                "block_tokens": block_tokens,
                "eligible_tokens": eligible,
                "gpu_local_prefix_tokens": api_cached - attributed_tokens,
                "expected_kv_groups": expected_groups_by_offset.get(offset, 1),
                "output_correct": (
                    not errors[offset]
                    and int(input_lens[offset]) == int(request["prompt_tokens"])
                    and int(output_lens[offset]) == int(request["output_tokens"])
                ),
                "phase": str(request.get("phase") or "unknown"),
            }
        )
    result = build_physical_prefix_reuse(
        requests=metric_requests,
        completions=completions,
    )
    if active_tokens:
        for offset, item in enumerate(result["per_request"]):
            item["active_streamed_tokens"] = active_tokens.get(offset, 0)
    return result


def build_api_physical_prefix_reuse(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    """Use vLLM's completed cached-token boundary for non-SAVER systems."""
    cached = raw.get("cached_tokens")
    errors = raw.get("errors")
    input_lens = raw.get("input_lens")
    output_lens = raw.get("output_lens")
    if not requests or not all(
        isinstance(values, list) and len(values) == len(requests)
        for values in (cached, errors, input_lens, output_lens)
    ):
        return _unavailable("native_result_arrays_do_not_align")
    metric_requests: list[dict[str, Any]] = []
    for offset, request in enumerate(requests):
        block_tokens = int(request["block_tokens"])
        eligible = int(request.get("eligible_reuse_tokens", -1))
        api_cached = cached[offset]
        if (
            eligible < 0
            or isinstance(api_cached, bool)
            or not isinstance(api_cached, int)
            or api_cached < 0
        ):
            return _unavailable("cached_tokens_detail_invalid")
        eligible = eligible // block_tokens * block_tokens
        api_cached = min(api_cached // block_tokens * block_tokens, eligible)
        metric_requests.append(
            {
                "request_id": str(request["request_id"]),
                "block_tokens": block_tokens,
                "eligible_tokens": eligible,
                "gpu_local_prefix_tokens": api_cached,
                "expected_kv_groups": 1,
                "output_correct": (
                    not errors[offset]
                    and int(input_lens[offset]) == int(request["prompt_tokens"])
                    and int(output_lens[offset]) == int(request["output_tokens"])
                ),
                "phase": str(request.get("phase") or "unknown"),
            }
        )
    return build_physical_prefix_reuse(requests=metric_requests, completions=[])


__all__ = [
    "build_api_physical_prefix_reuse",
    "build_native_external_kv_access_latency",
    "build_native_physical_prefix_reuse",
    "resolve_canonical_request_id",
    "select_physical_prefix_reuse",
]
