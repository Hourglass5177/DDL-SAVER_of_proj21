"""Physical prefix metric bridge for native runs."""

from __future__ import annotations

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


def build_native_physical_prefix_reuse(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
    saver: dict[str, Any],
    *,
    active_kv_streaming: bool = False,
    active_kv_layer_local: bool = False,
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

    index = {str(row["request_id"]): offset for offset, row in enumerate(requests)}
    attribution = saver.get("external_gpu_loads")
    if not isinstance(attribution, dict):
        return _unavailable("external_gpu_load_telemetry_missing")
    if attribution.get("valid") is not True:
        reasons = attribution.get("invalid_reasons") or ["external_gpu_loads_invalid"]
        return _unavailable(str(reasons[0]))
    signatures = attribution.get("completed_request_signatures", [])
    if not isinstance(signatures, list):
        return _unavailable("completed_request_signatures_invalid")

    active_tokens: dict[int, int] = {}
    active_layer_local: dict[int, bool] = {}
    active_resident_blocks: dict[int, int] = {}
    active = saver.get("active_kv_streaming")
    if active is not None:
        if not isinstance(active, dict):
            return _unavailable("active_kv_streaming_telemetry_invalid")
        if active.get("valid") is not True:
            reasons = active.get("invalid_reasons") or [
                "active_kv_streaming_invalid"
            ]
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
                active_tokens[offset] = (
                    source_blocks * int(requests[offset]["block_tokens"])
                )
                active_layer_local[offset] = signature.get("layer_local") is True
                active_resident_blocks[offset] = int(
                    signature.get("resident_blocks", 0) or 0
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
        sources = signature.get("key_sources")
        if block_tokens <= 0 or groups <= 0 or not isinstance(sources, list) or not sources:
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
        positions = {int(item["logical_position"]) for item in sources}
        if len(sources) != len(positions) * groups:
            return _unavailable("incomplete_external_kv_group")
        signatures_by_offset.setdefault(offset, []).append(signature)

    completions = []
    external_tokens: dict[int, int] = {}
    external_sources: dict[int, set[str]] = {}
    external_positions: dict[int, set[int]] = {}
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
        total_external_blocks = sum(
            len({int(source["logical_position"]) for source in item["key_sources"]})
            for item in grouped_signatures
        )
        api_cached = int(cached[offset] or 0)
        if api_cached < 0 or api_cached % block_tokens:
            return _unavailable("api_cached_tokens_geometry_invalid")
        total = total_external_blocks * block_tokens
        if total > api_cached:
            return _unavailable("external_tokens_exceed_cached_tokens")
        merged_pairs: list[dict[str, Any]] = []
        occupied: set[tuple[int, int]] = set()
        for signature in grouped_signatures:
            if signature.get("position_scope") != "full_prefix":
                return _unavailable("external_logical_position_unavailable")
            sources = list(signature["key_sources"])
            source_positions = sorted({int(item["logical_position"]) for item in sources})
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
        external_tokens[offset] = total
        external_sources[offset] = {
            str(source["source"])
            for signature in grouped_signatures
            for source in signature["key_sources"]
        }
        external_positions[offset] = {
            int(source["logical_position"])
            for signature in grouped_signatures
            for source in signature["key_sources"]
        }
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

    metric_requests = []
    for offset, request in enumerate(requests):
        block_tokens = int(request["block_tokens"])
        eligible = int(request.get("eligible_reuse_tokens", -1))
        if eligible < 0:
            return _unavailable("eligible_reuse_tokens_missing")
        eligible = eligible // block_tokens * block_tokens
        api_cached = int(cached[offset] or 0)
        if api_cached > eligible:
            return _unavailable("api_cached_tokens_exceed_eligible_lcp")
        attributed_tokens = external_tokens.get(offset, 0) + active_tokens.get(
            offset, 0
        )
        if attributed_tokens > api_cached:
            return _unavailable("active_streamed_tokens_exceed_cached_tokens")
        if active_kv_layer_local and api_cached > 0:
            resident_blocks = 64
            streamed_blocks = 96
            if not (
                api_cached == (resident_blocks + streamed_blocks) * block_tokens
                and external_tokens.get(offset, 0) == resident_blocks * block_tokens
                and external_sources.get(offset) == {"cpu_primary"}
                and external_positions.get(offset) == set(range(resident_blocks))
                and active_tokens.get(offset, 0) == streamed_blocks * block_tokens
                and active_layer_local.get(offset) is True
                and active_resident_blocks.get(offset) == resident_blocks
            ):
                return _unavailable("layer_local_physical_source_incomplete")
        elif active_kv_streaming and api_cached > 0:
            active_complete = (
                active_tokens.get(offset, 0) == api_cached
                and external_tokens.get(offset, 0) == 0
            )
            resident_complete = (
                external_tokens.get(offset, 0) == api_cached
                and active_tokens.get(offset, 0) == 0
                and external_sources.get(offset) == {"cpu_primary"}
            )
            if not active_complete and not resident_complete:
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
    if active_kv_layer_local and result["valid"]:
        for offset, item in enumerate(result["per_request"]):
            streamed = active_tokens.get(offset, 0)
            if streamed <= 0:
                continue
            item["continuous_reused_tokens"] = int(cached[offset])
            item["first_gap_position"] = (
                None
                if int(cached[offset]) == item["eligible_tokens"]
                else int(cached[offset]) // int(requests[offset]["block_tokens"])
            )
            item["resident_external_tokens"] = external_tokens[offset]
        continuous = sum(
            int(item["continuous_reused_tokens"])
            for item in result["per_request"]
        )
        result["continuous_reused_tokens"] = continuous
        eligible = int(result["eligible_tokens"] or 0)
        result["continuous_reuse_rate"] = (
            continuous / eligible if eligible else None
        )
        for phase, summary in result["by_phase"].items():
            phase_items = [
                item for item in result["per_request"] if item["phase"] == phase
            ]
            phase_continuous = sum(
                int(item["continuous_reused_tokens"]) for item in phase_items
            )
            summary["continuous_reused_tokens"] = phase_continuous
            phase_eligible = int(summary["eligible_tokens"] or 0)
            summary["continuous_reuse_rate"] = (
                phase_continuous / phase_eligible if phase_eligible else None
            )
        result["active_streamed_tokens"] = sum(active_tokens.values())
    if active_tokens:
        for offset, item in enumerate(result["per_request"]):
            item["active_streamed_tokens"] = active_tokens.get(offset, 0)
    return result


__all__ = ["build_native_physical_prefix_reuse", "resolve_canonical_request_id"]
