"""Physical prefix metric bridge for native runs."""

from __future__ import annotations

import re
from typing import Any

from src.runtime.prefix_reuse_metrics import build_physical_prefix_reuse


def _request_index(request_id: str, index: dict[str, int]) -> int | None:
    if request_id in index:
        return index[request_id]
    match = re.fullmatch(r"cmpl-(.+?)(?:-0-[0-9a-fA-F]{8})?", request_id)
    return index.get(match.group(1)) if match else None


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
        "per_request": [],
    }


def build_native_physical_prefix_reuse(
    raw: dict[str, Any],
    requests: list[dict[str, Any]],
    saver: dict[str, Any],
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

    index = {str(row["request_id"]): offset for offset, row in enumerate(requests)}
    attribution = saver.get("external_gpu_loads", {})
    if attribution.get("available") is True and attribution.get("valid") is not True:
        reasons = attribution.get("invalid_reasons") or ["external_gpu_loads_invalid"]
        return _unavailable(str(reasons[0]))
    signatures = attribution.get("completed_request_signatures", [])
    if not isinstance(signatures, list):
        return _unavailable("completed_request_signatures_invalid")

    completions = []
    external_tokens: dict[int, int] = {}
    expected_groups = 1
    for signature in signatures:
        if not isinstance(signature, dict):
            return _unavailable("completed_request_signature_invalid")
        offset = _request_index(str(signature.get("request_id") or ""), index)
        if offset is None:
            return _unavailable("completed_request_signature_unmatched")
        block_tokens = int(signature.get("block_tokens", 0) or 0)
        groups = int(signature.get("expected_kv_groups", 0) or 0)
        sources = signature.get("key_sources")
        if block_tokens <= 0 or groups <= 0 or not isinstance(sources, list):
            return _unavailable("completed_request_geometry_invalid")
        positions = {int(item["logical_position"]) for item in sources}
        if len(sources) != len(positions) * groups:
            return _unavailable("incomplete_external_kv_group")
        expected_groups = groups
        total = len(positions) * block_tokens
        api_cached = int(cached[offset] or 0)
        if total > api_cached:
            return _unavailable("external_tokens_exceed_cached_tokens")
        position_offset = (
            (api_cached - total) // block_tokens
            if signature.get("position_scope") == "load_batch_only"
            else 0
        )
        external_tokens[offset] = total
        completions.append(
            {
                "request_id": str(requests[offset]["request_id"]),
                "success": True,
                "payload_complete": True,
                "gpu_load_completed": True,
                "expected_kv_groups": groups,
                "key_position_pairs": [
                    {
                        "key_id": str(item["key_id"]),
                        "logical_position": int(item["logical_position"])
                        + position_offset,
                        "group_index": int(item["group_index"]),
                        "source": str(item["source"]),
                    }
                    for item in sources
                ],
            }
        )

    metric_requests = [
        {
            "request_id": str(request["request_id"]),
            "block_tokens": int(request["block_tokens"]),
            "eligible_tokens": int(request["prompt_tokens"]),
            "gpu_local_prefix_tokens": int(cached[offset] or 0)
            - external_tokens.get(offset, 0),
            "expected_kv_groups": expected_groups,
            "output_correct": (
                not errors[offset]
                and int(input_lens[offset]) == int(request["prompt_tokens"])
                and int(output_lens[offset]) == int(request["output_tokens"])
            ),
        }
        for offset, request in enumerate(requests)
    ]
    return build_physical_prefix_reuse(
        requests=metric_requests,
        completions=completions,
    )


__all__ = ["build_native_physical_prefix_reuse"]
