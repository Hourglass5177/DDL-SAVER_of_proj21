"""Fail-closed physical continuous-prefix reuse reduction.

The reducer consumes request-scoped, already-authenticated GPU cache evidence.
It never substitutes catalog/file/APC counters for complete KV groups that were
actually ready on the GPU.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


PHYSICAL_PREFIX_REUSE_SCHEMA_VERSION = "saver.physical-prefix-reuse.v1"
_SOURCES = frozenset({"cpu_primary", "ssd_promotion"})
_MAX_ELIGIBLE_BLOCKS = 1_048_576
_MAX_COMPLETION_PAIRS = 1_048_576


def _strict_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _invalid(request_id: str, *reasons: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "valid": False,
        "invalid_reasons": list(reasons),
        "eligible_tokens": None,
        "continuous_reused_tokens": None,
        "ordinary_reused_tokens": None,
        "first_gap_position": None,
        "gpu_local_prefix_tokens": None,
        "external_tokens": None,
    }


def _reduce_request(
    request: Mapping[str, Any],
    completion: Mapping[str, Any] | None,
) -> dict[str, Any]:
    request_id = request.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        return _invalid("", "request_id_invalid")
    expected_request_fields = {
        "request_id",
        "block_tokens",
        "eligible_tokens",
        "gpu_local_prefix_tokens",
        "expected_kv_groups",
        "output_correct",
    }
    if set(request) != expected_request_fields:
        return _invalid(request_id, "request_shape_invalid")
    block_tokens = _strict_nonnegative_int(request["block_tokens"])
    eligible_tokens = _strict_nonnegative_int(request["eligible_tokens"])
    gpu_local_prefix_tokens = _strict_nonnegative_int(
        request["gpu_local_prefix_tokens"]
    )
    expected_groups = _strict_nonnegative_int(request["expected_kv_groups"])
    if (
        block_tokens is None
        or block_tokens <= 0
        or eligible_tokens is None
        or eligible_tokens % block_tokens
        or gpu_local_prefix_tokens is None
        or gpu_local_prefix_tokens > eligible_tokens
        or gpu_local_prefix_tokens % block_tokens
        or expected_groups is None
        or expected_groups <= 0
    ):
        return _invalid(request_id, "request_geometry_invalid")
    if request["output_correct"] is not True:
        return _invalid(request_id, "output_not_verified")

    eligible_blocks = eligible_tokens // block_tokens
    if eligible_blocks > _MAX_ELIGIBLE_BLOCKS:
        return _invalid(request_id, "eligible_prefix_exceeds_metric_limit")
    gpu_local_blocks = gpu_local_prefix_tokens // block_tokens
    external_positions: set[int] = set()
    if completion is not None:
        expected_completion_fields = {
            "request_id",
            "success",
            "payload_complete",
            "gpu_load_completed",
            "expected_kv_groups",
            "key_position_pairs",
        }
        if set(completion) != expected_completion_fields:
            return _invalid(request_id, "completion_shape_invalid")
        if completion.get("request_id") != request_id:
            return _invalid(request_id, "completion_request_mismatch")
        if (
            completion.get("success") is not True
            or completion.get("payload_complete") is not True
            or completion.get("gpu_load_completed") is not True
        ):
            return _invalid(request_id, "gpu_load_not_completed")
        if completion.get("expected_kv_groups") != expected_groups:
            return _invalid(request_id, "expected_group_mismatch")
        pairs = completion.get("key_position_pairs")
        if not isinstance(pairs, list):
            return _invalid(request_id, "key_position_pairs_invalid")
        if len(pairs) > _MAX_COMPLETION_PAIRS:
            return _invalid(request_id, "key_position_pairs_exceed_metric_limit")
        by_position: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        key_ids: set[str] = set()
        for pair in pairs:
            if not isinstance(pair, Mapping) or set(pair) != {
                "key_id",
                "group_index",
                "logical_position",
                "source",
            }:
                return _invalid(request_id, "key_position_pair_invalid")
            key_id = pair["key_id"]
            group_index = _strict_nonnegative_int(pair["group_index"])
            position = _strict_nonnegative_int(pair["logical_position"])
            if (
                not isinstance(key_id, str)
                or not key_id
                or key_id in key_ids
                or group_index is None
                or position is None
                or not isinstance(pair["source"], str)
                or pair["source"] not in _SOURCES
            ):
                return _invalid(request_id, "key_position_pair_invalid")
            key_ids.add(key_id)
            by_position[position].append(pair)
        expected_group_set = set(range(expected_groups))
        for position, group in by_position.items():
            if position >= eligible_blocks:
                return _invalid(request_id, "position_exceeds_eligible_prefix")
            if (
                len(group) != expected_groups
                or {item["group_index"] for item in group} != expected_group_set
                or len({item["source"] for item in group}) != 1
            ):
                return _invalid(request_id, "incomplete_or_mixed_kv_group")
            external_positions.add(position)
        if any(position < gpu_local_blocks for position in external_positions):
            return _invalid(request_id, "gpu_external_position_overlap")

    first_gap = gpu_local_blocks
    while first_gap < eligible_blocks and first_gap in external_positions:
        first_gap += 1
    return {
        "request_id": request_id,
        "valid": True,
        "invalid_reasons": [],
        "eligible_tokens": eligible_tokens,
        "continuous_reused_tokens": first_gap * block_tokens,
        "ordinary_reused_tokens": (
            gpu_local_blocks + len(external_positions)
        ) * block_tokens,
        "first_gap_position": None if first_gap == eligible_blocks else first_gap,
        "gpu_local_prefix_tokens": gpu_local_prefix_tokens,
        "external_tokens": len(external_positions) * block_tokens,
    }


def build_physical_prefix_reuse(
    *,
    requests: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reduce one run; any invalid request makes aggregate metrics N/A."""
    completions_by_request: dict[str, Mapping[str, Any]] = {}
    duplicate_completion_ids: set[str] = set()
    malformed_completion_reasons: list[str] = []
    for completion in completions:
        if not isinstance(completion, Mapping):
            malformed_completion_reasons.append("completion_not_object")
            continue
        request_id = completion.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            malformed_completion_reasons.append("completion_request_id_invalid")
            continue
        if request_id in completions_by_request:
            duplicate_completion_ids.add(request_id)
        else:
            completions_by_request[request_id] = completion

    per_request: list[dict[str, Any]] = []
    seen_request_ids: set[str] = set()
    for request in requests:
        if not isinstance(request, Mapping):
            per_request.append(_invalid("", "request_not_object"))
            continue
        request_id = request.get("request_id")
        if not isinstance(request_id, str):
            request_id = ""
        if request_id in seen_request_ids:
            per_request.append(_invalid(request_id, "duplicate_request_id"))
            continue
        seen_request_ids.add(request_id)
        if request_id in duplicate_completion_ids:
            completions_by_request.pop(request_id, None)
            per_request.append(_invalid(request_id, "duplicate_completion"))
            continue
        per_request.append(
            _reduce_request(request, completions_by_request.pop(request_id, None))
        )
    orphan_ids = sorted(completions_by_request)
    unmatched_duplicate_ids = sorted(duplicate_completion_ids - seen_request_ids)
    valid = (
        bool(per_request)
        and all(item["valid"] for item in per_request)
        and not orphan_ids
        and not unmatched_duplicate_ids
        and not malformed_completion_reasons
    )
    eligible = sum(int(item["eligible_tokens"]) for item in per_request if item["valid"])
    continuous = sum(
        int(item["continuous_reused_tokens"]) for item in per_request if item["valid"]
    )
    ordinary = sum(
        int(item["ordinary_reused_tokens"]) for item in per_request if item["valid"]
    )
    invalid_reasons = [
        f"{item['request_id']}:{reason}"
        for item in per_request
        for reason in item["invalid_reasons"]
    ] + [f"orphan_completion:{request_id}" for request_id in orphan_ids]
    invalid_reasons.extend(
        f"duplicate_completion:{request_id}"
        for request_id in unmatched_duplicate_ids
    )
    invalid_reasons.extend(malformed_completion_reasons)
    return {
        "schema_version": PHYSICAL_PREFIX_REUSE_SCHEMA_VERSION,
        "valid": valid,
        "invalid_reasons": invalid_reasons,
        "request_count": len(requests),
        "valid_request_count": sum(1 for item in per_request if item["valid"]),
        "eligible_tokens": eligible if valid else None,
        "continuous_reused_tokens": continuous if valid else None,
        "continuous_reuse_rate": continuous / eligible if valid and eligible else None,
        "ordinary_reused_tokens": ordinary if valid else None,
        "ordinary_reuse_rate": ordinary / eligible if valid and eligible else None,
        "per_request": per_request,
    }
