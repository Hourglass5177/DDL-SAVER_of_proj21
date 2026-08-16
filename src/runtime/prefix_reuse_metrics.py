"""Physical continuous-prefix reuse reduction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_VERSION = "saver.physical-prefix-reuse.v1"
EXTERNAL_SOURCES = {"cpu_primary", "ssd_promotion"}


def _invalid(request_id: str, reason: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "valid": False,
        "invalid_reasons": [reason],
        "eligible_tokens": None,
        "continuous_reused_tokens": None,
        "ordinary_reused_tokens": None,
        "first_gap_position": None,
        "gpu_local_prefix_tokens": None,
        "external_tokens": None,
        "phase": "",
    }


def _reduce_request(
    request: Mapping[str, Any], completion: Mapping[str, Any] | None
) -> dict[str, Any]:
    request_id = str(request.get("request_id") or "")
    invalid_reason = str(request.get("invalid_reason") or "")
    if invalid_reason:
        item = _invalid(request_id, invalid_reason)
        item["phase"] = str(request.get("phase") or "unknown")
        return item
    block_tokens = int(request.get("block_tokens", 0) or 0)
    eligible_tokens = int(request.get("eligible_tokens", 0) or 0)
    gpu_tokens = int(request.get("gpu_local_prefix_tokens", 0) or 0)
    expected_groups = int(request.get("expected_kv_groups", 0) or 0)
    if (
        not request_id
        or block_tokens <= 0
        or eligible_tokens < 0
        or eligible_tokens % block_tokens
        or gpu_tokens < 0
        or gpu_tokens > eligible_tokens
        or gpu_tokens % block_tokens
        or expected_groups <= 0
    ):
        return _invalid(request_id, "request_geometry_invalid")
    if request.get("output_correct") is not True:
        return _invalid(request_id, "output_not_verified")

    eligible_blocks = eligible_tokens // block_tokens
    gpu_blocks = gpu_tokens // block_tokens
    external_positions: set[int] = set()
    if completion is not None:
        if (
            completion.get("request_id") != request_id
            or completion.get("success") is not True
            or completion.get("payload_complete") is not True
            or completion.get("gpu_load_completed") is not True
            or int(completion.get("expected_kv_groups", 0) or 0) != expected_groups
        ):
            return _invalid(request_id, "gpu_load_not_completed")
        by_position: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for pair in completion.get("key_position_pairs", []):
            if not isinstance(pair, Mapping):
                return _invalid(request_id, "key_position_pair_invalid")
            try:
                position = int(pair["logical_position"])
                group_index = int(pair["group_index"])
                source = str(pair["source"])
            except (KeyError, TypeError, ValueError):
                return _invalid(request_id, "key_position_pair_invalid")
            if position < 0 or group_index < 0 or source not in EXTERNAL_SOURCES:
                return _invalid(request_id, "key_position_pair_invalid")
            by_position[position].append(pair)
        expected = set(range(expected_groups))
        for position, group in by_position.items():
            if (
                position >= eligible_blocks
                or len(group) != expected_groups
                or {int(item["group_index"]) for item in group} != expected
                or len({item["source"] for item in group}) != 1
            ):
                return _invalid(request_id, "incomplete_or_mixed_kv_group")
            external_positions.add(position)

    first_gap = gpu_blocks
    while first_gap in external_positions:
        first_gap += 1
    external_tokens = len(external_positions) * block_tokens
    return {
        "request_id": request_id,
        "valid": True,
        "invalid_reasons": [],
        "eligible_tokens": eligible_tokens,
        "continuous_reused_tokens": min(first_gap, eligible_blocks) * block_tokens,
        "ordinary_reused_tokens": gpu_tokens + external_tokens,
        "first_gap_position": None if first_gap >= eligible_blocks else first_gap,
        "gpu_local_prefix_tokens": gpu_tokens,
        "external_tokens": external_tokens,
        "phase": str(request.get("phase") or "unknown"),
    }


def _aggregate(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = bool(items) and all(item["valid"] for item in items)
    eligible = sum(int(item["eligible_tokens"]) for item in items if item["valid"])
    continuous = sum(
        int(item["continuous_reused_tokens"]) for item in items if item["valid"]
    )
    ordinary = sum(
        int(item["ordinary_reused_tokens"]) for item in items if item["valid"]
    )
    return {
        "valid": valid,
        "request_count": len(items),
        "eligible_tokens": eligible if valid else None,
        "continuous_reused_tokens": continuous if valid else None,
        "continuous_reuse_rate": continuous / eligible if valid and eligible else None,
        "ordinary_reused_tokens": ordinary if valid else None,
        "ordinary_reuse_rate": ordinary / eligible if valid and eligible else None,
    }


def build_physical_prefix_reuse(
    *,
    requests: Sequence[Mapping[str, Any]],
    completions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reduce one native run from GPU-local and completed external loads."""
    completion_by_request: dict[str, Mapping[str, Any]] = {}
    duplicate_completions: set[str] = set()
    for item in completions:
        if not isinstance(item, Mapping):
            continue
        request_id = str(item.get("request_id") or "")
        if request_id in completion_by_request:
            duplicate_completions.add(request_id)
        completion_by_request[request_id] = item
    per_request = [
        _reduce_request(
            request,
            completion_by_request.get(str(request.get("request_id") or "")),
        )
        for request in requests
    ]
    for item in per_request:
        if item["request_id"] in duplicate_completions:
            phase = item["phase"]
            item.update(_invalid(item["request_id"], "duplicate_external_completion"))
            item["phase"] = phase
    aggregate = _aggregate(per_request)
    phases = {
        phase: _aggregate([item for item in per_request if item["phase"] == phase])
        for phase in dict.fromkeys(item["phase"] for item in per_request)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": aggregate["valid"],
        "invalid_reasons": [
            f"{item['request_id']}:{reason}"
            for item in per_request
            for reason in item["invalid_reasons"]
        ],
        "request_count": len(requests),
        "valid_request_count": sum(item["valid"] for item in per_request),
        "eligible_tokens": aggregate["eligible_tokens"],
        "continuous_reused_tokens": aggregate["continuous_reused_tokens"],
        "continuous_reuse_rate": aggregate["continuous_reuse_rate"],
        "ordinary_reused_tokens": aggregate["ordinary_reused_tokens"],
        "ordinary_reuse_rate": aggregate["ordinary_reuse_rate"],
        "by_phase": phases,
        "per_request": per_request,
    }


__all__ = ["build_physical_prefix_reuse"]
