"""Code-regenerate one registered business workload for direct comparison."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from experiments.workload_generation import (
    build_business_workload,
    build_canonical_manifest,
    materialize_canonical_rows,
)

from .adaptive_trace import iter_event_stream
from .native_inputs import RegisteredWorkload
from .workload_identity import TokenizerLike


def _axis_selection(manifest: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    business = manifest.get("business_workload")
    if not isinstance(business, Mapping):
        raise TypeError("native manifest has no registered business workload")
    catalog_id = business.get("catalog_id")
    selection = business.get("axis_selection")
    if not isinstance(catalog_id, str) or not catalog_id:
        raise ValueError("native manifest has no registered catalog ID")
    if not isinstance(selection, Mapping):
        raise TypeError("native manifest has no registered axis selection")
    expected_fields = {
        "tier_profile_id",
        "working_set_blocks",
        "context_limit",
        "trace_request_count",
        "pressure_intensity",
    }
    if set(selection) != expected_fields:
        raise ValueError("native manifest axis selection is not canonical")
    values = dict(selection)
    if (
        not isinstance(values["tier_profile_id"], str)
        or not values["tier_profile_id"]
        or isinstance(values["working_set_blocks"], bool)
        or not isinstance(values["working_set_blocks"], int)
        or isinstance(values["context_limit"], bool)
        or not isinstance(values["context_limit"], int)
        or isinstance(values["trace_request_count"], bool)
        or not isinstance(values["trace_request_count"], int)
        or isinstance(values["pressure_intensity"], bool)
        or not isinstance(values["pressure_intensity"], (int, float))
    ):
        raise TypeError("native manifest axis selection has invalid types")
    return catalog_id, values


def regenerate_registered_workload(
    manifest: Mapping[str, Any],
    tokenizer: TokenizerLike,
) -> RegisteredWorkload:
    """Regenerate the exact catalog point and retain its loaded objects."""

    catalog_id, selection = _axis_selection(manifest)
    point = build_business_workload(catalog_id, **selection)
    rows = materialize_canonical_rows(point, tokenizer)
    regenerated_manifest = build_canonical_manifest(point, rows, tokenizer)
    windows = regenerated_manifest["business_workload"]["windows"]
    events = tuple(
        iter_event_stream(
            rows,
            tokenizer=tokenizer,
            block_tokens=point.block_tokens,
        )
    )
    workload = RegisteredWorkload(
        scenario_id=catalog_id,
        point_id=point.point_id,
        block_tokens=point.block_tokens,
        request_ids_by_window=tuple(
            (
                str(window["window_id"]),
                tuple(str(request_id) for request_id in window["request_ids"]),
            )
            for window in windows
        ),
        window_roles=tuple(
            (str(window["window_id"]), str(window["role"])) for window in windows
        ),
        rows=tuple(rows),
        manifest=regenerated_manifest,
        events=events,
    )
    workload.validate()
    return workload


__all__ = ["regenerate_registered_workload"]
