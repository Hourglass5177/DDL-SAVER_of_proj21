"""Compact qualification for one policy-workload lookup-hash artifact."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from experiments.workload_generation.contracts import (
    WORKLOAD_MANIFEST_SCHEMA_VERSION,
    WORKLOAD_QUALITY_SCHEMA_VERSION,
)

from .contracts import (
    ContractError,
    jsonl_bytes,
    load_json,
    load_jsonl,
    sha256_bytes,
    write_json,
)
from .headroom_audit import build_lmcache_headroom_audit


CALIBRATION_PREFIX_HEADROOM_PP = 5.0
MIN_REPLACEMENTS = 1000
MIN_RECALLED_EVICTIONS = 1000
MIN_PREFIX_BREAK_RECALLS = 32
MIN_NON_LRU_DECISIONS = 1000


def _validate_bundle(
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    if manifest.get("schema_version") != WORKLOAD_MANIFEST_SCHEMA_VERSION:
        raise ContractError("policy workload manifest schema mismatch")
    if manifest.get("request_count") != len(rows):
        raise ContractError("policy workload request count mismatch")
    request_ids = [row.get("request_id") for row in rows]
    if manifest.get("request_order") != request_ids:
        raise ContractError("policy workload request order mismatch")
    if len(request_ids) != len(set(request_ids)):
        raise ContractError("policy workload request IDs are not unique")
    try:
        timestamps = [float(row["timestamp"]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("policy workload timestamps are invalid") from exc
    if timestamps != sorted(timestamps):
        raise ContractError("policy workload timestamps are not monotonic")
    if manifest.get("trace_sha256") != sha256_bytes(jsonl_bytes(rows)):
        raise ContractError("policy workload trace SHA mismatch")
    resource_pool = manifest.get("resource_pool")
    if not isinstance(resource_pool, Mapping):
        raise ContractError("policy workload resource pool is missing")
    if not isinstance(resource_pool.get("capacity_bytes"), int) or resource_pool[
        "capacity_bytes"
    ] <= 0:
        raise ContractError("policy workload capacity is invalid")


def _cross_namespace_hashes(
    rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    namespaces_by_hash: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        namespace = str(row.get("namespace", "default"))
        prompt_blocks = int(row["prompt_tokens"]) // int(row["chunk_size"])
        for content_id in row["chunk_hashes"][:prompt_blocks]:
            namespaces_by_hash[str(content_id)].add(namespace)
    return sorted(
        content_id
        for content_id, namespaces in namespaces_by_hash.items()
        if len(namespaces) > 1
    )


def build_workload_quality(
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    _validate_bundle(rows, manifest)
    capacity = int(manifest["resource_pool"]["capacity_bytes"])
    headroom = build_lmcache_headroom_audit(rows, capacity_blocks=capacity)
    prefix_control = headroom["results"]["bounded_prefix_future"]
    prefix_delta = headroom["deltas_vs_lru"]["bounded_prefix_future"]
    lru_feedback = headroom["results"]["lru"]["eviction_feedback"]
    feedback_by_phase = lru_feedback["by_phase"]
    cross_namespace = _cross_namespace_hashes(rows)
    role = str(manifest["role"])
    phases = prefix_delta["by_phase"]
    required_phase_positive = {
        phase: (
            phase in phases
            and phases[phase]["continuous_prefix_hit_rate_pp"] is not None
            and phases[phase]["continuous_prefix_hit_rate_pp"] > 0
        )
        for phase in ("learn", "shift", "recall")
    }
    calibration_checks = {
        "continuous_prefix_headroom_at_least_5pp": (
            prefix_delta["overall"]["continuous_prefix_hit_rate_pp"] is not None
            and prefix_delta["overall"]["continuous_prefix_hit_rate_pp"]
            >= CALIBRATION_PREFIX_HEADROOM_PP
        ),
        "learn_shift_recall_positive": all(required_phase_positive.values()),
        "replacement_count_at_least_1000": (
            prefix_control["decision_count"] >= MIN_REPLACEMENTS
        ),
        "recalled_evictions_at_least_1000": (
            lru_feedback["recalled_eviction_count"] >= MIN_RECALLED_EVICTIONS
        ),
        "prefix_break_recalls_at_least_32": (
            lru_feedback["prefix_break_recall_count"] >= MIN_PREFIX_BREAK_RECALLS
        ),
        "shift_and_recall_have_prefix_break_feedback": all(
            feedback_by_phase.get(phase, {}).get("prefix_break_recall_count", 0) > 0
            for phase in ("shift", "recall")
        ),
        "bounded_non_lru_decisions_at_least_1000": (
            prefix_control["non_lru_decision_count"] >= MIN_NON_LRU_DECISIONS
        ),
        "no_cross_namespace_hits": not cross_namespace,
    }
    calibration_go = role == "calibration" and all(calibration_checks.values())
    return {
        "schema_version": WORKLOAD_QUALITY_SCHEMA_VERSION,
        "analysis_only": True,
        "point_id": manifest["point_id"],
        "role": role,
        "input": {
            "trace_sha256": manifest["trace_sha256"],
            "request_count": len(rows),
            "capacity_bytes": capacity,
        },
        "headroom": headroom,
        "namespace_integrity": {
            "cross_namespace_hash_count": len(cross_namespace),
            "cross_namespace_hashes": cross_namespace[:16],
        },
        "gates": {
            "applies_to_calibration": role == "calibration",
            "thresholds": {
                "continuous_prefix_headroom_pp": CALIBRATION_PREFIX_HEADROOM_PP,
                "replacement_count": MIN_REPLACEMENTS,
                "recalled_eviction_count": MIN_RECALLED_EVICTIONS,
                "prefix_break_recall_count": MIN_PREFIX_BREAK_RECALLS,
                "non_lru_decision_count": MIN_NON_LRU_DECISIONS,
            },
            "required_phase_positive": required_phase_positive,
            "checks": calibration_checks,
            "calibration_go": calibration_go,
        },
        "claim_boundary": {
            "analysis_only": True,
            "future_control": True,
            "continuous_prefix_mathematical_upper_bound": False,
            "policy_execution": False,
            "native_performance": False,
            "heldout": False,
        },
    }


def write_workload_quality(
    *,
    trace_path: Path,
    manifest_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    report = build_workload_quality(load_jsonl(trace_path), load_json(manifest_path))
    write_json(output_path, report)
    return {
        "quality": str(output_path),
        "point_id": report["point_id"],
        "calibration_go": report["gates"]["calibration_go"],
    }


__all__ = ["build_workload_quality", "write_workload_quality"]
