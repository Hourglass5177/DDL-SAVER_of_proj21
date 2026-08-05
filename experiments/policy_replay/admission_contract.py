"""Isolated schemas for analysis-only incoming-admission experiments.

These contracts intentionally do not extend ``saver.policy-decision-trace.v1``
or ``saver.policy-evaluation.v1``.  Frozen replacement-policy artifacts remain
valid without being regenerated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .contracts import ContractError


ADMISSION_EVALUATION_SCHEMA_VERSION = (
    "saver.analysis-prefix-admission-evaluation.v1"
)
ADMISSION_ADJUDICATION_SCHEMA_VERSION = (
    "saver.analysis-prefix-admission-adjudication.v1"
)
ADMISSION_RUN_SCHEMA_VERSION = "saver.analysis-prefix-admission-run.v1"
ADMISSION_REPLAY_MODE = "analysis-incoming-admission-bounded.v1"
ADMISSION_BASELINE_REPLAY_MODE = "logical_production_bounded"


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be an object")
    return value


def _exact(value: Mapping[str, Any], fields: set[str], label: str) -> None:
    if set(value) != fields:
        raise ContractError(f"{label} has invalid or missing fields")


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{label} must be an integer >= {minimum}")
    return value


def _number_or_none(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be numeric or null")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _sha(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lowercase SHA256")
    return value


def _validate_segment(value: Any, label: str) -> None:
    segment = _object(value, label)
    _exact(
        segment,
        {
            "request_count",
            "eligible_prefix_tokens",
            "ordinary_hit_tokens",
            "continuous_prefix_hit_tokens",
            "ordinary_hit_rate",
            "continuous_prefix_hit_rate",
        },
        label,
    )
    request_count = _integer(segment["request_count"], f"{label} request_count")
    eligible = _integer(
        segment["eligible_prefix_tokens"], f"{label} eligible tokens"
    )
    ordinary = _integer(
        segment["ordinary_hit_tokens"], f"{label} ordinary hits"
    )
    continuous = _integer(
        segment["continuous_prefix_hit_tokens"],
        f"{label} continuous hits",
    )
    if ordinary > eligible or continuous > ordinary:
        raise ContractError(f"{label} hit counts do not close")
    expected_ordinary = ordinary / eligible if eligible else None
    expected_continuous = continuous / eligible if eligible else None
    for field, expected in (
        ("ordinary_hit_rate", expected_ordinary),
        ("continuous_prefix_hit_rate", expected_continuous),
    ):
        actual = _number_or_none(segment[field], f"{label} {field}")
        if actual != expected:
            raise ContractError(f"{label} {field} does not close")
    if eligible == 0 and request_count != 0:
        raise ContractError(f"{label} has requests without eligible tokens")


def validate_admission_evaluation(value: Any) -> None:
    report = _object(value, "admission evaluation")
    _exact(
        report,
        {"schema_version", "identity", "metrics", "policy_state", "qualification"},
        "admission evaluation",
    )
    if report["schema_version"] != ADMISSION_EVALUATION_SCHEMA_VERSION:
        raise ContractError("admission evaluation schema is unsupported")
    identity = _object(report["identity"], "admission identity")
    _exact(
        identity,
        {
            "access_stream_sha256",
            "access_manifest_sha256",
            "geometry_sha256",
            "policy_source_sha256",
            "decision_semantic_sha256",
            "policy_id",
            "scoring_contract",
            "trace_role",
            "admission_replay_mode",
            "baseline_replay_mode",
            "capacity_bytes",
        },
        "admission identity",
    )
    for field in (
        "access_stream_sha256",
        "access_manifest_sha256",
        "geometry_sha256",
        "policy_source_sha256",
        "decision_semantic_sha256",
    ):
        _sha(identity[field], f"admission identity {field}")
    if identity["trace_role"] != "calibration":
        raise ContractError("admission evaluation accepts calibration only")
    if identity["admission_replay_mode"] != ADMISSION_REPLAY_MODE:
        raise ContractError("admission replay mode is invalid")
    if identity["baseline_replay_mode"] != ADMISSION_BASELINE_REPLAY_MODE:
        raise ContractError("admission baseline replay mode is invalid")
    _integer(identity["capacity_bytes"], "admission capacity", minimum=1)
    for field in ("policy_id", "scoring_contract"):
        if not isinstance(identity[field], str) or not identity[field]:
            raise ContractError(f"admission identity {field} is invalid")

    metrics = _object(report["metrics"], "admission metrics")
    _exact(
        metrics,
        {
            "overall",
            "by_phase",
            "by_scenario",
            "admission",
            "decision_timing",
            "policy_overhead",
        },
        "admission metrics",
    )
    _validate_segment(metrics["overall"], "admission overall")
    for collection_name in ("by_phase", "by_scenario"):
        collection = _object(metrics[collection_name], f"admission {collection_name}")
        for name, segment in collection.items():
            if not isinstance(name, str) or not name:
                raise ContractError(f"admission {collection_name} name is invalid")
            _validate_segment(segment, f"admission {collection_name} {name}")

    admission = _object(metrics["admission"], "admission action metrics")
    required_action_fields = {
        "event_count",
        "logical_hits",
        "logical_misses",
        "capacity_conflicts",
        "admit_count",
        "reject_count",
        "conflict_admit_count",
        "no_conflict_admit_count",
        "adaptive_admit_count",
        "adaptive_reject_count",
        "fallback_count",
        "evicted_bytes",
        "final_resident_bytes",
        "final_resident_count",
        "max_candidate_window",
        "reason_counts",
        "adaptive_decisions_by_scenario",
        "max_request_tokens",
    }
    _exact(admission, required_action_fields, "admission action metrics")
    for field in required_action_fields - {
        "reason_counts",
        "adaptive_decisions_by_scenario",
    }:
        _integer(admission[field], f"admission action {field}")
    if admission["admit_count"] + admission["reject_count"] != admission["logical_misses"]:
        raise ContractError("admission actions do not close logical misses")
    if admission["capacity_conflicts"] != (
        admission["conflict_admit_count"] + admission["reject_count"]
    ):
        raise ContractError("admission conflict actions do not close")
    if admission["no_conflict_admit_count"] + admission["conflict_admit_count"] != admission["admit_count"]:
        raise ContractError("admission admits do not close")
    if admission["max_candidate_window"] > 64:
        raise ContractError("admission candidate window exceeds 64")
    for field in ("reason_counts", "adaptive_decisions_by_scenario"):
        counts = _object(admission[field], f"admission {field}")
        for name, count in counts.items():
            if not isinstance(name, str) or not name:
                raise ContractError(f"admission {field} key is invalid")
            _integer(count, f"admission {field} count")

    for timing_name in ("decision_timing", "policy_overhead"):
        timing = _object(metrics[timing_name], f"admission {timing_name}")
        _exact(
            timing,
            {"scope", "count", "sum_ns", "mean_ns", "p50_ns", "p95_ns", "p99_ns"},
            f"admission {timing_name}",
        )
        if not isinstance(timing["scope"], str) or not timing["scope"]:
            raise ContractError(f"admission {timing_name} scope is invalid")
        count = _integer(timing["count"], f"admission {timing_name} count")
        total = _integer(timing["sum_ns"], f"admission {timing_name} sum")
        expected_mean = total / count if count else None
        if _number_or_none(timing["mean_ns"], f"admission {timing_name} mean") != expected_mean:
            raise ContractError(f"admission {timing_name} mean does not close")
        for field in ("p50_ns", "p95_ns", "p99_ns"):
            percentile = _number_or_none(
                timing[field], f"admission {timing_name} {field}"
            )
            if (count == 0) != (percentile is None):
                raise ContractError(f"admission {timing_name} percentile availability differs")

    state = _object(report["policy_state"], "admission policy state")
    if state.get("analysis_only") is not True:
        raise ContractError("admission policy state must remain analysis-only")
    for field, maximum in (
        ("resident_count", 455),
        ("eviction_ghost_count", 512),
        ("rejection_ghost_count", 512),
        ("recent_history_count", 4096),
        ("pending_observation_count", 2048),
    ):
        if _integer(state.get(field), f"admission state {field}") > maximum:
            raise ContractError(f"admission state {field} exceeds its hard cap")
    if state.get("pending_plan_id") is not None or state.get("pending_generation_count") != 0:
        raise ContractError("admission policy state is not terminally closed")

    qualification = _object(report["qualification"], "admission qualification")
    _exact(
        qualification,
        {
            "analysis_only",
            "oracle_policy",
            "repository_clean",
            "fallback_free",
            "streaming_summary_only",
            "heldout_authorized",
            "native_ab_authorized",
        },
        "admission qualification",
    )
    for field in qualification:
        if not isinstance(qualification[field], bool):
            raise ContractError(f"admission qualification {field} must be boolean")
    if qualification["analysis_only"] is not True or qualification["streaming_summary_only"] is not True:
        raise ContractError("admission qualification boundary is invalid")
    if qualification["heldout_authorized"] or qualification["native_ab_authorized"]:
        raise ContractError("admission evaluation cannot authorize external runs")


__all__ = [
    "ADMISSION_ADJUDICATION_SCHEMA_VERSION",
    "ADMISSION_BASELINE_REPLAY_MODE",
    "ADMISSION_EVALUATION_SCHEMA_VERSION",
    "ADMISSION_REPLAY_MODE",
    "ADMISSION_RUN_SCHEMA_VERSION",
    "validate_admission_evaluation",
]
