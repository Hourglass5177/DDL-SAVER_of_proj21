"""Small immutable authorities shared by policy and benchmark lanes.

These contracts deliberately wrap the existing trace/access/oracle artifacts
instead of changing their schemas.  A candidate commit is not part of the LRU
identity: only inputs that can change the baseline result invalidate it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import (
    ACCESS_STREAM_SCHEMA_VERSION,
    ORACLE_LABELS_SCHEMA_VERSION,
    ContractError,
    sha256_json,
)


BENCHMARK_BUNDLE_LOCK_SCHEMA_VERSION = "saver.benchmark-bundle-lock.v1"
BASELINE_CARRY_FORWARD_SCHEMA_VERSION = "saver.baseline-carry-forward.v2"
_SCOPES = frozenset({"semantic", "performance"})
_WORKLOAD_LANES = frozenset({"policy_replay", "native_performance"})
_TRACE_SCHEMA_VERSION = "saver.adaptive-trace.v3"
_METRIC_CONTRACTS = frozenset(
    {
        "saver.competition-metrics.v2",
        "saver.effective-context.v2",
        "saver.physical-prefix-reuse.v1",
        "saver.policy-evaluation.v1",
        "saver.serving-goodput.v2",
    }
)


def _sha(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lowercase SHA256")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{label} must be a non-empty string")
    return value


def _git_commit(value: Any, label: str) -> str:
    text = _text(value, label)
    if len(text) != 40 or any(character not in "0123456789abcdef" for character in text):
        raise ContractError(f"{label} must be a full lowercase Git commit")
    return text


def _artifact_ref(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "payload_sha256",
        "manifest_sha256",
    }:
        raise ContractError(f"{label} has an invalid artifact reference")
    return {
        "schema_version": _text(value["schema_version"], f"{label} schema"),
        "payload_sha256": _sha(value["payload_sha256"], f"{label} payload"),
        "manifest_sha256": _sha(value["manifest_sha256"], f"{label} manifest"),
    }


def build_benchmark_bundle_lock(
    *,
    producer_commit: str,
    producer_dirty: bool,
    trace: Mapping[str, Any],
    policy_access: Mapping[str, Any],
    oracle: Mapping[str, Any] | None,
    workload: Mapping[str, Any],
    metric_contracts: Sequence[str],
) -> dict[str, Any]:
    """Bind one benchmark lane without exposing oracle data to a policy."""
    lock = {
        "schema_version": BENCHMARK_BUNDLE_LOCK_SCHEMA_VERSION,
        "producer": {
            "git_commit": producer_commit,
            "git_dirty": producer_dirty,
        },
        "trace": dict(trace),
        "policy_access": dict(policy_access),
        "oracle": None if oracle is None else {**dict(oracle), "analysis_only": True},
        "workload": dict(workload),
        "metric_contracts": list(metric_contracts),
    }
    validate_benchmark_bundle_lock(lock)
    return lock


def validate_benchmark_bundle_lock(lock: Mapping[str, Any]) -> None:
    expected = {
        "schema_version",
        "producer",
        "trace",
        "policy_access",
        "oracle",
        "workload",
        "metric_contracts",
    }
    if not isinstance(lock, Mapping) or set(lock) != expected:
        raise ContractError("benchmark bundle lock has an invalid shape")
    if lock["schema_version"] != BENCHMARK_BUNDLE_LOCK_SCHEMA_VERSION:
        raise ContractError("benchmark bundle lock schema is unsupported")
    producer = lock["producer"]
    if not isinstance(producer, Mapping) or set(producer) != {
        "git_commit",
        "git_dirty",
    }:
        raise ContractError("benchmark bundle producer is invalid")
    _git_commit(producer["git_commit"], "benchmark bundle producer commit")
    if not isinstance(producer["git_dirty"], bool):
        raise ContractError("benchmark bundle producer dirty flag must be boolean")
    if producer["git_dirty"]:
        raise ContractError("benchmark bundle producer must be clean")
    trace = _artifact_ref(lock["trace"], "benchmark trace")
    policy_access = _artifact_ref(lock["policy_access"], "benchmark policy access")
    if trace["schema_version"] != _TRACE_SCHEMA_VERSION:
        raise ContractError("benchmark trace schema is not canonical")
    if policy_access["schema_version"] != ACCESS_STREAM_SCHEMA_VERSION:
        raise ContractError("benchmark policy access schema is not canonical")
    oracle = lock["oracle"]
    if oracle is not None:
        if not isinstance(oracle, Mapping) or set(oracle) != {
            "schema_version",
            "payload_sha256",
            "manifest_sha256",
            "analysis_only",
        }:
            raise ContractError("benchmark oracle reference is invalid")
        if oracle["analysis_only"] is not True:
            raise ContractError("benchmark oracle must remain analysis-only")
        _artifact_ref(
            {key: oracle[key] for key in oracle if key != "analysis_only"},
            "benchmark oracle",
        )
        if oracle["schema_version"] != ORACLE_LABELS_SCHEMA_VERSION:
            raise ContractError("benchmark oracle schema is not canonical")
    workload = lock["workload"]
    required_workload = {
        "model_id",
        "model_revision",
        "tokenizer_sha256",
        "geometry_sha256",
        "arrival_sha256",
        "resource_sha256",
        "lane",
        "argv",
        "argv_sha256",
        "capacity_bytes",
        "replay_mode",
        "workload_gpu_blocks",
    }
    if not isinstance(workload, Mapping) or set(workload) != required_workload:
        raise ContractError("benchmark workload identity is invalid")
    _text(workload["model_id"], "benchmark model")
    _text(workload["model_revision"], "benchmark model revision")
    for field in required_workload - {
        "model_id",
        "model_revision",
        "lane",
        "argv",
        "capacity_bytes",
        "replay_mode",
        "workload_gpu_blocks",
    }:
        _sha(workload[field], f"benchmark workload {field}")
    argv = workload["argv"]
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(item, str) or not item for item in argv)
        or workload["argv_sha256"] != sha256_json(argv)
    ):
        raise ContractError("benchmark workload argv binding is invalid")
    lane = workload["lane"]
    if lane not in _WORKLOAD_LANES:
        raise ContractError("benchmark workload lane is invalid")
    capacity_bytes = workload["capacity_bytes"]
    replay_mode = workload["replay_mode"]
    workload_gpu_blocks = workload["workload_gpu_blocks"]
    expected_resource_sha256 = sha256_json(
        {
            "lane": lane,
            "capacity_bytes": capacity_bytes,
            "replay_mode": replay_mode,
            "workload_gpu_blocks": workload_gpu_blocks,
        }
    )
    if workload["resource_sha256"] != expected_resource_sha256:
        raise ContractError("benchmark workload resource binding is invalid")
    capacity_values: list[int] = []
    argv_gpu_blocks: list[int] = []
    for index, item in enumerate(argv):
        if item == "--capacity-bytes" and index + 1 < len(argv):
            try:
                capacity_values.append(int(argv[index + 1]))
            except ValueError:
                pass
        elif item.startswith("--capacity-bytes="):
            try:
                capacity_values.append(int(item.split("=", 1)[1]))
            except ValueError:
                pass
        if item == "--workload-gpu-blocks" and index + 1 < len(argv):
            try:
                argv_gpu_blocks.append(int(argv[index + 1]))
            except ValueError:
                pass
        elif item.startswith("--workload-gpu-blocks="):
            try:
                argv_gpu_blocks.append(int(item.split("=", 1)[1]))
            except ValueError:
                pass
    if lane == "policy_replay":
        if (
            isinstance(capacity_bytes, bool)
            or not isinstance(capacity_bytes, int)
            or capacity_bytes <= 0
            or replay_mode != "logical_production_bounded"
            or workload_gpu_blocks is not None
            or capacity_values != [capacity_bytes]
            or argv_gpu_blocks
        ):
            raise ContractError("benchmark policy-replay resource is invalid")
    elif (
        capacity_bytes is not None
        or replay_mode is not None
        or isinstance(workload_gpu_blocks, bool)
        or not isinstance(workload_gpu_blocks, int)
        or workload_gpu_blocks <= 0
        or capacity_values
        or argv_gpu_blocks != [workload_gpu_blocks]
    ):
        raise ContractError("benchmark native-performance resource is invalid")
    metrics = lock["metric_contracts"]
    if (
        not isinstance(metrics, list)
        or not metrics
        or any(not isinstance(item, str) or not item for item in metrics)
        or len(metrics) != len(set(metrics))
        or not set(metrics) <= _METRIC_CONTRACTS
    ):
        raise ContractError("benchmark metric contracts must be unique strings")


def benchmark_bundle_lock_sha256(lock: Mapping[str, Any]) -> str:
    validate_benchmark_bundle_lock(lock)
    return sha256_json(dict(lock))


def build_baseline_carry_forward(
    *,
    scope: str,
    bundle_lock_sha256: str,
    lru_policy_sha256: str,
    runner_sha256: str,
    metric_contracts_sha256: str,
    result_sha256: str,
    environment_sha256: str | None = None,
    performance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    authority = {
        "schema_version": BASELINE_CARRY_FORWARD_SCHEMA_VERSION,
        "baseline_policy": "lru",
        "scope": scope,
        "identity": {
            "bundle_lock_sha256": bundle_lock_sha256,
            "lru_policy_sha256": lru_policy_sha256,
            "runner_sha256": runner_sha256,
            "metric_contracts_sha256": metric_contracts_sha256,
            "environment_sha256": environment_sha256,
        },
        "result_sha256": result_sha256,
        "performance": None if performance is None else dict(performance),
    }
    validate_baseline_carry_forward(authority)
    return authority


def validate_baseline_carry_forward(authority: Mapping[str, Any]) -> None:
    if not isinstance(authority, Mapping) or set(authority) != {
        "schema_version",
        "baseline_policy",
        "scope",
        "identity",
        "result_sha256",
        "performance",
    }:
        raise ContractError("baseline carry-forward authority has an invalid shape")
    if authority["schema_version"] != BASELINE_CARRY_FORWARD_SCHEMA_VERSION:
        raise ContractError("baseline carry-forward schema is unsupported")
    if authority["baseline_policy"] != "lru" or authority["scope"] not in _SCOPES:
        raise ContractError("baseline carry-forward policy or scope is invalid")
    identity = authority["identity"]
    fields = {
        "bundle_lock_sha256",
        "lru_policy_sha256",
        "runner_sha256",
        "metric_contracts_sha256",
        "environment_sha256",
    }
    if not isinstance(identity, Mapping) or set(identity) != fields:
        raise ContractError("baseline carry-forward identity is invalid")
    for field in fields - {"environment_sha256"}:
        _sha(identity[field], f"baseline {field}")
    environment = identity["environment_sha256"]
    if authority["scope"] == "performance":
        _sha(environment, "performance baseline environment")
        validate_baseline_performance_authority(authority["performance"])
    elif environment is not None:
        raise ContractError("semantic baseline must not bind an environment")
    elif authority["performance"] is not None:
        raise ContractError("semantic baseline must not bind performance authority")
    _sha(authority["result_sha256"], "baseline result")


def validate_baseline_performance_authority(
    performance: Mapping[str, Any],
) -> None:
    fields = {
        "source_authority_sha256",
        "cost_profile_sha256",
        "decision_total_wall_sum_ns",
        "decision_total_wall_p95_ns",
        "net_prefix_saved_us",
    }
    if not isinstance(performance, Mapping) or set(performance) != fields:
        raise ContractError("baseline performance authority has an invalid shape")
    _sha(
        performance["source_authority_sha256"],
        "baseline performance source authority",
    )
    _sha(
        performance["cost_profile_sha256"],
        "baseline performance cost profile",
    )
    total_wall_sum = performance["decision_total_wall_sum_ns"]
    if (
        isinstance(total_wall_sum, bool)
        or not isinstance(total_wall_sum, int)
        or total_wall_sum <= 0
    ):
        raise ContractError(
            "baseline performance decision total-wall sum must be a positive integer"
        )
    for field, label in (
        ("decision_total_wall_p95_ns", "decision total-wall P95"),
        ("net_prefix_saved_us", "net prefix saving"),
    ):
        value = performance[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ContractError(
                f"baseline performance {label} must be finite and positive"
            )


def baseline_carry_forward_eligibility(
    authority: Mapping[str, Any],
    *,
    current_identity: Mapping[str, Any],
    expected_scope: str,
) -> dict[str, Any]:
    """Return an explicit read-only carry-forward decision and mismatches."""
    validate_baseline_carry_forward(authority)
    if expected_scope not in _SCOPES:
        raise ContractError("expected baseline carry-forward scope is invalid")
    expected = authority["identity"]
    if not isinstance(current_identity, Mapping) or set(current_identity) != set(expected):
        raise ContractError("current baseline identity has an invalid shape")
    mismatches = (["scope"] if authority["scope"] != expected_scope else []) + [
        field for field in expected if current_identity[field] != expected[field]
    ]
    return {
        "eligible": not mismatches,
        "mismatches": mismatches,
        "candidate_commit_ignored": True,
    }
