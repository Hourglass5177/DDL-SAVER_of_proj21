"""External logical cost qualification for ghost-chain-survival.v1."""

from __future__ import annotations

import platform
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .chain_survival import (
    CHAIN_SURVIVAL_POLICY_ID,
    CHAIN_SURVIVAL_SIGNAL_SCHEMA_VERSION,
    EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID,
)
from .contracts import (
    ContractError,
    load_json,
    sha256_bytes,
    validate_cost_profile,
    write_json,
)


CHAIN_SURVIVAL_NET_FAST_SCHEMA_VERSION = (
    "saver.analysis-ghost-chain-survival-net-fast.v1"
)
MAX_DECISION_P95_RATIO = 3.0


def _execution_identity(argv: Sequence[str]) -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
        dirty = True
    return {
        "repository": {"commit": commit, "dirty": dirty},
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "argv": list(argv),
    }


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be numeric")
    result = float(value)
    if result <= 0:
        raise ContractError(f"{label} must be positive")
    return result


def build_chain_survival_net_fast(
    signal: Mapping[str, Any],
    cost_profile: Mapping[str, Any],
    *,
    cost_profile_sha256: str,
    recorded_argv: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply one frozen external action-cost proxy without rerunning LRU."""
    if signal.get("schema_version") != CHAIN_SURVIVAL_SIGNAL_SCHEMA_VERSION:
        raise ContractError("chain-survival Signal schema mismatch")
    signal_policy_id = signal.get("identity", {}).get("policy_id")
    if signal_policy_id not in {
        CHAIN_SURVIVAL_POLICY_ID,
        EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID,
    }:
        raise ContractError("chain-survival Signal policy identity mismatch")
    validate_cost_profile(cost_profile)

    try:
        block_tokens_values = signal["input"]["observed_block_tokens"]
        signal_gate = bool(signal["gates"]["signal_go"])
        quality_gate = bool(
            signal["baseline"]["workload_quality_calibration_go"]
        )
        baseline_tokens = int(
            signal["baseline"]["metrics"]["overall"][
                "continuous_prefix_hit_tokens"
            ]
        )
        candidate_tokens = int(
            signal["candidate"]["metrics"]["overall"][
                "continuous_prefix_hit_tokens"
            ]
        )
        candidate_select = signal["candidate"]["select_wall_elapsed_ns"]
        candidate_total = signal["candidate"][
            "decision_total_wall_elapsed_ns"
        ]
        lru_select = signal["same_context_lru_control"][
            "selector_wall_elapsed_ns"
        ]
        lru_total = signal["same_context_lru_control"][
            "comparable_decision_total_wall_elapsed_ns"
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("chain-survival Signal lacks net-Fast inputs") from exc
    if block_tokens_values != [int(cost_profile["identity"]["block_tokens"])]:
        raise ContractError("external cost block_tokens differ from Signal")
    block_tokens = block_tokens_values[0]
    recompute_p50_us = _positive_number(
        cost_profile["actions"]["recompute"]["p50_us"],
        "recompute p50_us",
    )
    cpu_load_p50_us = _positive_number(
        cost_profile["actions"]["cpu_load"]["p50_us"],
        "cpu_load p50_us",
    )
    if recompute_p50_us <= cpu_load_p50_us:
        raise ContractError("external recompute cost must exceed CPU load cost")

    candidate_select_total_us = _positive_number(
        candidate_select["total_ns"], "candidate selector total_ns"
    ) / 1_000.0
    lru_select_total_us = _positive_number(
        lru_select["total_ns"], "LRU selector total_ns"
    ) / 1_000.0
    candidate_total_p95 = _positive_number(
        candidate_total["p95_ns"], "candidate decision p95_ns"
    )
    lru_total_p95 = _positive_number(
        lru_total["p95_ns"], "LRU comparable decision p95_ns"
    )
    gross_us_per_token = (
        recompute_p50_us - cpu_load_p50_us
    ) / block_tokens
    baseline_net_us = (
        baseline_tokens * gross_us_per_token - lru_select_total_us
    )
    candidate_net_us = (
        candidate_tokens * gross_us_per_token - candidate_select_total_us
    )
    delta_tokens = candidate_tokens - baseline_tokens
    delta_gross_us = delta_tokens * gross_us_per_token
    incremental_selector_us = (
        candidate_select_total_us - lru_select_total_us
    )
    delta_net_us = candidate_net_us - baseline_net_us
    decision_p95_ratio = candidate_total_p95 / lru_total_p95
    signal_repository = signal.get("execution", {}).get("repository", {})
    execution = _execution_identity(recorded_argv)
    same_clean_commit = (
        signal_repository.get("commit")
        == execution["repository"]["commit"]
        and signal_repository.get("dirty") is False
        and execution["repository"]["dirty"] is False
    )
    checks = {
        "signal_go": signal_gate,
        "workload_quality_calibration_go": quality_gate,
        "same_clean_repository_commit": same_clean_commit,
        "fallback_free": signal["candidate"].get("fallback_count") == 0,
        "continuous_prefix_strictly_above_lru": delta_tokens > 0,
        "logical_net_strictly_above_lru": delta_net_us > 0.0,
        "decision_p95_ratio_at_most_3x": (
            decision_p95_ratio <= MAX_DECISION_P95_RATIO
        ),
    }
    return {
        "schema_version": CHAIN_SURVIVAL_NET_FAST_SCHEMA_VERSION,
        "analysis_only": True,
        "execution": execution,
        "identity": {
            "policy_id": signal_policy_id,
            "trace_sha256": signal["baseline"].get("trace_sha256"),
            "cost_profile_sha256": cost_profile_sha256,
            "cost_profile_commit": cost_profile["identity"]["commit"],
            "signal_repository_commit": signal_repository.get("commit"),
        },
        "cost_proxy": {
            "kind": "external_logical_proxy_not_native_performance",
            "block_tokens": block_tokens,
            "recompute_p50_us_per_block": recompute_p50_us,
            "cpu_load_p50_us_per_block": cpu_load_p50_us,
            "gross_saved_us_per_continuous_token": gross_us_per_token,
            "profile_context_tokens": cost_profile["identity"]["context"],
            "signal_context_is_not_rebound_to_profile": True,
        },
        "comparison": {
            "lru_replay_run_count": 0,
            "baseline_continuous_prefix_hit_tokens": baseline_tokens,
            "candidate_continuous_prefix_hit_tokens": candidate_tokens,
            "delta_continuous_prefix_hit_tokens": delta_tokens,
            "delta_gross_prefix_value_us": delta_gross_us,
            "candidate_selector_wall_us": candidate_select_total_us,
            "same_context_lru_selector_wall_us": lru_select_total_us,
            "incremental_selector_wall_us": incremental_selector_us,
            "baseline_logical_net_saved_us": baseline_net_us,
            "candidate_logical_net_saved_us": candidate_net_us,
            "delta_logical_net_saved_us": delta_net_us,
            "candidate_decision_total_p95_ns": candidate_total_p95,
            "same_context_lru_comparable_decision_p95_ns": lru_total_p95,
            "decision_total_p95_ratio": decision_p95_ratio,
        },
        "gates": {
            "checks": checks,
            "net_fast_go": all(checks.values()),
        },
        "claim_boundary": {
            "logical_cost_proxy": True,
            "native_performance": False,
            "effective_context_extension": False,
            "goodput": False,
            "heldout": False,
        },
    }


def write_chain_survival_net_fast(
    *,
    signal_path: Path,
    cost_profile_path: Path,
    output_path: Path,
    recorded_argv: Sequence[str] = (),
) -> dict[str, Any]:
    cost_profile_bytes = cost_profile_path.read_bytes()
    report = build_chain_survival_net_fast(
        load_json(signal_path),
        load_json(cost_profile_path),
        cost_profile_sha256=sha256_bytes(cost_profile_bytes),
        recorded_argv=recorded_argv,
    )
    write_json(output_path, report)
    return {
        "output": str(output_path),
        "lru_replay_run_count": 0,
        "delta_continuous_prefix_hit_tokens": report["comparison"][
            "delta_continuous_prefix_hit_tokens"
        ],
        "delta_logical_net_saved_us": report["comparison"][
            "delta_logical_net_saved_us"
        ],
        "gates": report["gates"],
    }


__all__ = [
    "CHAIN_SURVIVAL_NET_FAST_SCHEMA_VERSION",
    "build_chain_survival_net_fast",
    "write_chain_survival_net_fast",
]
