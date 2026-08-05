"""Isolated Fast gate for the analysis-only prefix-admission candidate."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from src.saver.scoring.prefix_admission import PREFIX_ADMISSION_POLICY_ID

from .admission_contract import (
    ADMISSION_ADJUDICATION_SCHEMA_VERSION,
    validate_admission_evaluation,
)
from .authority import validate_baseline_performance_authority
from .contracts import ContractError, validate_policy_evaluation


ADMISSION_HIGH_PRESSURE_PHASES = ("shift", "adapt", "recall")
ADMISSION_OVERALL_GAIN_MIN_PP = 0.50
ADMISSION_HIGH_PRESSURE_GAIN_MIN_PP = 1.00
ADMISSION_SCENARIO_COUNT = 6
ADMISSION_SCENARIO_NONREGRESSION_MIN = 4
ADMISSION_SCENARIO_MAX_LOSS_PP = 0.25
ADMISSION_NET_SAVING_MIN_LRU_RATIO = 0.90
ADMISSION_DECISION_P95_MAX_LRU_RATIO = 3.0
ADMISSION_EXTERNAL_COST_PROXY_SCHEMA_VERSION = (
    "saver.analysis-prefix-admission-external-cost-proxy.v1"
)


def _rate(evaluation: Mapping[str, Any], phases: Sequence[str]) -> float:
    segments = evaluation["metrics"]["by_phase"]
    missing = set(phases) - set(segments)
    if missing:
        raise ContractError(
            f"admission high-pressure phases are missing: {sorted(missing)}"
        )
    eligible = sum(int(segments[name]["eligible_prefix_tokens"]) for name in phases)
    continuous = sum(
        int(segments[name]["continuous_prefix_hit_tokens"]) for name in phases
    )
    if eligible <= 0:
        raise ContractError("admission high-pressure slice has no eligible tokens")
    return continuous / eligible


def build_admission_external_cost_proxy(
    *,
    candidate_evaluation: Mapping[str, Any],
    cost_profile_sha256: str,
    cost_samples_sha256: str,
    cost_profile_commit: str,
    candidate_repository_commit: str,
    block_tokens: int,
    recompute_p50_us_per_block: float,
    cpu_load_p50_us_per_block: float,
) -> dict[str, Any]:
    """Apply frozen action costs without contaminating the candidate schema."""
    validate_admission_evaluation(candidate_evaluation)
    for value, label in (
        (cost_profile_sha256, "cost profile"),
        (cost_samples_sha256, "cost samples"),
    ):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ContractError(f"admission {label} SHA is invalid")
    if type(block_tokens) is not int or block_tokens <= 0:
        raise ContractError("admission cost block size is invalid")
    for value, label in (
        (recompute_p50_us_per_block, "recompute P50"),
        (cpu_load_p50_us_per_block, "CPU-load P50"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ContractError(f"admission {label} is invalid")
    continuous = int(
        candidate_evaluation["metrics"]["overall"][
            "continuous_prefix_hit_tokens"
        ]
    )
    policy_wall_ns = int(
        candidate_evaluation["metrics"]["policy_overhead"]["sum_ns"]
    )
    avoided = continuous / block_tokens * float(recompute_p50_us_per_block)
    cpu_load = continuous / block_tokens * float(cpu_load_p50_us_per_block)
    policy_wall_us = policy_wall_ns / 1_000.0
    net = avoided - cpu_load - policy_wall_us
    return {
        "schema_version": ADMISSION_EXTERNAL_COST_PROXY_SCHEMA_VERSION,
        "scope": "external_logical_proxy_not_native_performance",
        "source": {
            "cost_profile_sha256": cost_profile_sha256,
            "cost_samples_sha256": cost_samples_sha256,
            "cost_profile_commit": cost_profile_commit,
            "candidate_repository_commit": candidate_repository_commit,
            "commit_equality_exempted": True,
        },
        "formula": {
            "continuous_prefix_hit_tokens": continuous,
            "block_tokens": block_tokens,
            "recompute_p50_us_per_block": float(recompute_p50_us_per_block),
            "cpu_load_p50_us_per_block": float(cpu_load_p50_us_per_block),
            "avoided_recompute_us": avoided,
            "cpu_load_us": cpu_load,
            "policy_total_wall_sum_ns": policy_wall_ns,
            "policy_total_wall_us": policy_wall_us,
            "net_prefix_saved_us": net,
        },
        "claim_boundary": {
            "logical_proxy_only": True,
            "native_performance": False,
            "physical_hit": False,
            "goodput_or_throughput": False,
        },
    }


def _proxy_net(
    proxy: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any],
    expected_cost_sha256: str,
) -> float:
    if proxy.get("schema_version") != ADMISSION_EXTERNAL_COST_PROXY_SCHEMA_VERSION:
        raise ContractError("admission external cost proxy schema is unsupported")
    if proxy.get("scope") != "external_logical_proxy_not_native_performance":
        raise ContractError("admission external cost proxy scope is invalid")
    source = proxy.get("source")
    formula = proxy.get("formula")
    if not isinstance(source, Mapping) or not isinstance(formula, Mapping):
        raise ContractError("admission external cost proxy shape is invalid")
    if source.get("cost_profile_sha256") != expected_cost_sha256:
        raise ContractError("admission external cost authority differs from LRU")
    if source.get("commit_equality_exempted") is not True:
        raise ContractError("admission external cost commit exemption is hidden")
    continuous = int(
        candidate["metrics"]["overall"]["continuous_prefix_hit_tokens"]
    )
    wall_ns = int(candidate["metrics"]["policy_overhead"]["sum_ns"])
    if (
        formula.get("continuous_prefix_hit_tokens") != continuous
        or formula.get("policy_total_wall_sum_ns") != wall_ns
    ):
        raise ContractError("admission external cost proxy differs from evaluation")
    block_tokens = formula.get("block_tokens")
    recompute = formula.get("recompute_p50_us_per_block")
    cpu_load = formula.get("cpu_load_p50_us_per_block")
    if (
        type(block_tokens) is not int
        or block_tokens <= 0
        or isinstance(recompute, bool)
        or not isinstance(recompute, (int, float))
        or isinstance(cpu_load, bool)
        or not isinstance(cpu_load, (int, float))
    ):
        raise ContractError("admission external cost formula is invalid")
    expected = (
        continuous / block_tokens * (float(recompute) - float(cpu_load))
        - wall_ns / 1_000.0
    )
    actual = formula.get("net_prefix_saved_us")
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(float(actual))
        or not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ContractError("admission external net cost does not close")
    if proxy.get("claim_boundary") != {
        "logical_proxy_only": True,
        "native_performance": False,
        "physical_hit": False,
        "goodput_or_throughput": False,
    }:
        raise ContractError("admission external cost claim boundary is invalid")
    return expected


def build_admission_adjudication(
    *,
    baseline_evaluation: Mapping[str, Any],
    candidate_evaluation: Mapping[str, Any],
    baseline_authority_eligible: bool,
    bundle_lock_sha256: str,
    baseline_evaluation_sha256: str,
    candidate_evaluation_sha256: str,
    baseline_performance_authority: Mapping[str, Any] | None = None,
    candidate_external_cost_proxy: Mapping[str, Any] | None = None,
    baseline_native_claim_sanitized: bool = False,
) -> dict[str, Any]:
    validate_policy_evaluation(baseline_evaluation)
    validate_admission_evaluation(candidate_evaluation)
    if baseline_performance_authority is not None:
        validate_baseline_performance_authority(baseline_performance_authority)
    if not isinstance(baseline_authority_eligible, bool):
        raise ContractError("admission baseline authority decision must be boolean")
    if baseline_evaluation["identity"]["policy_id"] != "lru-reference.v1":
        raise ContractError("admission baseline must be frozen LRU")
    if candidate_evaluation["identity"]["policy_id"] != PREFIX_ADMISSION_POLICY_ID:
        raise ContractError("admission candidate policy identity is invalid")

    baseline_identity = baseline_evaluation["identity"]
    candidate_identity = candidate_evaluation["identity"]
    identity_match = (
        baseline_identity["access_stream_sha256"]
        == candidate_identity["access_stream_sha256"]
        and baseline_identity["geometry_sha256"]
        == candidate_identity["geometry_sha256"]
        and baseline_identity["capacity_bytes"]
        == candidate_identity["capacity_bytes"]
        and baseline_identity["trace_role"] == candidate_identity["trace_role"]
        and baseline_identity["replay_mode"]
        == candidate_identity["baseline_replay_mode"]
    )
    baseline_overall = baseline_evaluation["metrics"]["overall"]
    candidate_overall = candidate_evaluation["metrics"]["overall"]
    if (
        baseline_overall["continuous_prefix_hit_rate"] is None
        or candidate_overall["continuous_prefix_hit_rate"] is None
    ):
        raise ContractError("admission overall continuous-prefix rate is N/A")
    overall_gain_pp = 100.0 * (
        float(candidate_overall["continuous_prefix_hit_rate"])
        - float(baseline_overall["continuous_prefix_hit_rate"])
    )
    high_pressure_gain_pp = 100.0 * (
        _rate(candidate_evaluation, ADMISSION_HIGH_PRESSURE_PHASES)
        - _rate(baseline_evaluation, ADMISSION_HIGH_PRESSURE_PHASES)
    )

    baseline_scenarios = baseline_evaluation["metrics"]["by_scenario"]
    candidate_scenarios = candidate_evaluation["metrics"]["by_scenario"]
    if (
        set(baseline_scenarios) != set(candidate_scenarios)
        or len(baseline_scenarios) != ADMISSION_SCENARIO_COUNT
    ):
        raise ContractError("admission comparison requires the same six scenarios")
    scenario_deltas: dict[str, float] = {}
    for name in sorted(baseline_scenarios):
        baseline_rate = baseline_scenarios[name]["continuous_prefix_hit_rate"]
        candidate_rate = candidate_scenarios[name]["continuous_prefix_hit_rate"]
        if baseline_rate is None or candidate_rate is None:
            raise ContractError(f"admission scenario {name} rate is N/A")
        scenario_deltas[name] = 100.0 * (
            float(candidate_rate) - float(baseline_rate)
        )
    nonregression_count = sum(value >= 0.0 for value in scenario_deltas.values())
    maximum_loss_pp = max(0.0, -min(scenario_deltas.values()))

    candidate_p95 = candidate_evaluation["metrics"]["decision_timing"]["p95_ns"]
    if baseline_performance_authority is None:
        baseline_net = baseline_p95 = candidate_net = net_ratio = p95_ratio = None
    else:
        baseline_net = float(baseline_performance_authority["net_prefix_saved_us"])
        baseline_p95 = float(
            baseline_performance_authority["decision_total_wall_p95_ns"]
        )
        if candidate_external_cost_proxy is None:
            candidate_net = None
        else:
            candidate_net = _proxy_net(
                candidate_external_cost_proxy,
                candidate=candidate_evaluation,
                expected_cost_sha256=baseline_performance_authority[
                    "cost_profile_sha256"
                ],
            )
        net_ratio = (
            candidate_net / baseline_net
            if candidate_net is not None and baseline_net > 0.0
            else None
        )
        p95_ratio = (
            float(candidate_p95) / baseline_p95
            if candidate_p95 is not None and baseline_p95 > 0.0
            else None
        )

    gates = {
        "baseline_authority_eligible": baseline_authority_eligible,
        "identity_match": identity_match,
        "calibration_only": candidate_identity["trace_role"] == "calibration",
        "candidate_repository_clean": candidate_evaluation["qualification"][
            "repository_clean"
        ],
        "candidate_non_oracle": not candidate_evaluation["qualification"][
            "oracle_policy"
        ],
        "fallback_free": candidate_evaluation["metrics"]["admission"][
            "fallback_count"
        ]
        == 0,
        "streaming_summary_only": candidate_evaluation["qualification"][
            "streaming_summary_only"
        ],
        "candidate_window_at_most_64": candidate_evaluation["metrics"][
            "admission"
        ]["max_candidate_window"]
        <= 64,
        "overall_continuous_gain_at_least_0_50pp": (
            overall_gain_pp >= ADMISSION_OVERALL_GAIN_MIN_PP
        ),
        "high_pressure_continuous_gain_at_least_1_00pp": (
            high_pressure_gain_pp >= ADMISSION_HIGH_PRESSURE_GAIN_MIN_PP
        ),
        "at_least_4_scenarios_nonregressive": (
            nonregression_count >= ADMISSION_SCENARIO_NONREGRESSION_MIN
        ),
        "maximum_scenario_loss_at_most_0_25pp": (
            maximum_loss_pp <= ADMISSION_SCENARIO_MAX_LOSS_PP
        ),
        "performance_authority_available": baseline_performance_authority is not None,
        "external_cost_available": candidate_net is not None,
        "absolute_net_saving_positive": candidate_net is not None and candidate_net > 0.0,
        "net_saving_at_least_90pct_of_lru": (
            net_ratio is not None and net_ratio >= ADMISSION_NET_SAVING_MIN_LRU_RATIO
        ),
        "decision_p95_at_most_3x_lru": (
            p95_ratio is not None
            and p95_ratio <= ADMISSION_DECISION_P95_MAX_LRU_RATIO
        ),
    }
    fast_go = all(gates.values())
    return {
        "schema_version": ADMISSION_ADJUDICATION_SCHEMA_VERSION,
        "identity": {
            "bundle_lock_sha256": bundle_lock_sha256,
            "baseline_evaluation_sha256": baseline_evaluation_sha256,
            "candidate_evaluation_sha256": candidate_evaluation_sha256,
            "candidate_policy_id": candidate_identity["policy_id"],
            "high_pressure_phases": list(ADMISSION_HIGH_PRESSURE_PHASES),
            "baseline_performance_source_authority_sha256": (
                None
                if baseline_performance_authority is None
                else baseline_performance_authority["source_authority_sha256"]
            ),
        },
        "thresholds": {
            "overall_gain_min_pp": ADMISSION_OVERALL_GAIN_MIN_PP,
            "high_pressure_gain_min_pp": ADMISSION_HIGH_PRESSURE_GAIN_MIN_PP,
            "scenario_nonregression_min": ADMISSION_SCENARIO_NONREGRESSION_MIN,
            "scenario_max_loss_pp": ADMISSION_SCENARIO_MAX_LOSS_PP,
            "net_saving_min_lru_ratio": ADMISSION_NET_SAVING_MIN_LRU_RATIO,
            "decision_p95_max_lru_ratio": ADMISSION_DECISION_P95_MAX_LRU_RATIO,
        },
        "measurements": {
            "overall_continuous_gain_pp": overall_gain_pp,
            "high_pressure_continuous_gain_pp": high_pressure_gain_pp,
            "scenario_deltas_pp": scenario_deltas,
            "nonregression_scenario_count": nonregression_count,
            "maximum_scenario_loss_pp": maximum_loss_pp,
            "admit_count": candidate_evaluation["metrics"]["admission"]["admit_count"],
            "reject_count": candidate_evaluation["metrics"]["admission"]["reject_count"],
            "eviction_ghost_feedback": candidate_evaluation["policy_state"][
                "eviction_ghost_feedback"
            ],
            "rejection_ghost_feedback": candidate_evaluation["policy_state"][
                "rejection_ghost_feedback"
            ],
            "baseline_net_prefix_saved_us": baseline_net,
            "candidate_net_prefix_saved_us": candidate_net,
            "candidate_net_saving_lru_ratio": net_ratio,
            "baseline_decision_total_wall_p95_ns": baseline_p95,
            "candidate_decision_total_wall_p95_ns": candidate_p95,
            "decision_p95_lru_ratio": p95_ratio,
        },
        "baseline_legacy": {
            "native_candidate_eligible_claim_sanitized": baseline_native_claim_sanitized,
            "runner_and_metric_contract_unchanged": True,
        },
        "candidate_external_proxy": (
            None
            if candidate_external_cost_proxy is None
            else dict(candidate_external_cost_proxy)
        ),
        "gates": gates,
        "decision": {
            "fast_go": fast_go,
            "heldout_authorized": False,
            "native_ab_authorized": False,
        },
    }


__all__ = [
    "ADMISSION_EXTERNAL_COST_PROXY_SCHEMA_VERSION",
    "ADMISSION_HIGH_PRESSURE_PHASES",
    "build_admission_adjudication",
    "build_admission_external_cost_proxy",
]
