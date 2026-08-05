"""Pre-registered Signal/Fast gates for the structural prefix ranker."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .authority import validate_baseline_performance_authority
from .contracts import (
    ContractError,
    validate_access_event,
    validate_decision_trace,
    validate_policy_evaluation,
)


STRUCTURAL_ADJUDICATION_SCHEMA_VERSION = (
    "saver.structural-signal-adjudication.v1"
)
STRUCTURAL_HIGH_PRESSURE_PHASES = ("shift", "adapt", "recall")
STRUCTURAL_OVERALL_GAIN_MIN_PP = 0.50
STRUCTURAL_HIGH_PRESSURE_GAIN_MIN_PP = 1.00
STRUCTURAL_DENSE_FEEDBACK_MIN = 1_000
STRUCTURAL_SCENARIO_COUNT = 6
STRUCTURAL_SCENARIO_COVERAGE_MIN = 4
STRUCTURAL_SCENARIO_NONREGRESSION_MIN = 4
STRUCTURAL_SCENARIO_MAX_LOSS_PP = 0.25
STRUCTURAL_NET_SAVING_MIN_LRU_RATIO = 0.90
STRUCTURAL_DECISION_P95_MAX_LRU_RATIO = 3.0
EXTERNAL_LOGICAL_COST_PROXY_SCHEMA_VERSION = (
    "saver.structural-external-logical-cost-proxy.v1"
)
_ADAPTIVE_REASON = "adaptive_prefix_survival_lowest_value"
_EXTERNAL_PROXY_EXPRESSION = (
    "continuous_prefix_hit_tokens / block_tokens * "
    "(recompute_p50_us_per_block - cpu_load_p50_us_per_block) "
    "- decision_total_wall_sum_ns / 1000"
)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _segment_rate(
    evaluation: Mapping[str, Any],
    *,
    phases: Sequence[str],
) -> float:
    by_phase = evaluation["metrics"]["by_phase"]
    missing = set(phases) - set(by_phase)
    if missing:
        raise ContractError(
            f"structural high-pressure phases are missing: {sorted(missing)}"
        )
    eligible = sum(int(by_phase[name]["eligible_prefix_tokens"]) for name in phases)
    continuous = sum(
        int(by_phase[name]["continuous_prefix_hit_tokens"]) for name in phases
    )
    if eligible <= 0:
        raise ContractError("structural high-pressure slice has no eligible tokens")
    return continuous / eligible


def _current_total_wall(
    evaluation: Mapping[str, Any],
) -> tuple[int, float] | None:
    timing = evaluation["metrics"].get("decision_timing")
    if not isinstance(timing, Mapping) or timing.get("scope") != "decision_total_wall":
        return None
    total = _finite_number(timing["sum_ns"], "structural decision total-wall sum")
    p95_value = timing["p95_ns"]
    if p95_value is None:
        return None
    p95 = _finite_number(p95_value, "structural decision total-wall P95")
    if total <= 0.0 or p95 <= 0.0:
        return None
    return int(timing["sum_ns"]), p95


def _sha(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lowercase SHA256")
    return value


def _external_proxy_net(
    proxy: Mapping[str, Any],
    *,
    candidate_evaluation: Mapping[str, Any],
    candidate_total_wall_sum_ns: int,
) -> float:
    if not isinstance(proxy, Mapping) or set(proxy) != {
        "schema_version",
        "scope",
        "source",
        "identity",
        "formula",
        "claim_boundary",
    }:
        raise ContractError("structural candidate external proxy has an invalid shape")
    if proxy["schema_version"] != EXTERNAL_LOGICAL_COST_PROXY_SCHEMA_VERSION:
        raise ContractError("structural candidate external proxy schema is unsupported")
    if proxy["scope"] != "external_logical_proxy_not_native_performance":
        raise ContractError("structural candidate external proxy scope is invalid")

    source = proxy["source"]
    if not isinstance(source, Mapping) or set(source) != {
        "cost_profile_sha256",
        "cost_samples_sha256",
        "cost_profile_commit",
        "candidate_repository_commit",
        "commit_equality_exempted",
    }:
        raise ContractError("structural candidate external proxy source is invalid")
    _sha(source["cost_profile_sha256"], "structural external cost profile")
    _sha(source["cost_samples_sha256"], "structural external cost samples")
    for field in ("cost_profile_commit", "candidate_repository_commit"):
        if not isinstance(source[field], str) or not source[field]:
            raise ContractError(
                f"structural candidate external proxy {field} is invalid"
            )
    if source["commit_equality_exempted"] is not True:
        raise ContractError(
            "structural candidate external proxy must expose commit exemption"
        )

    identity = proxy["identity"]
    if not isinstance(identity, Mapping) or set(identity) != {
        "model_id",
        "model_revision",
        "tokenizer_sha256",
        "geometry_sha256",
        "block_tokens",
        "context_tokens",
    }:
        raise ContractError("structural candidate external proxy identity is invalid")
    for field in ("model_id", "model_revision"):
        if not isinstance(identity[field], str) or not identity[field]:
            raise ContractError(
                f"structural candidate external proxy {field} is invalid"
            )
    _sha(identity["tokenizer_sha256"], "structural external tokenizer")
    _sha(identity["geometry_sha256"], "structural external geometry")
    for field in ("block_tokens", "context_tokens"):
        if (
            isinstance(identity[field], bool)
            or not isinstance(identity[field], int)
            or identity[field] <= 0
        ):
            raise ContractError(
                f"structural candidate external proxy {field} must be positive"
            )
    if identity["geometry_sha256"] != candidate_evaluation["identity"][
        "geometry_sha256"
    ]:
        raise ContractError(
            "structural candidate external proxy geometry differs from evaluation"
        )

    formula = proxy["formula"]
    formula_fields = {
        "expression",
        "continuous_prefix_hit_tokens",
        "recompute_p50_us_per_block",
        "cpu_load_p50_us_per_block",
        "avoided_recompute_us",
        "cpu_load_us",
        "decision_total_wall_sum_ns",
        "decision_total_wall_us",
        "net_prefix_saved_us",
    }
    if not isinstance(formula, Mapping) or set(formula) != formula_fields:
        raise ContractError("structural candidate external proxy formula is invalid")
    if formula["expression"] != _EXTERNAL_PROXY_EXPRESSION:
        raise ContractError(
            "structural candidate external proxy expression is unsupported"
        )
    continuous_tokens = formula["continuous_prefix_hit_tokens"]
    if (
        isinstance(continuous_tokens, bool)
        or not isinstance(continuous_tokens, int)
        or continuous_tokens < 0
        or continuous_tokens
        != candidate_evaluation["metrics"]["overall"][
            "continuous_prefix_hit_tokens"
        ]
    ):
        raise ContractError(
            "structural candidate external proxy continuous tokens differ"
        )
    total_wall_sum = formula["decision_total_wall_sum_ns"]
    if (
        isinstance(total_wall_sum, bool)
        or not isinstance(total_wall_sum, int)
        or total_wall_sum != candidate_total_wall_sum_ns
    ):
        raise ContractError(
            "structural candidate external proxy total-wall sum differs"
        )
    recompute_p50 = _finite_number(
        formula["recompute_p50_us_per_block"],
        "structural external recompute P50",
    )
    cpu_load_p50 = _finite_number(
        formula["cpu_load_p50_us_per_block"],
        "structural external cpu-load P50",
    )
    if recompute_p50 < 0.0 or cpu_load_p50 < 0.0:
        raise ContractError("structural external P50 costs must be non-negative")
    expected_avoided = (
        continuous_tokens / identity["block_tokens"] * recompute_p50
    )
    expected_cpu_load = (
        continuous_tokens / identity["block_tokens"] * cpu_load_p50
    )
    expected_wall = total_wall_sum / 1_000.0
    expected_net = expected_avoided - expected_cpu_load - expected_wall
    for field, expected in (
        ("avoided_recompute_us", expected_avoided),
        ("cpu_load_us", expected_cpu_load),
        ("decision_total_wall_us", expected_wall),
        ("net_prefix_saved_us", expected_net),
    ):
        actual = _finite_number(
            formula[field], f"structural external proxy {field}"
        )
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ContractError(
                f"structural candidate external proxy {field} does not close"
            )

    if proxy["claim_boundary"] != {
        "logical_proxy_only": True,
        "native_performance": False,
        "physical_hit": False,
        "goodput_or_throughput": False,
    }:
        raise ContractError(
            "structural candidate external proxy claim boundary is invalid"
        )
    return expected_net


def build_structural_adjudication(
    *,
    access_rows: Sequence[Mapping[str, Any]],
    baseline_evaluation: Mapping[str, Any],
    candidate_evaluation: Mapping[str, Any],
    candidate_decisions: Sequence[Mapping[str, Any]],
    policy_snapshot: Mapping[str, Any],
    baseline_authority_eligible: bool,
    bundle_lock_sha256: str,
    baseline_evaluation_sha256: str,
    candidate_evaluation_sha256: str,
    baseline_performance_authority: Mapping[str, Any] | None = None,
    baseline_native_claim_sanitized: bool = False,
    candidate_external_cost_proxy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply Signal gates and, when cost exists, the relaxed Fast gates."""
    validate_policy_evaluation(baseline_evaluation)
    validate_policy_evaluation(candidate_evaluation)
    validate_decision_trace(candidate_decisions)
    for row in access_rows:
        validate_access_event(row)
    if not isinstance(baseline_authority_eligible, bool):
        raise ContractError("structural baseline authority decision must be boolean")
    if not isinstance(baseline_native_claim_sanitized, bool):
        raise ContractError("structural baseline compatibility fact must be boolean")
    if baseline_performance_authority is not None:
        validate_baseline_performance_authority(baseline_performance_authority)
    for value, label in (
        (bundle_lock_sha256, "bundle lock"),
        (baseline_evaluation_sha256, "baseline evaluation"),
        (candidate_evaluation_sha256, "candidate evaluation"),
    ):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ContractError(f"structural {label} SHA is invalid")

    baseline_identity = baseline_evaluation["identity"]
    candidate_identity = candidate_evaluation["identity"]
    candidate_evaluation_no_cost = (
        candidate_identity["cost_profile_sha256"] is None
        and candidate_evaluation["metrics"]["cost"]["available"] is False
        and candidate_evaluation["metrics"]["cost"]["net_prefix_saved_us"]
        is None
    )
    if not candidate_evaluation_no_cost:
        raise ContractError("structural candidate evaluation must be no-cost")
    identity_fields = (
        "access_stream_sha256",
        "trace_role",
        "replay_mode",
        "capacity_bytes",
        "geometry_sha256",
    )
    identity_match = all(
        baseline_identity[field] == candidate_identity[field]
        for field in identity_fields
    )
    performance_cost_sha = (
        None
        if baseline_performance_authority is None
        else baseline_performance_authority["cost_profile_sha256"]
    )
    cost_identity_match = False
    if baseline_identity["policy_id"] != "lru-reference.v1":
        raise ContractError("structural baseline must be LRU")
    if candidate_identity["policy_id"] != "ghost-survival-ranker.v1":
        raise ContractError("structural candidate policy identity is invalid")

    baseline_overall = baseline_evaluation["metrics"]["overall"]
    candidate_overall = candidate_evaluation["metrics"]["overall"]
    baseline_rate = baseline_overall["continuous_prefix_hit_rate"]
    candidate_rate = candidate_overall["continuous_prefix_hit_rate"]
    if baseline_rate is None or candidate_rate is None:
        raise ContractError("structural overall continuous-prefix rate is N/A")
    overall_gain_pp = (float(candidate_rate) - float(baseline_rate)) * 100.0
    high_pressure_gain_pp = (
        _segment_rate(
            candidate_evaluation,
            phases=STRUCTURAL_HIGH_PRESSURE_PHASES,
        )
        - _segment_rate(
            baseline_evaluation,
            phases=STRUCTURAL_HIGH_PRESSURE_PHASES,
        )
    ) * 100.0

    baseline_scenarios = baseline_evaluation["metrics"]["by_scenario"]
    candidate_scenarios = candidate_evaluation["metrics"]["by_scenario"]
    if (
        set(baseline_scenarios) != set(candidate_scenarios)
        or len(baseline_scenarios) != STRUCTURAL_SCENARIO_COUNT
    ):
        raise ContractError("structural comparison requires the same six scenarios")
    scenario_deltas_pp: dict[str, float] = {}
    for name in sorted(baseline_scenarios):
        baseline_scenario_rate = baseline_scenarios[name][
            "continuous_prefix_hit_rate"
        ]
        candidate_scenario_rate = candidate_scenarios[name][
            "continuous_prefix_hit_rate"
        ]
        if baseline_scenario_rate is None or candidate_scenario_rate is None:
            raise ContractError(f"structural scenario {name} rate is N/A")
        scenario_deltas_pp[name] = (
            float(candidate_scenario_rate) - float(baseline_scenario_rate)
        ) * 100.0
    nonregression_count = sum(value >= 0.0 for value in scenario_deltas_pp.values())
    maximum_loss_pp = max(0.0, -min(scenario_deltas_pp.values()))

    scenario_by_event: dict[int, str] = {}
    for row in access_rows:
        scenario = str(row["metadata"].get("scenario", "unknown"))
        if scenario not in candidate_scenarios:
            raise ContractError("structural access scenario differs from evaluation")
        scenario_by_event[int(row["event_seq"])] = scenario
    adaptive_by_scenario: Counter[str] = Counter()
    scored_window_bounded = True
    for decision in candidate_decisions:
        score_count = len(decision["candidate_scores"])
        selected = set(decision["selected_logical_ids"])
        scored = set(decision["candidate_scores"])
        scored_window_bounded = (
            scored_window_bounded
            and score_count <= 64
            and bool(selected)
            and selected <= scored
        )
        if decision["reason"] == _ADAPTIVE_REASON:
            adaptive_by_scenario[scenario_by_event[int(decision["event_seq"])]] += 1
    adaptive_scenario_count = sum(
        adaptive_by_scenario[name] > 0 for name in candidate_scenarios
    )

    if (
        not isinstance(policy_snapshot, Mapping)
        or policy_snapshot.get("analysis_only") is not True
        or not isinstance(policy_snapshot.get("ranker"), Mapping)
    ):
        raise ContractError("structural policy snapshot is invalid")
    ranker = policy_snapshot["ranker"]
    if ranker.get("policy_id") != "ghost-survival-ranker.v1":
        raise ContractError("structural ranker snapshot identity is invalid")
    dense_updates = ranker.get("dense_feedback_updates")
    ghost_updates = ranker.get("ghost_feedback_updates")
    dropped_predictions = ranker.get("dropped_predictions")
    if (
        isinstance(dense_updates, bool)
        or not isinstance(dense_updates, int)
        or dense_updates < 0
        or isinstance(ghost_updates, bool)
        or not isinstance(ghost_updates, int)
        or ghost_updates < 0
        or isinstance(dropped_predictions, bool)
        or not isinstance(dropped_predictions, int)
        or dropped_predictions < 0
    ):
        raise ContractError("structural feedback counters are invalid")

    candidate_total_wall = _current_total_wall(candidate_evaluation)
    candidate_total_wall_available = candidate_total_wall is not None
    candidate_total_wall_sum = (
        None if candidate_total_wall is None else candidate_total_wall[0]
    )
    candidate_p95 = (
        None if candidate_total_wall is None else candidate_total_wall[1]
    )
    if candidate_external_cost_proxy is not None:
        if baseline_performance_authority is None:
            raise ContractError(
                "structural semantic adjudication must not receive external cost"
            )
        if candidate_total_wall_sum is None:
            raise ContractError(
                "structural external proxy requires current total-wall timing"
            )
        candidate_net = _external_proxy_net(
            candidate_external_cost_proxy,
            candidate_evaluation=candidate_evaluation,
            candidate_total_wall_sum_ns=candidate_total_wall_sum,
        )
        cost_identity_match = (
            candidate_external_cost_proxy["source"]["cost_profile_sha256"]
            == performance_cost_sha
        )
    else:
        candidate_net = None
    if baseline_performance_authority is None:
        baseline_total_wall_sum = None
        baseline_p95 = None
        baseline_net = None
    else:
        baseline_total_wall_sum = baseline_performance_authority[
            "decision_total_wall_sum_ns"
        ]
        baseline_p95 = float(
            baseline_performance_authority["decision_total_wall_p95_ns"]
        )
        baseline_net = float(
            baseline_performance_authority["net_prefix_saved_us"]
        )
    net_ratio = (
        candidate_net / baseline_net
        if candidate_net is not None
        and baseline_net is not None
        and baseline_net > 0.0
        else None
    )
    p95_ratio = (
        candidate_p95 / baseline_p95
        if candidate_p95 is not None
        and baseline_p95 is not None
        and baseline_p95 > 0.0
        else None
    )

    signal_gates = {
        "baseline_authority_eligible": baseline_authority_eligible,
        "identity_match": identity_match,
        "calibration_only": candidate_identity["trace_role"] == "calibration",
        "candidate_repository_clean": candidate_evaluation["qualification"][
            "repository_clean"
        ],
        "candidate_non_oracle": not bool(
            candidate_evaluation["qualification"]["oracle_policy"]
        ),
        "fallback_free": candidate_evaluation["metrics"]["fallback_count"] == 0,
        "scored_window_at_most_64": scored_window_bounded,
        "overall_continuous_gain_at_least_0_50pp": (
            overall_gain_pp >= STRUCTURAL_OVERALL_GAIN_MIN_PP
        ),
        "high_pressure_continuous_gain_at_least_1_00pp": (
            high_pressure_gain_pp >= STRUCTURAL_HIGH_PRESSURE_GAIN_MIN_PP
        ),
        "dense_feedback_at_least_1000": (
            dense_updates >= STRUCTURAL_DENSE_FEEDBACK_MIN
        ),
        "adaptive_pressure_covers_at_least_4_scenarios": (
            adaptive_scenario_count >= STRUCTURAL_SCENARIO_COVERAGE_MIN
        ),
        "at_least_4_scenarios_nonregressive": (
            nonregression_count >= STRUCTURAL_SCENARIO_NONREGRESSION_MIN
        ),
        "maximum_scenario_loss_at_most_0_25pp": (
            maximum_loss_pp <= STRUCTURAL_SCENARIO_MAX_LOSS_PP
        ),
    }
    signal_go = all(signal_gates.values())
    fast_gates = {
        "signal_go": signal_go,
        "candidate_semantic_stable": candidate_evaluation["qualification"][
            "semantic_stable"
        ],
        "candidate_evaluation_no_cost": candidate_evaluation_no_cost,
        "cost_identity_match": cost_identity_match,
        "performance_authority_available": (
            baseline_performance_authority is not None
        ),
        "candidate_total_wall_available": candidate_total_wall_available,
        "cost_available": candidate_net is not None,
        "absolute_net_saving_positive": (
            candidate_net is not None and candidate_net > 0.0
        ),
        "net_saving_at_least_90pct_of_lru": (
            net_ratio is not None
            and net_ratio >= STRUCTURAL_NET_SAVING_MIN_LRU_RATIO
        ),
        "decision_p95_at_most_3x_lru": (
            p95_ratio is not None
            and p95_ratio <= STRUCTURAL_DECISION_P95_MAX_LRU_RATIO
        ),
    }
    fast_go = all(fast_gates.values())
    report = {
        "schema_version": STRUCTURAL_ADJUDICATION_SCHEMA_VERSION,
        "identity": {
            "bundle_lock_sha256": bundle_lock_sha256,
            "baseline_evaluation_sha256": baseline_evaluation_sha256,
            "candidate_evaluation_sha256": candidate_evaluation_sha256,
            "trace_role": candidate_identity["trace_role"],
            "candidate_policy_id": candidate_identity["policy_id"],
            "high_pressure_phases": list(STRUCTURAL_HIGH_PRESSURE_PHASES),
            "baseline_performance_source_authority_sha256": (
                None
                if baseline_performance_authority is None
                else baseline_performance_authority[
                    "source_authority_sha256"
                ]
            ),
            "baseline_performance_cost_profile_sha256": performance_cost_sha,
            "candidate_cost_profile_sha256": candidate_identity[
                "cost_profile_sha256"
            ],
            "candidate_external_cost_profile_sha256": (
                None
                if candidate_external_cost_proxy is None
                else candidate_external_cost_proxy["source"][
                    "cost_profile_sha256"
                ]
            ),
            "candidate_decision_timing_scope": candidate_evaluation[
                "metrics"
            ].get(
                "decision_timing",
                {"scope": "select_wall_legacy_fallback"},
            )["scope"],
        },
        "thresholds": {
            "overall_gain_min_pp": STRUCTURAL_OVERALL_GAIN_MIN_PP,
            "high_pressure_gain_min_pp": STRUCTURAL_HIGH_PRESSURE_GAIN_MIN_PP,
            "dense_feedback_min": STRUCTURAL_DENSE_FEEDBACK_MIN,
            "scenario_coverage_min": STRUCTURAL_SCENARIO_COVERAGE_MIN,
            "scenario_nonregression_min": STRUCTURAL_SCENARIO_NONREGRESSION_MIN,
            "scenario_max_loss_pp": STRUCTURAL_SCENARIO_MAX_LOSS_PP,
            "net_saving_min_lru_ratio": STRUCTURAL_NET_SAVING_MIN_LRU_RATIO,
            "decision_p95_max_lru_ratio": STRUCTURAL_DECISION_P95_MAX_LRU_RATIO,
        },
        "measurements": {
            "overall_continuous_gain_pp": overall_gain_pp,
            "high_pressure_continuous_gain_pp": high_pressure_gain_pp,
            "scenario_deltas_pp": scenario_deltas_pp,
            "nonregression_scenario_count": nonregression_count,
            "maximum_scenario_loss_pp": maximum_loss_pp,
            "dense_feedback_updates": dense_updates,
            "ghost_feedback_updates": ghost_updates,
            "dropped_predictions": dropped_predictions,
            "adaptive_decision_count": sum(adaptive_by_scenario.values()),
            "adaptive_decisions_by_scenario": {
                name: adaptive_by_scenario[name]
                for name in sorted(candidate_scenarios)
            },
            "adaptive_scenario_count": adaptive_scenario_count,
            "baseline_decision_total_wall_sum_ns": baseline_total_wall_sum,
            "baseline_decision_total_wall_p95_ns": baseline_p95,
            "candidate_decision_total_wall_sum_ns": candidate_total_wall_sum,
            "candidate_decision_total_wall_p95_ns": candidate_p95,
            "baseline_net_prefix_saved_us": baseline_net,
            "candidate_net_prefix_saved_us": candidate_net,
            "candidate_net_saving_lru_ratio": net_ratio,
            "decision_p95_lru_ratio": p95_ratio,
        },
        "baseline_legacy": {
            "cost_profile_sha256": baseline_identity["cost_profile_sha256"],
            "decision_timing_scope": baseline_evaluation["metrics"].get(
                "decision_timing",
                {"scope": "select_wall_legacy_fallback"},
            )["scope"],
            "native_candidate_eligible_claim_sanitized": (
                baseline_native_claim_sanitized
            ),
            "cost_profile_override_applied": (
                baseline_performance_authority is not None
            ),
            "cost_profile_differs_from_performance_authority": (
                baseline_performance_authority is not None
                and baseline_identity["cost_profile_sha256"]
                != performance_cost_sha
            ),
        },
        "candidate_external_proxy": (
            None
            if candidate_external_cost_proxy is None
            else dict(candidate_external_cost_proxy)
        ),
        "gates": {
            "signal": signal_gates,
            "fast": fast_gates,
        },
        "decision": {
            "signal_go": signal_go,
            "fast_go": fast_go,
            "heldout_authorized": False,
            "native_ab_authorized": False,
        },
    }
    return report


__all__ = [
    "STRUCTURAL_ADJUDICATION_SCHEMA_VERSION",
    "STRUCTURAL_HIGH_PRESSURE_PHASES",
    "build_structural_adjudication",
]
