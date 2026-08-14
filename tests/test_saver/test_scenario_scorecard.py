from __future__ import annotations

from copy import deepcopy

import pytest

from src.runtime.scenario_scorecard import (
    STRATEGIES,
    build_scenario_scorecard,
    build_scenario_suite_scorecard,
)


def _sweep(situation: str = "scenario-a", anchor: int = 150) -> dict:
    return {
        "schema_version": "saver.heterogeneous-capacity-sweep.v1",
        "qualification": {"valid": True, "qualified": True},
        "family": "heterogeneous-capacity-v2",
        "situation": situation,
        "anchor": anchor,
        "axis_definition": {"grid": [100, 150, 200]},
        "arm_contract": {
            "trace_fingerprint": f"trace-{situation}",
            "data_plane_fingerprint": f"plane-{situation}",
        },
        "score_windows": ["p06", "p12", "p18"],
    }


def _evidence(sweep: dict) -> dict:
    return {
        "family": sweep["family"],
        "situation": sweep["situation"],
        "anchor": sweep["anchor"],
        "grid": list(sweep["axis_definition"]["grid"]),
        "trace_fingerprint": sweep["arm_contract"]["trace_fingerprint"],
        "data_plane_fingerprint": sweep["arm_contract"]["data_plane_fingerprint"],
        "score_windows": list(sweep["score_windows"]),
    }


def _resources(cpu: float, rss: int, read: int, write: int, gpu: int) -> dict:
    return {
        "schema_version": "saver.system-resources.v1",
        "process_tree": {
            "available": True,
            "cpu_time_s": cpu,
            "cpu_cores_mean": cpu / 2,
            "rss_peak_bytes": rss,
            "rss_delta_bytes": rss // 2,
            "read_bytes": read,
            "write_bytes": write,
        },
        "gpu_process_memory": {
            "available": True,
            "memory_peak_bytes": gpu,
            "memory_delta_bytes": gpu // 2,
        },
    }


def _run_contract(arm: str, situation: str = "scenario-a") -> dict:
    contract = {
        "trace_path": f"/data/{situation}/anchor.jsonl",
        "manifest_path": f"/data/{situation}/manifest.json",
        "manifest_point_id": f"{situation}-anchor",
        "model_path": "/models/model",
        "request_rate": 3.0,
        "gpu_blocks": 160,
        "cpu_gb": 8.0,
        "ssd_gb": 16.0,
        "block_size": 16,
        "max_model_len": 4096,
        "max_concurrency": 32,
        "gpu_memory_utilization": 0.8,
        "served_model_name": "model",
        "model_route": ["model"],
        "server_arg": ["--disable-log-requests"],
        "store_admission_mode": "always",
        "regret2_selection_semantics": "v2",
        "regret2_loss_semantics": "physical_hit_cost_v3",
        "ssd_last_copy_admission": True,
        "promotion_destructive_threshold_blocks": 32,
        "expected_recovery_mode": "off",
        "expected_recovery_online_risk_budget": 0.0,
        "regret2_third_expert_prior": 0.0,
    }
    if arm == "three_expert":
        contract.update(
            expected_recovery_mode="online",
            expected_recovery_online_risk_budget=0.05,
            regret2_third_expert_prior=4.5,
        )
    return contract


def _native(
    arm: str,
    sweep: dict,
    *,
    hit_rate: float = 0.5,
    throughput: float = 100.0,
    request_throughput: float = 4.0,
    latency: float = 20.0,
    resource_values: tuple[float, int, int, int, int] = (10.0, 100, 20, 30, 40),
) -> dict:
    cpu, rss, read, write, gpu = resource_values
    contract = _run_contract(arm, sweep["situation"])
    return {
        "scenario_evidence": _evidence(sweep),
        "result": {
            "schema_version": "saver.native-run.v1",
            "policy": "lru" if arm == "lru" else "regret2",
            "run_contract": contract,
            "artifacts": {
                "trace": contract["trace_path"],
                "manifest": contract["manifest_path"],
                "result": f"/runs/{sweep['situation']}/{arm}/result.json",
            },
            "requests": {
                "failed": 0,
                "total_token_throughput": throughput,
                "request_throughput": request_throughput,
            },
            "output_qualification": {
                "required": True,
                "valid": True,
                "invalid_reasons": [],
            },
            "tier_pressure_qualification": {
                "valid": True,
                "invalid_reasons": [],
            },
            "physical_prefix_reuse": {
                "valid": True,
                "invalid_reasons": [],
                "continuous_reuse_rate": hit_rate,
                "eligible_tokens": 1000,
                "continuous_reused_tokens": int(hit_rate * 1000),
                "ordinary_reused_tokens": int(hit_rate * 1000),
                "by_phase": {
                    window: {
                        "continuous_reuse_rate": hit_rate,
                        "continuous_reused_tokens": int(hit_rate * 1000),
                    }
                    for window in sweep["score_windows"]
                },
            },
            "external_kv_access_latency_us": {
                "available": True,
                "valid": True,
                "invalid_reasons": [],
                "physical_key_token_weighted_mean": latency,
            },
            "resources": _resources(cpu, rss, read, write, gpu),
        },
    }


def _boundaries(sweep: dict) -> dict:
    evidence = _evidence(sweep)
    return {
        "lru": {
            "max_passing": 100,
            "confirmed": True,
            "scenario_evidence": deepcopy(evidence),
        },
        "two_expert": {
            "max_passing": 150,
            "confirmed": True,
            "scenario_evidence": deepcopy(evidence),
        },
        "three_expert": {
            "max_passing": 200,
            "confirmed": True,
            "scenario_evidence": deepcopy(evidence),
        },
    }


def _results(sweep: dict) -> dict:
    return {
        "lru": _native("lru", sweep, hit_rate=0.5, throughput=100, latency=20),
        "two_expert": _native(
            "two_expert", sweep, hit_rate=0.6, throughput=120, latency=30
        ),
        "three_expert": _native(
            "three_expert", sweep, hit_rate=0.75, throughput=150, latency=40
        ),
    }


def _args(situation: str = "scenario-a") -> dict:
    sweep = _sweep(situation)
    return {
        "scenario_id": situation,
        "capacity_sweep": sweep,
        "capacity_boundaries": _boundaries(sweep),
        "native_results": _results(sweep),
    }


def _build(**overrides) -> dict:
    args = _args()
    args.update(overrides)
    return build_scenario_scorecard(**args)


def test_real_native_schema_adapts_capacity_arms_and_preserves_five_metrics() -> None:
    scorecard = _build()

    assert scorecard["qualification"]["valid"] is True
    assert scorecard["anchor"] == 150
    assert scorecard["effective_context"] == {
        "absolute": {"lru": 100, "regret2_two": 150, "regret2_three": 200},
        "vs_lru_factor": {"lru": 1.0, "regret2_two": 1.5, "regret2_three": 2.0},
        "vs_regret2_two_factor": {
            "lru": pytest.approx(2 / 3),
            "regret2_two": 1.0,
            "regret2_three": pytest.approx(4 / 3),
        },
    }
    assert scorecard["cache_hit_rate"]["absolute"] == {
        "lru": 0.5,
        "regret2_two": 0.6,
        "regret2_three": 0.75,
    }
    assert scorecard["throughput"]["vs_regret2_two_relative"][
        "regret2_three"
    ] == pytest.approx(0.25)
    assert scorecard["mean_kv_access_latency_us"]["absolute"]["regret2_two"] == 30
    assert scorecard["diagnostics"]["request_throughput"] == {
        strategy: 4.0 for strategy in STRATEGIES
    }
    assert scorecard["diagnostics"]["physical_prefix_reuse"]["by_window"]["p06"][
        "continuous_reuse_rate"
    ]["absolute"]["regret2_three"] == 0.75
    assert scorecard["resources"]["process_tree"]["available"] == {
        strategy: True for strategy in STRATEGIES
    }
    for forbidden in ("macro_average", "weighted_average", "overall_score"):
        assert forbidden not in scorecard


def test_output_and_tier_qualification_mirror_native_success_gate_and_propagate() -> None:
    args = _args()
    lru = args["native_results"]["lru"]["result"]
    lru["output_qualification"].update(
        valid=False, invalid_reasons=["probe_request_failed"]
    )
    two = args["native_results"]["two_expert"]["result"]
    two["tier_pressure_qualification"].update(
        valid=False, invalid_reasons=["ssd_store_not_observed"]
    )

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "output_qualification_invalid:lru" in reasons
    assert "output_qualification_detail:lru:probe_request_failed" in reasons
    assert "tier_qualification_invalid:regret2_two" in reasons
    assert "tier_qualification_detail:regret2_two:ssd_store_not_observed" in reasons


def test_invalid_output_is_allowed_only_when_output_is_not_required() -> None:
    args = _args()
    args["native_results"]["lru"]["result"]["output_qualification"] = {
        "required": False,
        "valid": False,
        "invalid_reasons": ["diagnostic_only"],
    }

    assert build_scenario_scorecard(**args)["qualification"]["valid"] is True


def test_failed_and_physical_invalid_are_fail_closed_with_details() -> None:
    args = _args()
    result = args["native_results"]["lru"]["result"]
    result["requests"]["failed"] = 1
    result["physical_prefix_reuse"].update(
        valid=False, invalid_reasons=["request_not_verified"]
    )

    scorecard = build_scenario_scorecard(**args)

    assert scorecard["cache_hit_rate"]["absolute"]["lru"] is None
    assert "run_failed:lru" in scorecard["qualification"]["reasons"]
    assert "physical_prefix_reuse_detail:lru:request_not_verified" in scorecard[
        "qualification"
    ]["reasons"]


def test_arm_swap_and_duplicate_artifact_fail_closed() -> None:
    args = _args()
    args["native_results"]["two_expert"]["result"]["policy"] = "lru"
    args["native_results"]["three_expert"]["result"]["artifacts"]["result"] = (
        args["native_results"]["lru"]["result"]["artifacts"]["result"]
    )

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "native_policy_mismatch:regret2_two" in reasons
    assert "artifact_result_duplicate:lru:regret2_three" in reasons


def test_canonical_and_capacity_alias_for_same_arm_are_rejected_as_duplicate() -> None:
    args = _args()
    args["native_results"]["regret2_two"] = deepcopy(
        args["native_results"]["two_expert"]
    )
    args["capacity_boundaries"]["regret2_three"] = deepcopy(
        args["capacity_boundaries"]["three_expert"]
    )

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "duplicate_native_result:regret2_two" in reasons
    assert "duplicate_capacity_boundary:regret2_three" in reasons


def test_swapped_two_and_three_expert_artifacts_are_rejected_by_configuration() -> None:
    args = _args()
    two = args["native_results"]["two_expert"]
    three = args["native_results"]["three_expert"]
    args["native_results"]["two_expert"] = three
    args["native_results"]["three_expert"] = two

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "two_expert_recovery_mode_invalid" in reasons
    assert "three_expert_recovery_mode_invalid" in reasons


@pytest.mark.parametrize(
    ("arm", "field", "value", "reason"),
    [
        ("two_expert", "expected_recovery_mode", "online", "two_expert_recovery_mode_invalid"),
        (
            "two_expert",
            "expected_recovery_online_risk_budget",
            0.1,
            "two_expert_risk_budget_invalid",
        ),
        ("two_expert", "regret2_third_expert_prior", 1.0, "two_expert_third_prior_invalid"),
        ("three_expert", "expected_recovery_mode", "off", "three_expert_recovery_mode_invalid"),
        (
            "three_expert",
            "expected_recovery_online_risk_budget",
            0.0,
            "three_expert_risk_budget_invalid",
        ),
        ("three_expert", "regret2_third_expert_prior", None, "three_expert_third_prior_missing"),
        ("three_expert", "regret2_third_expert_prior", -1.0, "three_expert_third_prior_invalid"),
    ],
)
def test_two_and_three_expert_configuration_is_explicit(
    arm: str, field: str, value: object, reason: str
) -> None:
    args = _args()
    contract = args["native_results"][arm]["result"]["run_contract"]
    if value is None:
        del contract[field]
    else:
        contract[field] = value

    assert reason in build_scenario_scorecard(**args)["qualification"]["reasons"]


def test_artifacts_and_common_run_contract_must_be_complete_and_identical() -> None:
    args = _args()
    del args["native_results"]["lru"]["result"]["artifacts"]["result"]
    del args["native_results"]["two_expert"]["result"]["run_contract"]
    args["native_results"]["three_expert"]["result"]["run_contract"]["model_path"] = "/other/model"

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "artifact_result_missing:lru" in reasons
    assert "run_contract_missing:regret2_two" in reasons
    assert "run_contract_mismatch:regret2_three:model_path" in reasons


def test_capacity_contract_is_complete_qualified_and_anchor_is_on_grid() -> None:
    args = _args()
    del args["capacity_sweep"]["score_windows"]
    args["capacity_sweep"]["qualification"]["valid"] = False
    args["capacity_sweep"]["anchor"] = 175

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "capacity_sweep_unqualified" in reasons
    assert "capacity_sweep_score_windows_missing" in reasons
    assert "capacity_sweep_anchor_not_in_grid" in reasons


def test_native_evidence_is_required_and_cannot_cross_scenario() -> None:
    args = _args()
    del args["native_results"]["lru"]["scenario_evidence"]
    args["native_results"]["two_expert"]["scenario_evidence"]["situation"] = "other"
    args["native_results"]["three_expert"]["scenario_evidence"]["anchor"] = 200

    reasons = build_scenario_scorecard(**args)["qualification"]["reasons"]

    assert "scenario_evidence_missing:lru" in reasons
    assert "scenario_evidence_situation_mismatch:regret2_two" in reasons
    assert "scenario_evidence_anchor_mismatch:regret2_three" in reasons


def test_manifest_point_adapter_binds_real_capacity_contract() -> None:
    args = _args()
    wrapper = args["native_results"]["lru"]
    del wrapper["scenario_evidence"]
    manifest_contract = deepcopy(args["capacity_sweep"])
    manifest_contract["value"] = manifest_contract["anchor"]
    wrapper["manifest"] = {
        "point_id": "scenario-a-anchor",
        "capacity_experiment": manifest_contract,
    }

    assert build_scenario_scorecard(**args)["qualification"]["valid"] is True


def test_boundary_must_be_positive_on_grid_and_bound_to_same_contract() -> None:
    args = _args()
    args["capacity_boundaries"]["lru"]["max_passing"] = 0
    args["capacity_boundaries"]["two_expert"]["max_passing"] = 175
    args["capacity_boundaries"]["three_expert"]["scenario_evidence"]["situation"] = "other"

    scorecard = build_scenario_scorecard(**args)
    reasons = scorecard["qualification"]["reasons"]

    assert "capacity_boundary_value_invalid:lru" in reasons
    assert "capacity_boundary_not_in_grid:regret2_two" in reasons
    assert "scenario_evidence_situation_mismatch:boundary:regret2_three" in reasons
    assert scorecard["effective_context"]["absolute"] == {
        strategy: None for strategy in STRATEGIES
    }


def test_missing_strategy_and_unconfirmed_boundary_are_never_filled() -> None:
    args = _args()
    del args["native_results"]["three_expert"]
    args["capacity_boundaries"]["two_expert"]["confirmed"] = False

    scorecard = build_scenario_scorecard(**args)
    reasons = scorecard["qualification"]["reasons"]

    assert "missing_strategy:regret2_three" in reasons
    assert "capacity_boundary_unconfirmed:regret2_two" in reasons
    assert scorecard["throughput"]["absolute"]["regret2_three"] is None
    assert scorecard["effective_context"]["absolute"]["regret2_two"] is None


def test_unavailable_resources_are_none_with_reason() -> None:
    args = _args()
    gpu = args["native_results"]["two_expert"]["result"]["resources"][
        "gpu_process_memory"
    ]
    gpu.update(available=False, memory_peak_bytes=999, memory_delta_bytes=999)

    scorecard = build_scenario_scorecard(**args)

    assert "resource_unavailable:regret2_two:gpu_process_memory" in scorecard[
        "qualification"
    ]["reasons"]
    assert scorecard["resources"]["gpu_process_memory"]["available"][
        "regret2_two"
    ] is False
    for field in ("memory_peak_bytes", "memory_delta_bytes"):
        assert scorecard["resources"]["gpu_process_memory"][field]["absolute"][
            "regret2_two"
        ] is None


def test_zero_resource_baseline_produces_none_relative_value() -> None:
    args = _args()
    process = args["native_results"]["lru"]["result"]["resources"]["process_tree"]
    process["cpu_time_s"] = 0.0

    scorecard = build_scenario_scorecard(**args)

    assert scorecard["qualification"]["valid"] is True
    assert scorecard["resources"]["process_tree"]["cpu_time_s"][
        "vs_lru_relative"
    ] == {strategy: None for strategy in STRATEGIES}


def test_numeric_ranges_reject_hit_rate_throughput_latency_and_resources() -> None:
    args = _args()
    result = args["native_results"]["lru"]["result"]
    result["physical_prefix_reuse"]["continuous_reuse_rate"] = 1.1
    result["requests"]["total_token_throughput"] = -1
    result["requests"]["request_throughput"] = -1
    result["external_kv_access_latency_us"]["physical_key_token_weighted_mean"] = -1
    result["resources"]["process_tree"]["cpu_time_s"] = -1

    scorecard = build_scenario_scorecard(**args)
    reasons = scorecard["qualification"]["reasons"]

    assert "cache_hit_rate_invalid:lru" in reasons
    assert "throughput_invalid:lru" in reasons
    assert "request_throughput_invalid:lru" in reasons
    assert "kv_access_latency_value_invalid:lru" in reasons
    assert "resource_value_invalid:lru:process_tree.cpu_time_s" in reasons
    assert scorecard["cache_hit_rate"]["absolute"]["lru"] is None


def test_duplicate_scenario_fails_suite_qualification_without_overwriting() -> None:
    first = build_scenario_scorecard(**_args())
    duplicate = deepcopy(first)
    duplicate["throughput"]["absolute"]["lru"] = 999

    suite = build_scenario_suite_scorecard([first, duplicate])

    assert suite["qualification"]["valid"] is False
    assert "duplicate_scenario:scenario-a" in suite["qualification"]["reasons"]
    assert suite["scenarios"]["scenario-a"]["throughput"]["absolute"]["lru"] == 100
    for forbidden in ("macro_average", "weighted_average", "overall_score"):
        assert forbidden not in suite


def test_suite_qualification_reflects_each_scenario_without_averaging() -> None:
    first = build_scenario_scorecard(**_args("scenario-a"))
    second = build_scenario_scorecard(**_args("scenario-b"))

    suite = build_scenario_suite_scorecard([first, second])

    assert suite["qualification"]["valid"] is True
    assert set(suite["scenarios"]) == {"scenario-a", "scenario-b"}


def test_malformed_nested_structures_become_reasons_not_exceptions() -> None:
    cases = []

    malformed_physical = _args()
    malformed_physical["native_results"]["lru"]["result"]["physical_prefix_reuse"] = ["bad"]
    cases.append(malformed_physical)

    malformed_resources = _args()
    malformed_resources["native_results"]["two_expert"]["result"]["resources"] = {
        "process_tree": 1,
        "gpu_process_memory": [],
    }
    cases.append(malformed_resources)

    malformed_details = _args()
    malformed_details["native_results"]["three_expert"]["result"][
        "tier_pressure_qualification"
    ] = {"valid": False, "invalid_reasons": 7}
    cases.append(malformed_details)

    malformed_contract = _args()
    malformed_contract["capacity_sweep"]["axis_definition"] = ["bad"]
    cases.append(malformed_contract)

    malformed_native = _args()
    malformed_native["native_results"]["lru"] = {"result": ["bad"]}
    cases.append(malformed_native)

    for args in cases:
        scorecard = build_scenario_scorecard(**args)
        assert scorecard["qualification"]["valid"] is False
        assert scorecard["qualification"]["reasons"]
