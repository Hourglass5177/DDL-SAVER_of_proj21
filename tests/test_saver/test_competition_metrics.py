from argparse import Namespace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.run_competition_metrics import (
    _assess_capacity,
    _build_scorecard,
    _run_ab,
    _run_capacity,
    build_native_command,
    run_native,
    validate_capacity_contract,
)
from src.runtime.competition_metrics import (
    BoundaryResult,
    FROZEN_E2E_SLO_S,
    FROZEN_TTFT_SLO_S,
    assess_capacity_candidate,
    build_competition_scorecard,
    evaluate_capacity_point,
    evaluate_slo,
    fixed_point_summary,
    search_integer_boundary,
    search_sustainable_rate,
)


ROOT_LABELS = tuple("abcdef")
SCORE_IDS_BY_PHASE = {
    phase: tuple(f"{phase}-{label}" for label in ROOT_LABELS)
    for phase in ("recall", "rerecall")
}
SCORE_IDS = tuple(
    request_id
    for phase in ("recall", "rerecall")
    for request_id in SCORE_IDS_BY_PHASE[phase]
)


def _write_capacity_contract(directory: Path, value: int = 12) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    blocks_per_root = value // 6
    block_tokens = 16
    prefix_tokens = blocks_per_root * block_tokens
    rows = []
    for phase, root_kind in (
        ("learn", "learn"),
        ("shift", "shift"),
        ("recall", "learn"),
        ("reshift", "shift"),
        ("rerecall", "learn"),
    ):
        for repetition in range(2):
            for label in ROOT_LABELS:
                rows.append(
                    {
                        "request_id": (
                            f"{phase}-{label}"
                            if repetition == 0
                            else f"{phase}-{label}-repeat"
                        ),
                        "phase": phase,
                        "content_path": [f"{root_kind}-{label}"],
                        "prefix_tokens": prefix_tokens,
                        "prompt_tokens": prefix_tokens + 1,
                        "suffix_tokens": 1,
                        "eligible_reuse_tokens": (
                            prefix_tokens
                            if phase in {"recall", "rerecall"}
                            else 0
                        ),
                        "block_tokens": block_tokens,
                    }
                )
    trace = directory / "requests.jsonl"
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "block_tokens": block_tokens,
                "score_phases": ["recall", "rerecall"],
                "output_probe": {
                    "required": True,
                    "comparison_mode": (
                        "measured_target_vs_same_boundary_gpu_reference"
                    ),
                    "expected_source": "any_reused",
                },
                "capacity_experiment": {
                    "schema_version": "saver.capacity-single-variable.v1",
                    "variable": "scored_working_set_blocks",
                    "value": value,
                    "scored_working_set_blocks": value,
                    "pressure_blocks": value,
                    "pressure_root_count": 6,
                    "pressure_relationship": "equal_independent_shift_roots",
                    "invariant_id": "fixed-6-score-roots-equal-pressure-5-phases-v5",
                    "score_grain": "first_request_per_root_per_phase",
                    "score_root_count_per_barrier": 6,
                    "score_request_ids": list(SCORE_IDS),
                    "score_request_ids_by_phase": {
                        phase: list(ids)
                        for phase, ids in SCORE_IDS_BY_PHASE.items()
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return trace


def _scored_physical(recall: int, rerecall: int, eligible: int = 100) -> dict:
    return {
        "valid": True,
        "per_request": [
            {
                "request_id": request_id,
                "phase": phase,
                "valid": True,
                "eligible_tokens": eligible,
                "continuous_reused_tokens": reused,
            }
            for phase, reused in (("recall", recall), ("rerecall", rerecall))
            for request_id in SCORE_IDS_BY_PHASE[phase]
        ],
    }


def test_integer_and_rate_boundaries_confirm_last_pass() -> None:
    integer = search_integer_boundary(
        lambda value, attempt: (value <= 13, f"attempt-{attempt}"),
        start=2,
        maximum=20,
        confirmations=2,
    )
    assert integer.confirmed
    assert integer.max_passing == 13
    assert integer.first_failing == 14
    assert [record.attempt for record in integer.records if record.value == 13] == [1, 2]

    rate = search_sustainable_rate(
        lambda value, _attempt: (value <= 5.0, ""),
        start_rps=1.0,
        max_rps=10.0,
        relative_precision=0.05,
        confirmations=2,
    )
    assert rate.confirmed
    assert rate.max_passing == pytest.approx(5.0)
    assert rate.first_failing > rate.max_passing


def test_search_ceiling_is_an_unconfirmed_lower_bound() -> None:
    integer = search_integer_boundary(
        lambda _value, _attempt: (True, ""),
        start=480,
        maximum=960,
        resolution=240,
        confirmations=2,
    )
    rate = search_sustainable_rate(
        lambda _value, _attempt: (True, ""),
        start_rps=1.0,
        max_rps=4.0,
        confirmations=2,
    )

    assert integer.max_passing == 960
    assert integer.first_failing is None
    assert integer.confirmed is False
    assert rate.max_passing == 4.0
    assert rate.first_failing is None
    assert rate.confirmed is False

    scorecard = build_competition_scorecard(
        capacity={
            "lru": BoundaryResult(480, 720, True, ()),
            "chain": integer,
        },
        throughput={
            "lru": BoundaryResult(1.0, 2.0, True, ()),
            "chain": rate,
        },
    )
    assert scorecard["effective_context_extension_factor"] is None
    assert scorecard["sustainable_rps_factor"] is None


def test_slo_goodput_uses_successful_requests_within_both_latency_limits() -> None:
    result = {
        "requests": {"duration_s": 2.0, "failed": 0, "total_token_throughput": 99.0},
        "output_comparison": {"all_match": True},
        "output_qualification": {"required": True, "valid": True},
        "physical_prefix_reuse": {"valid": True},
    }
    rows = [
        {"success": True, "slo_ttft_s": 0.1, "slo_e2e_s": 0.5},
        {"success": True, "slo_ttft_s": 0.2, "slo_e2e_s": 0.7},
    ]
    assessment = evaluate_slo(
        result,
        rows,
        offered_rps=1.0,
        ttft_p95_s=0.3,
        e2e_p95_s=1.0,
    )
    assert assessment["passed"]
    assert assessment["request_goodput"] == 1.0

    rows[1]["slo_ttft_s"] = 0.4
    assessment = evaluate_slo(
        result,
        rows,
        offered_rps=1.0,
        ttft_p95_s=0.3,
        e2e_p95_s=1.0,
    )
    assert not assessment["passed"]
    assert "ttft_p95" in assessment["failures"]


def test_scorecard_reports_native_ab_and_boundary_factors() -> None:
    def native(policy: str, request: float, tokens: float, reused: int, rate: float) -> dict:
        return {
            "requests": {
                "request_throughput": request,
                "total_token_throughput": tokens,
                "failed": 0,
                "slo_observations_complete": True,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": rate,
            },
            "request_performance": {
                "passed": True,
                "request_goodput": request,
            },
                "output_comparison": {"all_match": policy == "chain"},
                "output_qualification": {"required": True, "valid": True},
        }

    fixed = fixed_point_summary(
        native("lru", 3.0, 100.0, 100, 0.5),
        native("chain", 3.3, 110.0, 140, 0.7),
    )
    capacity = {
        "lru": BoundaryResult(10, 11, True, ()),
        "chain": BoundaryResult(15, 16, True, ()),
    }
    throughput = {
        "lru": BoundaryResult(4.0, 4.5, True, ()),
        "chain": BoundaryResult(5.0, 5.5, True, ()),
    }
    scorecard = build_competition_scorecard(
        fixed_point=fixed,
        capacity=capacity,
        throughput=throughput,
    )
    assert fixed["continuous_reused_tokens"]["delta"] == 40
    assert fixed["passed"]
    assert scorecard["effective_context_extension_factor"] == 1.5
    assert scorecard["effective_context_extension_factors"] == {
        "lru": 1.0,
        "chain": 1.5,
    }
    assert scorecard["sustainable_rps_factor"] == 1.25


def test_fixed_summary_reports_frozen_slo_latency_dispatch_and_gpu_hooks() -> None:
    def native(policy: str, event_count: int) -> dict:
        return {
            "requests": {
                "duration_s": 2.0,
                "request_rate": 1.0,
                "request_throughput": 1.0,
                "total_token_throughput": 100.0,
                "failed": 0,
                "slo_observations_complete": True,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": 100,
                "continuous_reuse_rate": 0.7,
                "per_request": [
                    {
                        "gpu_local_prefix_tokens": 60 + event_count,
                        "external_tokens": 40 - event_count,
                    }
                ],
            },
            "output_comparison": {"all_match": policy == "chain"},
            "saver": {
                "event_counts": {"gpu_apc_victim_decision": event_count},
                "event_blocks": {"gpu_apc_victim_decision": event_count * 2},
                "latency_us": {
                    "gpu_apc_victim_decision": {"count": event_count, "mean": 3.0}
                },
                "gpu_apc_funnel": {
                    "gpu_apc_victim_decision": {
                        "totals": {"selected_blocks": event_count},
                        "reasons": {"chain": event_count},
                    }
                },
            },
        }

    lru_rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "slo_ttft_s": 0.1, "slo_e2e_s": 0.2, "dispatch_lag_ms": 1.0},
        {"success": True, "ttft_s": 0.2, "e2e_s": 0.3, "slo_ttft_s": 0.2, "slo_e2e_s": 0.3, "dispatch_lag_ms": 2.0},
    ]
    chain_rows = [
        {"success": True, "ttft_s": 0.2, "e2e_s": 0.3, "slo_ttft_s": 0.2, "slo_e2e_s": 0.3, "dispatch_lag_ms": 3.0},
        {"success": True, "ttft_s": 0.3, "e2e_s": 0.4, "slo_ttft_s": 0.3, "slo_e2e_s": 0.4, "dispatch_lag_ms": 4.0},
    ]

    summary = fixed_point_summary(
        native("lru", 1), native("chain", 3), lru_rows, chain_rows
    )

    assert summary["frozen_slo"] == {
        "ttft_s": FROZEN_TTFT_SLO_S,
        "e2e_s": FROZEN_E2E_SLO_S,
    }
    assert summary["request_goodput"]["lru"] == 1.0
    assert summary["ttft_s"]["mean"]["chain"] == pytest.approx(0.25)
    assert summary["dispatch_lag_ms"]["p99"]["chain"] == 4.0
    assert summary["gpu_local_prefix_tokens"]["delta"] == 2
    assert summary["external_prefix_tokens"]["delta"] == -2
    hook = summary["gpu_apc_hooks"]["gpu_apc_victim_decision"]
    assert hook["count"]["delta"] == 2
    assert hook["blocks"]["chain"] == 6
    assert hook["latency_us"]["lru"]["mean"] == 3.0
    assert hook["funnel"]["chain"]["totals"]["selected_blocks"] == 3


def test_capacity_point_requires_output_physical_goodput_and_chain_throughput() -> None:
    lru = {
        "requests": {
            "duration_s": 2.0,
            "request_rate": 1.0,
            "request_throughput": 1.0,
            "failed": 0,
            "total_token_throughput": 100.0,
        },
        "physical_prefix_reuse": _scored_physical(70, 50),
        "output_comparison": {"all_match": None},
        "output_qualification": {"required": True, "valid": True},
    }
    rows = [
        {
            "success": True,
            "ttft_s": 1.0,
            "e2e_s": 2.0,
            "slo_ttft_s": 1.0,
            "slo_e2e_s": 2.0,
            "dispatch_lag_ms": 1.0,
        },
        {
            "success": True,
            "ttft_s": 1.0,
            "e2e_s": 2.0,
            "slo_ttft_s": 1.0,
            "slo_e2e_s": 2.0,
            "dispatch_lag_ms": 1.0,
        },
    ]
    chain = {
        **lru,
        "requests": {**lru["requests"], "total_token_throughput": 95.0},
        "output_comparison": {"all_match": True},
    }

    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["passed"] is False
    assert assessment["continuous_reuse_rate"] == pytest.approx(0.60)
    assert assessment["score_barriers"]["recall"]["continuous_reuse_rate"] == 0.70
    assert assessment["score_barriers"]["recall"]["meets_minimum"] is True
    assert assessment["score_barriers"]["rerecall"]["continuous_reuse_rate"] == 0.50
    assert assessment["score_barriers"]["rerecall"]["meets_minimum"] is False

    for item in chain["physical_prefix_reuse"]["per_request"]:
        if item["phase"] == "rerecall":
            item["continuous_reused_tokens"] = 60
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["passed"] is True
    assert assessment["continuous_reuse_rate"] == pytest.approx(0.65)
    assert assessment["request_goodput"] == 1.0
    assert assessment["ttft_s"]["p95"] == 1.0
    assert assessment["e2e_s"]["p95"] == 2.0

    chain["requests"]["total_token_throughput"] = 94.9
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["checks"]["chain_token_throughput"] is False

    chain["requests"]["total_token_throughput"] = 95.0
    chain["saver"] = {"event_counts": {"promotion_fallback": 1}}
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["checks"]["data_plane_fallback_non_regression"] is False

    chain["physical_prefix_reuse"]["valid"] = False
    assessment = evaluate_capacity_point(
        chain,
        rows,
        policy="chain",
        offered_rps=1.0,
        lru_reference=lru,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["checks"]["physical_reuse"] is False

    chain["physical_prefix_reuse"]["valid"] = True
    lru_with_fallback = {**chain, "saver": {"event_counts": {"fallback": 1}}}
    assessment = evaluate_capacity_point(
        lru_with_fallback,
        rows,
        policy="lru",
        offered_rps=1.0,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert assessment["checks"]["data_plane_fallback_non_regression"] is False


def test_capacity_request_grain_excludes_immediate_phase_repeats() -> None:
    result = {
        "requests": {
            "duration_s": 4.0,
            "request_rate": 1.0,
            "request_throughput": 1.0,
            "failed": 0,
            "total_token_throughput": 100.0,
        },
        "physical_prefix_reuse": {
            **_scored_physical(40, 40),
            "per_request": [
                *_scored_physical(40, 40)["per_request"],
                *[
                    {
                        "request_id": f"repeat-{phase}-{label}",
                        "phase": phase,
                        "valid": True,
                        "eligible_tokens": 100,
                        "continuous_reused_tokens": 100,
                    }
                    for phase in ("recall", "rerecall")
                    for label in ROOT_LABELS
                ],
            ],
        },
        "output_qualification": {"required": True, "valid": True},
    }
    rows = [
        {
            "success": True,
            "ttft_s": 0.1,
            "e2e_s": 0.2,
            "slo_ttft_s": 0.1,
            "slo_e2e_s": 0.2,
            "dispatch_lag_ms": 0.0,
        }
        for _ in range(4)
    ]

    phase_assessment = evaluate_capacity_point(
        result,
        rows,
        policy="lru",
        offered_rps=1.0,
        score_phases=("recall", "rerecall"),
    )
    request_assessment = evaluate_capacity_point(
        result,
        rows,
        policy="lru",
        offered_rps=1.0,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    wrong_grain_assessment = evaluate_capacity_point(
        result,
        rows,
        policy="lru",
        offered_rps=1.0,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="phase",
    )
    swapped_ids = {
        "recall": SCORE_IDS_BY_PHASE["rerecall"],
        "rerecall": SCORE_IDS_BY_PHASE["recall"],
    }
    swapped_assessment = evaluate_capacity_point(
        result,
        rows,
        policy="lru",
        offered_rps=1.0,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=swapped_ids,
        score_grain="first_request_per_root_per_phase",
    )

    assert phase_assessment["passed"] is False
    assert phase_assessment["continuous_reuse_rate"] is None
    assert request_assessment["passed"] is False
    assert request_assessment["continuous_reuse_rate"] == 0.40
    assert request_assessment["eligible_tokens"] == 1200
    assert request_assessment["score_request_count"] == 12
    assert wrong_grain_assessment["passed"] is False
    assert wrong_grain_assessment["continuous_reuse_rate"] is None
    assert swapped_assessment["continuous_reuse_rate"] is None


def test_existing_capacity_candidate_assessment_compares_reference_and_geometry(
    tmp_path,
) -> None:
    def result(reuse: int, request_throughput: float, token_throughput: float) -> dict:
        return {
            "requests": {
                "duration_s": 1.0,
                "request_rate": 1.0,
                "request_throughput": request_throughput,
                "failed": 0,
                "total_token_throughput": token_throughput,
            },
            "physical_prefix_reuse": _scored_physical(reuse, reuse),
            "output_qualification": {"required": True, "valid": True},
            "saver": {
                "event_counts": {},
                "cache_geometry": {
                    "valid": True,
                    "cpu_logical_blocks": 192,
                    "ssd_logical_blocks": 224,
                    "logical_block_bytes": 2048,
                },
            },
        }

    rows = [{
        "success": True,
        "ttft_s": 0.1,
        "e2e_s": 0.2,
        "slo_ttft_s": 0.1,
        "slo_e2e_s": 0.2,
        "dispatch_lag_ms": 0.0,
    }]
    reference = result(60, 2.5, 100.0)
    reference["output_qualification"]["valid"] = False
    candidate = result(65, 2.375, 95.0)
    candidate["requests"]["request_rate"] = 3.0
    assessment = assess_capacity_candidate(
        candidate,
        rows,
        reference,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
        minimum_cpu_blocks=192,
        minimum_ssd_blocks=224,
        maximum_logical_block_bytes=2048,
    )

    assert assessment["passed"] is True
    assert assessment["comparison"]["continuous_reuse"]["candidate"][
        "continuous_reuse_rate"
    ] == 0.65
    assert assessment["checks"]["request_throughput"] is True
    assert assessment["checks"]["token_throughput"] is True
    assert "goodput" not in assessment["checks"]
    assert "reference_output_correct" not in assessment["checks"]

    reference["physical_prefix_reuse"]["valid"] = False
    invalid_reference = assess_capacity_candidate(
        candidate,
        rows,
        reference,
        score_phases=("recall", "rerecall"),
        score_request_ids=SCORE_IDS,
        score_request_ids_by_phase=SCORE_IDS_BY_PHASE,
        score_grain="first_request_per_root_per_phase",
    )
    assert invalid_reference["checks"]["reference_physical_valid"] is False
    reference["physical_prefix_reuse"]["valid"] = True

    candidate_dir = tmp_path / "candidate"
    reference_dir = tmp_path / "reference"
    candidate_dir.mkdir()
    reference_dir.mkdir()
    (candidate_dir / "result.json").write_text(json.dumps(candidate), encoding="utf-8")
    (candidate_dir / "requests.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )
    (reference_dir / "result.json").write_text(json.dumps(reference), encoding="utf-8")
    _write_capacity_contract(tmp_path, 12)
    manifest = tmp_path / "manifest.json"
    cli_assessment = _assess_capacity(
        Namespace(
            candidate_result=candidate_dir,
            candidate_requests=None,
            reference_result=reference_dir,
            manifest=manifest,
            minimum_reuse_rate=0.60,
            minimum_throughput_ratio=0.95,
            minimum_cpu_blocks=192,
            minimum_ssd_blocks=224,
            maximum_logical_block_bytes=2048,
        )
    )
    assert cli_assessment["passed"] is True


def test_capacity_runner_passes_manifest_score_phases(tmp_path, monkeypatch) -> None:
    trace = _write_capacity_contract(tmp_path / "12", 12)
    captured_scores = []

    def fake_evaluate(
        *_args,
        score_phases,
        score_request_ids,
        score_request_ids_by_phase,
        score_grain,
        **_kwargs,
    ):
        captured_scores.append(
            (
                score_phases,
                score_request_ids,
                score_request_ids_by_phase,
                score_grain,
            )
        )
        return {"passed": True, "failures": []}

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native",
        lambda *_args, **_kwargs: ({"requests": {"request_rate": 1.0}}, []),
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.evaluate_capacity_point",
        fake_evaluate,
    )
    report = _run_capacity(
        Namespace(
            output_dir=tmp_path / "out",
            trace=tmp_path / "{value}" / "requests.jsonl",
            request_rate=1.0,
            start_capacity=12,
            max_capacity=12,
            capacity_resolution=6,
            confirmations=1,
            minimum_reuse_rate=0.60,
        )
    )

    assert report["capacity"]["lru"] == {
        "max_passing": 12,
        "first_failing": None,
        "confirmed": False,
        "records": [
            {"value": 12, "attempt": 1, "passed": True, "reason": ""}
        ],
    }
    assert report["capacity"]["pairwise"] == report["capacity"]["lru"]
    assert report["effective_context_extension_factor"] is None
    assert report["capacity_contract"]["score_grain"] == (
        "first_request_per_root_per_phase"
    )
    assert report["capacity_contract"]["score_request_count"] == 12
    assert report["capacity_contract"]["score_root_count_per_barrier"] == 6
    assert report["capacity_contract"]["pressure_relationship"] == (
        "equal_independent_shift_roots"
    )
    assert captured_scores == [
        (
            ("recall", "rerecall"),
            (
                "recall-a",
                "recall-b",
                "recall-c",
                "recall-d",
                "recall-e",
                "recall-f",
                "rerecall-a",
                "rerecall-b",
                "rerecall-c",
                "rerecall-d",
                "rerecall-e",
                "rerecall-f",
            ),
            {
                phase: list(ids) for phase, ids in SCORE_IDS_BY_PHASE.items()
            },
            "first_request_per_root_per_phase",
        )
    ] * 2


def test_capacity_runner_uses_role_ranges_and_pairwise_only_native_arg(
    tmp_path, monkeypatch
) -> None:
    for value in (132, 138, 372, 378):
        _write_capacity_contract(tmp_path / str(value), value)
    calls = []

    def fake_run_native(_args, **kwargs):
        calls.append(kwargs)
        return {"requests": {"request_rate": 3.0}}, []

    def fake_evaluate(*_args, policy, **_kwargs):
        call = calls[-1]
        value = int(call["trace"].parent.name)
        maximum = 372 if policy == "chain" else 132
        return {
            "passed": value <= maximum,
            "failures": [] if value <= maximum else ["physical_reuse"],
            "checks": {"chain_token_throughput": True},
        }

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native", fake_run_native
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.evaluate_capacity_point",
        fake_evaluate,
    )
    report = _run_capacity(
        Namespace(
            output_dir=tmp_path / "out",
            trace=tmp_path / "{value}" / "requests.jsonl",
            request_rate=3.0,
            start_capacity=12,
            max_capacity=24,
            lru_start_capacity=132,
            lru_max_capacity=138,
            pairwise_start_capacity=372,
            pairwise_max_capacity=378,
            capacity_resolution=6,
            confirmations=2,
            minimum_reuse_rate=0.60,
            inherit_capacity=[],
        )
    )

    assert len(calls) == 8
    candidate_calls = [
        call for call in calls if call.get("extra_native_args")
    ]
    assert len(candidate_calls) == 3
    assert all(call["policy"] == "lru" for call in calls)
    assert all(
        call["extra_native_args"] == ("--ssd-last-copy-admission",)
        for call in candidate_calls
    )
    assert all(
        call.get("extra_native_args", ()) == ()
        for call in calls
        if call not in candidate_calls
    )
    manifest_paths = {call["manifest_path"] for call in calls}
    assert manifest_paths == {
        tmp_path / "out" / "capacity" / "manifests" / f"{value}.json"
        for value in (132, 138, 372, 378)
    }
    for manifest_path in manifest_paths:
        native_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert native_manifest["output_probe"]["qualification_mode"] == (
            "fixed_precision_relative"
        )
    assert report["capacity"]["lru"]["max_passing"] == 132
    assert report["capacity"]["pairwise"]["max_passing"] == 372
    assert report["effective_context_extension_factor"] == pytest.approx(372 / 132)
    assert report["capacity_comparison"] == (
        "pairwise-last-copy-vs-vanilla-lru"
    )
    assert "chain" not in json.dumps(report)


def test_capacity_runner_compares_regret2_experts_on_common_dataplane(
    tmp_path, monkeypatch
) -> None:
    for value in (6, 12):
        _write_capacity_contract(tmp_path / str(value), value)
    calls = []

    def fake_run_native(_args, **kwargs):
        calls.append(kwargs)
        return {"requests": {"request_rate": 3.0}}, []

    def fake_evaluate(*_args, policy, **_kwargs):
        call = calls[-1]
        value = int(call["trace"].parent.name)
        passed = value == 6
        return {
            "passed": passed,
            "failures": [] if passed else ["physical_reuse"],
            "checks": {"chain_token_throughput": True},
        }

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native", fake_run_native
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.evaluate_capacity_point",
        fake_evaluate,
    )
    report = _run_capacity(
        Namespace(
            output_dir=tmp_path / "out",
            trace=tmp_path / "{value}" / "requests.jsonl",
            request_rate=3.0,
            start_capacity=6,
            max_capacity=12,
            lru_start_capacity=None,
            lru_max_capacity=None,
            pairwise_start_capacity=None,
            pairwise_max_capacity=None,
            capacity_resolution=6,
            confirmations=1,
            minimum_reuse_rate=0.60,
            inherit_capacity=[],
            capacity_comparison="regret2_experts",
        )
    )

    assert set(report["capacity"]) == {"lru", "two_expert", "three_expert"}
    assert report["effective_context_extension_factors"] == {
        "lru": 1.0,
        "two_expert": 1.0,
        "three_expert": 1.0,
    }
    candidate_calls = [call for call in calls if call["policy"] == "regret2"]
    assert candidate_calls
    assert all(
        "--ssd-last-copy-admission" in call["extra_native_args"]
        for call in calls
    )
    three_calls = [
        call
        for call in candidate_calls
        if "--expected-recovery-mode=online" in call["extra_native_args"]
    ]
    assert three_calls
    assert all(
        "--expected-recovery-online-planner=greedy" in call["extra_native_args"]
        for call in three_calls
    )
    assert all(
        "--regret2-loss-semantics=physical_hit_cost_v3"
        in call["extra_native_args"]
        and "--expected-recovery-online-risk-budget=0.05"
        in call["extra_native_args"]
        for call in three_calls
    )


def test_regret2_capacity_search_rejects_gpu_resident_probe_start(tmp_path) -> None:
    with pytest.raises(ValueError, match="start above GPU capacity"):
        _run_capacity(
            Namespace(
                output_dir=tmp_path / "out",
                trace=tmp_path / "{value}" / "requests.jsonl",
                request_rate=3.0,
                start_capacity=96,
                max_capacity=192,
                gpu_blocks=160,
                capacity_comparison="regret2_experts",
            )
        )


def test_capacity_runner_inherits_closed_pairwise_points_without_native(
    tmp_path, monkeypatch
) -> None:
    trace = _write_capacity_contract(tmp_path / "12", 12)
    result = {"requests": {"request_rate": 3.0}}
    rows = []
    inherited = {}
    for role in ("lru", "pairwise"):
        directory = tmp_path / f"closed-{role}"
        directory.mkdir()
        (directory / "result.json").write_text(
            json.dumps(result), encoding="utf-8"
        )
        (directory / "requests.jsonl").write_text("", encoding="utf-8")
        inherited[role] = directory

    native_calls = []
    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native",
        lambda *_args, **kwargs: native_calls.append(kwargs),
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.evaluate_capacity_point",
        lambda *_args, **_kwargs: {"passed": True, "failures": []},
    )
    report = _run_capacity(
        Namespace(
            output_dir=tmp_path / "out",
            trace=trace,
            request_rate=3.0,
            start_capacity=12,
            max_capacity=12,
            lru_start_capacity=None,
            lru_max_capacity=None,
            pairwise_start_capacity=None,
            pairwise_max_capacity=None,
            capacity_resolution=6,
            confirmations=1,
            minimum_reuse_rate=0.60,
            inherit_capacity=[
                f"lru:12={inherited['lru']}",
                f"pairwise:12={inherited['pairwise']}",
            ],
        )
    )

    assert native_calls == []
    assert report["evidence"]["lru"][0]["inherited"] is True
    assert report["evidence"]["pairwise"][0]["inherited"] is True
    assert report["evidence"]["pairwise"][0]["native_policy"] == "lru"


@pytest.mark.parametrize("drift", ["ids", "roots", "repeat", "order"])
def test_capacity_runner_rejects_cross_value_family_drift_before_native(
    tmp_path, monkeypatch, drift
) -> None:
    _write_capacity_contract(tmp_path / "12", 12)
    second = _write_capacity_contract(tmp_path / "24", 24)
    rows = [json.loads(line) for line in second.read_text().splitlines()]
    manifest_path = second.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if drift == "ids":
        replacements = {}
        for row in rows:
            if row["phase"] in ("recall", "rerecall"):
                old = row["request_id"]
                row["request_id"] = f"{old}-v2"
                replacements[old] = row["request_id"]
        contract = manifest["capacity_experiment"]
        contract["score_request_ids"] = [
            replacements[request_id] for request_id in contract["score_request_ids"]
        ]
        contract["score_request_ids_by_phase"] = {
            phase: [replacements[request_id] for request_id in request_ids]
            for phase, request_ids in contract["score_request_ids_by_phase"].items()
        }
    elif drift == "roots":
        for row in rows:
            row["content_path"] = [f"v2-{row['content_path'][0]}"]
    elif drift == "repeat":
        rows.append({**rows[-1], "request_id": "rerecall-repeat-f"})
    else:
        rows[0], rows[1] = rows[1], rows[0]
    second.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    native_calls = []
    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native",
        lambda *_args, **kwargs: (
            native_calls.append(kwargs["trace"])
            or ({"requests": {"request_rate": 1.0}}, [])
        ),
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.evaluate_capacity_point",
        lambda *_args, **_kwargs: {"passed": True, "failures": []},
    )
    with pytest.raises(RuntimeError, match="single-variable|scoring family"):
        _run_capacity(
            Namespace(
                output_dir=tmp_path / "out",
                trace=tmp_path / "{value}" / "requests.jsonl",
                request_rate=1.0,
                start_capacity=12,
                max_capacity=24,
                capacity_resolution=6,
                confirmations=1,
                minimum_reuse_rate=0.60,
            )
        )
    assert native_calls == [tmp_path / "12" / "requests.jsonl"]


def test_fixed_point_fails_when_prefix_improves_but_throughput_regresses() -> None:
    def result(throughput: float, reused: int, *, reference: bool) -> dict:
        return {
            "requests": {
                "request_throughput": throughput,
                "total_token_throughput": throughput * 100,
                "failed": 0,
                "slo_observations_complete": True,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": reused / 1000,
            },
            "output_comparison": {"all_match": reference},
        }

    summary = fixed_point_summary(
        result(3.0, 100, reference=False),
        result(2.84, 120, reference=True),
    )
    assert summary["prefix_strictly_improved"] is True
    assert summary["performance_non_regression"] is False
    assert summary["passed"] is False


def test_fixed_point_allows_five_percent_throughput_guardrail_and_slo_miss() -> None:
    def result(requests: float, tokens: float, reused: int) -> dict:
        return {
            "requests": {
                "request_throughput": requests,
                "total_token_throughput": tokens,
                "failed": 0,
                "slo_observations_complete": False,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": reused / 1000,
            },
            "request_performance": {
                "passed": False,
                "request_goodput": requests / 2,
            },
            "output_qualification": {"required": True, "valid": True},
        }

    summary = fixed_point_summary(
        result(3.0, 100.0, 100),
        result(2.85, 95.0, 120),
    )

    assert summary["performance_non_regression"] is True
    assert summary["slo_observations_complete"] is False
    assert summary["request_goodput"]["chain"] == 1.425
    assert summary["passed"] is True

    token_regression = fixed_point_summary(
        result(3.0, 100.0, 100),
        result(2.85, 94.9, 120),
    )
    assert token_regression["performance_non_regression"] is False
    assert token_regression["passed"] is False


def test_native_command_preserves_single_runner_and_same_resources() -> None:
    args = Namespace(
        model_path=Path("/models/qwen"),
        manifest=None,
        gpu_blocks=727,
        cpu_gb=1.0,
        ssd_gb=2.0,
        port=8000,
        native_arg=[],
    )
    command = build_native_command(
        args,
        policy="chain",
        trace=Path("trace/requests.jsonl"),
        output_dir=Path("out/chain"),
        request_rate=3.0,
        reference_result=Path("out/lru"),
    )
    assert command[1:3] == ["-m", "src.runtime.native_runner"]
    assert command[command.index("--policy") + 1] == "chain"
    assert command[command.index("--gpu-blocks") + 1] == "727"
    assert command[command.index("--reference-result") + 1] == "out/lru"

    baseline = build_native_command(
        args,
        policy="lru",
        trace=Path("trace/requests.jsonl"),
        output_dir=Path("out/lru"),
        request_rate=3.0,
        reference_result=None,
    )
    pairwise = build_native_command(
        args,
        policy="lru",
        trace=Path("trace/requests.jsonl"),
        output_dir=Path("out/pairwise"),
        request_rate=3.0,
        reference_result=Path("out/lru"),
        extra_native_args=("--ssd-last-copy-admission",),
    )
    assert "--ssd-last-copy-admission" not in baseline
    assert "--ssd-last-copy-admission" in pairwise
    assert pairwise[pairwise.index("--policy") + 1] == "lru"


def test_ab_can_inherit_closed_lru_directory(tmp_path, monkeypatch) -> None:
    def native(policy: str, reused: int, throughput: float) -> dict:
        return {
            "requests": {
                "duration_s": 1.0,
                "request_rate": 1.0,
                "request_throughput": 1.0,
                "total_token_throughput": throughput,
                "failed": 0,
                "slo_observations_complete": True,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": reused,
                "continuous_reuse_rate": reused / 200,
            },
            "output_comparison": {"all_match": policy == "chain"},
            "output_qualification": {"required": True, "valid": True},
        }

    rows = [
        {"success": True, "ttft_s": 0.1, "e2e_s": 0.2, "slo_ttft_s": 0.1, "slo_e2e_s": 0.2, "dispatch_lag_ms": 1.0}
    ]
    lru_dir = tmp_path / "closed-lru"
    lru_dir.mkdir()
    (lru_dir / "result.json").write_text(
        json.dumps(native("lru", 100, 100.0)), encoding="utf-8"
    )
    (lru_dir / "requests.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )
    calls = []

    def fake_run_native(_args, **kwargs):
        calls.append(kwargs)
        return native("chain", 120, 101.0), rows

    monkeypatch.setattr(
        "experiments.run_competition_metrics.run_native", fake_run_native
    )
    args = Namespace(
        output_dir=tmp_path / "ab",
        lru_dir=lru_dir,
        trace=Path("trace.jsonl"),
        request_rate=1.0,
    )

    report = _run_ab(args)

    assert report["inherited_lru"] is True
    assert report["fixed_point"]["passed"] is True
    assert len(calls) == 1
    assert calls[0]["policy"] == "chain"
    assert calls[0]["reference_result"] == lru_dir


def test_unconfirmed_boundary_cannot_publish_extension_factor() -> None:
    scorecard = build_competition_scorecard(
        capacity={
            "lru": BoundaryResult(10, 11, True, ()),
            "chain": BoundaryResult(15, 16, False, ()),
        }
    )
    assert scorecard["effective_context_extension_factor"] is None


def test_capacity_trace_requires_explicit_single_variable_contract(tmp_path) -> None:
    trace = tmp_path / "requests.jsonl"
    trace.write_text("", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 10)

    (tmp_path / "manifest.json").write_text(
        '{"capacity_experiment":{"schema_version":"saver.capacity-single-variable.v1",'
        '"variable":"working_set_prefixes","value":10,"invariant_id":"fixed-shape"}}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 10)

    trace = _write_capacity_contract(tmp_path, 12)
    assert validate_capacity_contract(trace, 12) == (
        "fixed-6-score-roots-equal-pressure-5-phases-v5"
    )
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["capacity_experiment"]["invariant_id"] = (
        "fixed-6-score-roots-equal-pressure-5-phases-v4"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)


def test_capacity_trace_contract_rejects_score_and_root_drift(tmp_path) -> None:
    trace = _write_capacity_contract(tmp_path, 12)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["capacity_experiment"]["score_request_ids_by_phase"]["recall"][0] = (
        "rerecall-a"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)
    for replacement in (
        list(SCORE_IDS_BY_PHASE["recall"][:5]),
        [*SCORE_IDS_BY_PHASE["recall"], "recall-extra"],
    ):
        trace = _write_capacity_contract(tmp_path, 12)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["capacity_experiment"]["score_request_ids_by_phase"][
            "recall"
        ] = replacement
        manifest["capacity_experiment"]["score_request_ids"] = [
            *replacement,
            *SCORE_IDS_BY_PHASE["rerecall"],
        ]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(RuntimeError, match="single-variable"):
            validate_capacity_contract(trace, 12)

    trace = _write_capacity_contract(tmp_path, 12)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    next(row for row in rows if row["request_id"] == "rerecall-a")[
        "content_path"
    ] = ["learn-z"]
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)

    trace = _write_capacity_contract(tmp_path, 12)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    next(row for row in rows if row["request_id"] == "recall-a")[
        "prefix_tokens"
    ] = 3
    next(row for row in rows if row["request_id"] == "recall-b")[
        "prefix_tokens"
    ] = 1
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)

    trace = _write_capacity_contract(tmp_path, 12)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    next(row for row in rows if row["request_id"] == "reshift-a")[
        "prefix_tokens"
    ] = 3
    next(row for row in rows if row["request_id"] == "reshift-b")[
        "prefix_tokens"
    ] = 1
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)

    trace = _write_capacity_contract(tmp_path, 12)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    next(row for row in rows if row["request_id"] == "shift-a")[
        "content_path"
    ] = ["learn-a"]
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)


@pytest.mark.parametrize(
    "drift", ["unbalanced", "suffix", "prompt", "eligibility", "block_tokens"]
)
def test_capacity_trace_contract_rejects_nonsteady_rows(tmp_path, drift) -> None:
    trace = _write_capacity_contract(tmp_path, 12)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if drift == "unbalanced":
        row = next(
            row for row in rows if row["request_id"] == "rerecall-b-repeat"
        )
        row["content_path"] = ["learn-a"]
    elif drift == "suffix":
        rows[0]["suffix_tokens"] = 2
        rows[0]["prompt_tokens"] += 1
    elif drift == "eligibility":
        row = next(row for row in rows if row["request_id"] == "recall-a")
        row["eligible_reuse_tokens"] = 0
    elif drift == "block_tokens":
        manifest_path = tmp_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["block_tokens"] = 8
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        for row in rows:
            row["block_tokens"] = 8
            row["prefix_tokens"] //= 2
            row["prompt_tokens"] = row["prefix_tokens"] + 1
            if row["request_id"] in SCORE_IDS:
                row["eligible_reuse_tokens"] = row["prefix_tokens"]
    else:
        rows[0]["prompt_tokens"] += 1
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="single-variable"):
        validate_capacity_contract(trace, 12)


def test_failed_native_subprocess_cannot_reuse_stale_result(tmp_path, monkeypatch) -> None:
    output = tmp_path / "old"
    output.mkdir()
    for name in ("result.json", "requests.jsonl"):
        path = output / name
        path.write_text("{}\n", encoding="utf-8")
        os.utime(path, ns=(1, 1))
    monkeypatch.setattr(
        "experiments.run_competition_metrics.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )
    args = Namespace(
        model_path=Path("model"),
        manifest=None,
        gpu_blocks=727,
        cpu_gb=1.0,
        ssd_gb=2.0,
        port=8000,
        native_arg=[],
    )
    with pytest.raises(RuntimeError, match="exited 1"):
        run_native(
            args,
            policy="lru",
            trace=Path("trace.jsonl"),
            output_dir=output,
        )


def test_capacity_can_assess_fresh_failed_boundary_point(tmp_path, monkeypatch) -> None:
    output = tmp_path / "failed-point"

    def completed(*_args, **_kwargs):
        output.mkdir()
        (output / "result.json").write_text(
            json.dumps({"requests": {"failed": 0}}) + "\n",
            encoding="utf-8",
        )
        (output / "requests.jsonl").write_text(
            json.dumps({"request_id": "one", "success": True}) + "\n",
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        "experiments.run_competition_metrics.subprocess.run", completed
    )
    monkeypatch.setattr(
        "experiments.run_competition_metrics.time.time_ns", lambda: 1
    )
    args = Namespace(
        model_path=Path("model"),
        manifest=None,
        gpu_blocks=727,
        cpu_gb=1.0,
        ssd_gb=2.0,
        port=8000,
        native_arg=[],
    )

    result, rows = run_native(
        args,
        policy="lru",
        trace=Path("trace.jsonl"),
        output_dir=output,
        accept_failed_point=True,
    )

    assert result["requests"]["failed"] == 0
    assert rows[0]["request_id"] == "one"


def test_scorecard_rejects_pre_audit_capacity_artifact(tmp_path) -> None:
    old = tmp_path / "old-capacity.json"
    old.write_text(
        json.dumps(
            {
                "capacity": {
                    "lru": {"max_passing": 10, "first_failing": 11, "confirmed": True, "records": []},
                    "chain": {"max_passing": 15, "first_failing": 16, "confirmed": True, "records": []},
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = _build_scorecard(
        Namespace(
            fixed_result=None,
            capacity_result=old,
            throughput_result=None,
            output_dir=tmp_path / "scorecard",
        )
    )
    assert report["effective_context_extension_factor"] is None
    assert report["legacy_evidence_rejected"]["capacity"] is True


def test_scorecard_preserves_pairwise_capacity_name(tmp_path) -> None:
    capacity = tmp_path / "capacity.json"
    capacity.write_text(
        json.dumps(
            {
                "capacity_contract": {"qualified": True},
                "capacity": {
                    "lru": {
                        "max_passing": 132,
                        "first_failing": 138,
                        "confirmed": True,
                        "records": [],
                    },
                    "pairwise": {
                        "max_passing": 372,
                        "first_failing": 378,
                        "confirmed": True,
                        "records": [],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    report = _build_scorecard(
        Namespace(
            fixed_result=None,
            capacity_result=capacity,
            throughput_result=None,
            output_dir=tmp_path / "scorecard",
        )
    )

    assert report["effective_context_extension_factor"] == pytest.approx(372 / 132)
    assert set(report["capacity"]) == {"lru", "pairwise"}


def test_fixed_point_uses_role_score_phases_fallback_and_tier() -> None:
    def result(tokens: int, rate: float, fallback: int, tier: bool) -> dict:
        return {
            "requests": {
                "request_throughput": 3.0,
                "total_token_throughput": 100.0,
                "failed": 0,
                "slo_observations_complete": True,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": tokens,
                "continuous_reuse_rate": rate,
                "by_phase": {
                    "recall": {
                        "continuous_reused_tokens": tokens,
                        "continuous_reuse_rate": rate,
                    }
                },
            },
            "request_performance": {"passed": True, "request_goodput": 3.0},
            "output_qualification": {"required": True, "valid": True},
            "saver": {"event_counts": {"promotion_fallback": fallback}},
            "tier_pressure_qualification": {"valid": tier},
        }

    summary = fixed_point_summary(
        result(100, 0.5, 1, True),
        result(120, 0.6, 2, True),
        role="adaptability",
        score_phases=("recall",),
    )
    assert summary["prefix_strictly_improved"] is True
    assert summary["fallback_non_regression"] is False
    assert summary["passed"] is False

    guardrail = fixed_point_summary(
        result(100, 0.5, 1, True),
        result(100, 0.5, 1, True),
        role="guardrail",
        score_phases=("recall",),
    )
    assert guardrail["prefix_requirement_met"] is True
    assert guardrail["passed"] is True

    missing_output_probe = result(100, 0.5, 0, True)
    del missing_output_probe["output_qualification"]
    assert fixed_point_summary(
        missing_output_probe,
        result(120, 0.6, 0, True),
        score_phases=("recall",),
    )["passed"] is False

    tier_failure = fixed_point_summary(
        result(100, 0.5, 0, True),
        result(120, 0.6, 0, False),
        score_phases=("recall",),
    )
    assert tier_failure["tier_qualified"] is False
    assert tier_failure["passed"] is False


def test_fixed_point_reports_phase_regression_without_rejecting_score_gain() -> None:
    def result(recall_tokens: int, recall_rate: float, rerecall_tokens: int) -> dict:
        total = recall_tokens + rerecall_tokens
        return {
            "requests": {
                "request_throughput": 3.0,
                "total_token_throughput": 100.0,
                "failed": 0,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": total,
                "continuous_reuse_rate": total / 400,
                "by_phase": {
                    "recall": {
                        "continuous_reused_tokens": recall_tokens,
                        "continuous_reuse_rate": recall_rate,
                    },
                    "rerecall": {
                        "continuous_reused_tokens": rerecall_tokens,
                        "continuous_reuse_rate": rerecall_tokens / 200,
                    },
                },
            },
            "output_qualification": {"required": True, "valid": True},
        }

    summary = fixed_point_summary(
        result(100, 0.50, 100),
        result(98, 0.49, 140),
        score_phases=("recall", "rerecall"),
    )

    assert summary["prefix_strictly_improved"] is True
    assert summary["prefix_requirement_met"] is True
    assert summary["phase_non_regression"] is False
    assert summary["continuous_reused_tokens_by_phase"]["recall"] == {
        "lru": 100,
        "chain": 98,
        "delta": -2,
        "reuse_rate_preserved": False,
    }
    assert summary["passed"] is True
