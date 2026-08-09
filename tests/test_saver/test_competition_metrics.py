from argparse import Namespace
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.run_competition_metrics import (
    _assess_capacity,
    _assess_exclusive_staging,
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
    assess_exclusive_staging_candidate,
    build_competition_scorecard,
    evaluate_capacity_point,
    evaluate_slo,
    fixed_point_summary,
    search_integer_boundary,
    search_sustainable_rate,
)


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
        "physical_prefix_reuse": {
            "valid": True,
            "continuous_reuse_rate": 0.20,
            "by_phase": {
                "learn": {
                    "valid": True,
                    "eligible_tokens": 100,
                    "continuous_reused_tokens": 0,
                },
                "recall": {
                    "valid": True,
                    "eligible_tokens": 100,
                    "continuous_reused_tokens": 70,
                },
                "rerecall": {
                    "valid": True,
                    "eligible_tokens": 300,
                    "continuous_reused_tokens": 170,
                },
            },
        },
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
    )
    assert assessment["passed"]
    assert assessment["continuous_reuse_rate"] == pytest.approx(0.60)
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
    )
    assert assessment["checks"]["data_plane_fallback_non_regression"] is False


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
            "physical_prefix_reuse": {
                "valid": True,
                "by_phase": {
                    "recall": {
                        "valid": True,
                        "eligible_tokens": 100,
                        "continuous_reused_tokens": reuse,
                    }
                },
            },
            "output_qualification": {"required": True, "valid": True},
            "saver": {
                "event_counts": {"promotion_fallback": 1},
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
        score_phases=("recall",),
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

    candidate_dir = tmp_path / "candidate"
    reference_dir = tmp_path / "reference"
    candidate_dir.mkdir()
    reference_dir.mkdir()
    (candidate_dir / "result.json").write_text(json.dumps(candidate), encoding="utf-8")
    (candidate_dir / "requests.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )
    (reference_dir / "result.json").write_text(json.dumps(reference), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"score_phases": ["recall"]}), encoding="utf-8")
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


def _phase_m_artifacts():
    requests = {
        "duration_s": 1.0,
        "request_rate": 3.0,
        "request_throughput": 2.5,
        "failed": 0,
        "total_token_throughput": 100.0,
    }
    physical = {
        "valid": True,
        "by_phase": {
            "recall": {
                "valid": True,
                "eligible_tokens": 100,
                "continuous_reused_tokens": 65,
            }
        },
    }
    geometry = {
        "valid": True,
        "gpu_logical_blocks": 160,
        "cpu_logical_blocks": 372,
        "ssd_logical_blocks": 434,
        "cpu_bytes": 1000,
        "ssd_bytes": 2000,
    }
    reference = {
        "policy": "lru",
        "requests": dict(requests),
        "physical_prefix_reuse": deepcopy(physical),
        "output_qualification": {"required": True, "valid": False},
        "run_contract": {"model": "qwen"},
        "saver": {"event_counts": {}, "cache_geometry": deepcopy(geometry)},
    }
    candidate = {
        "policy": "lru",
        "requests": dict(requests),
        "physical_prefix_reuse": deepcopy(physical),
        "output_qualification": {
            "required": True,
            "valid": True,
            "observed_target_sources": ["ssd_promotion"],
        },
        "run_contract": {"model": "qwen", "ssd_exclusive_staging": True},
        "saver": {
            "metrics_run_id": "phase-m",
            "event_counts": {
                "ssd_exclusive_staging_release": 1,
                "ssd_exclusive_write_around": 1,
            },
            "event_successes": {
                "ssd_load_complete": 1,
                "ssd_exclusive_staging_release": 1,
                "ssd_exclusive_write_around": 1,
            },
            "event_blocks": {
                "ssd_exclusive_staging_release": 2,
                "ssd_exclusive_write_around": 2,
            },
            "cache_geometry": deepcopy(geometry),
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [{
                    "key_sources": [
                        {"key_id": "k0", "source": "ssd_promotion"},
                        {"key_id": "k1", "source": "ssd_promotion"},
                    ]
                }],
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
    events = [{"completed_key_ids": ["k0", "k1"]}]
    return candidate, reference, rows, events


def _phase_m_assessment(candidate, reference, rows, events):
    return assess_exclusive_staging_candidate(
        candidate,
        rows,
        reference,
        events,
        score_phases=("recall",),
    )


def test_exclusive_staging_assessment_enforces_phase_m_contract() -> None:
    candidate, reference, rows, events = _phase_m_artifacts()
    assert _phase_m_assessment(candidate, reference, rows, events)["passed"] is True

    throughput = deepcopy(candidate)
    throughput["requests"]["request_throughput"] *= 0.95
    throughput["requests"]["total_token_throughput"] *= 0.95
    failed = _phase_m_assessment(throughput, reference, rows, events)
    assert failed["checks"]["request_throughput"] is False
    assert failed["checks"]["token_throughput"] is False

    fallback = deepcopy(candidate)
    fallback["saver"]["event_counts"] = {"promotion_fallback": 1}
    assert _phase_m_assessment(fallback, reference, rows, events)["checks"][
        "fallback_zero"
    ] is False

    no_actions = deepcopy(candidate)
    no_actions["saver"]["event_counts"][
        "ssd_exclusive_staging_release"
    ] = 0
    no_actions["saver"]["event_blocks"]["ssd_exclusive_write_around"] = 0
    failed = _phase_m_assessment(no_actions, reference, rows, events)
    assert failed["checks"]["release_action"] is False
    assert failed["checks"]["write_around_action"] is False

    assert _phase_m_assessment(
        candidate, reference, rows, [{"completed_key_ids": ["other"]}]
    )["checks"]["ssd_gpu_key_closure"] is False

    contract = deepcopy(candidate)
    contract["run_contract"]["model"] = "other"
    assert _phase_m_assessment(contract, reference, rows, events)["checks"][
        "run_contract"
    ] is False

    policy = deepcopy(candidate)
    policy["policy"] = "chain"
    assert _phase_m_assessment(policy, reference, rows, events)["checks"][
        "policy_lru"
    ] is False

    geometry = deepcopy(candidate)
    geometry["saver"]["cache_geometry"]["cpu_logical_blocks"] += 1
    assert _phase_m_assessment(geometry, reference, rows, events)["checks"][
        "cache_geometry"
    ] is False

    source = deepcopy(candidate)
    source["output_qualification"]["observed_target_sources"] = ["cpu_primary"]
    assert _phase_m_assessment(source, reference, rows, events)["checks"][
        "output_ssd_promotion"
    ] is False


def test_exclusive_staging_cli_ignores_probe_after_frozen_ssd_loads(tmp_path) -> None:
    candidate, reference, rows, _events = _phase_m_artifacts()
    candidate_dir = tmp_path / "candidate"
    reference_dir = tmp_path / "reference"
    events_dir = candidate_dir / "events"
    events_dir.mkdir(parents=True)
    reference_dir.mkdir()
    candidate["artifacts"] = {"events": str(events_dir)}
    (candidate_dir / "result.json").write_text(
        json.dumps(candidate), encoding="utf-8"
    )
    (candidate_dir / "requests.jsonl").write_text(
        json.dumps(rows[0]) + "\n", encoding="utf-8"
    )
    (reference_dir / "result.json").write_text(
        json.dumps(reference), encoding="utf-8"
    )
    (events_dir / "phase-m.scheduler.p1.jsonl").write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                {
                    "run_id": "phase-m",
                    "timestamp_ns": 1,
                    "event": "ssd_load_complete",
                    "success": True,
                    "completed_key_ids": ["k0", "k1"],
                },
                {
                    "run_id": "phase-m",
                    "timestamp_ns": 2,
                    "event": "ssd_load_complete",
                    "success": True,
                    "completed_key_ids": ["probe-only"],
                },
            )
        ) + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"score_phases": ["recall"]}), encoding="utf-8")

    assessment = _assess_exclusive_staging(
        Namespace(
            candidate_result=candidate_dir,
            candidate_requests=None,
            reference_result=reference_dir,
            manifest=manifest,
        )
    )

    assert assessment["passed"] is True
    assert assessment["measurement_ssd_load_event_count"] == 1
    assert assessment["ssd_load_completed_key_ids"] == ["k0", "k1"]


def test_capacity_runner_passes_manifest_score_phases(tmp_path, monkeypatch) -> None:
    trace = tmp_path / "960" / "requests.jsonl"
    trace.parent.mkdir()
    trace.write_text("", encoding="utf-8")
    (trace.parent / "manifest.json").write_text(
        json.dumps(
            {
                "score_phases": ["recall", "rerecall"],
                "capacity_experiment": {
                    "schema_version": "saver.capacity-single-variable.v1",
                    "variable": "working_set_blocks",
                    "value": 960,
                    "invariant_id": "fixed-shape",
                },
            }
        ),
        encoding="utf-8",
    )
    captured_phases = []

    def fake_evaluate(*_args, score_phases, **_kwargs):
        captured_phases.append(score_phases)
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
            start_capacity=960,
            max_capacity=960,
            capacity_resolution=240,
            confirmations=1,
            minimum_reuse_rate=0.60,
        )
    )

    assert report["capacity"]["lru"]["confirmed"] is True
    assert report["capacity"]["chain"]["confirmed"] is True
    assert captured_phases == [("recall", "rerecall")] * 2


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
        result(2.9, 120, reference=True),
    )
    assert summary["prefix_strictly_improved"] is True
    assert summary["performance_non_regression"] is False
    assert summary["passed"] is False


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
    assert validate_capacity_contract(trace, 10) == "fixed-shape"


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
