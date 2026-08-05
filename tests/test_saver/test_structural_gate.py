from __future__ import annotations

import copy
from pathlib import Path

import pytest

from experiments.policy_replay.__main__ import build_parser
from experiments.policy_replay.authority import (
    benchmark_bundle_lock_sha256,
    build_baseline_carry_forward,
    build_benchmark_bundle_lock,
)
from experiments.policy_replay.contracts import (
    ContractError,
    jsonl_bytes,
    load_json,
    sha256_bytes,
    sha256_json,
    write_json,
    write_jsonl,
)
from experiments.policy_replay.evaluation import (
    analyze_policy_run,
    build_policy_eval_run,
)
from experiments.policy_replay.materialize import build_access_stream
from experiments.policy_replay.replay import (
    LRUPolicy,
    ReplayConfig,
    replay_access_stream,
)
from experiments.policy_replay.structural_audit import CausalSurvivalAuditPolicy
from experiments.policy_replay.structural_gate import build_structural_adjudication
from experiments.policy_replay.structural_run import (
    _baseline_evaluation_view,
    run_structural_signal_audit,
)
from src.saver.scoring.prefix_survival import PrefixSurvivalRanker


SCENARIOS = (
    "agent",
    "code-scan",
    "cold-hot-migration",
    "conversation",
    "multi-tenant",
    "rag",
)
PHASES = ("cold", "learn", "shift", "adapt", "recall")
SOURCE_AUTHORITY_SHA = (
    "97d063b691e848cf909ff9f573d354d937d3bbd35b8c4946df6738b8ba2f33f8"
)
PERFORMANCE_COST_SHA = (
    "ebd65d417b9880a3205b53525993bc2940b2e7e8a69ea30d39b2b1929b17da6a"
)
LEGACY_COST_SHA = "f" * 64
PERFORMANCE_AUTHORITY = {
    "source_authority_sha256": SOURCE_AUTHORITY_SHA,
    "cost_profile_sha256": PERFORMANCE_COST_SHA,
    "decision_total_wall_sum_ns": 55_131_961_296,
    "decision_total_wall_p95_ns": 1_295_734.0,
    "net_prefix_saved_us": 16_774_036.393659942,
}


class _Tokenizer:
    def encode(self, prompt, add_special_tokens=False):
        assert add_special_tokens is False
        return [int(value) for value in prompt.split()]


def _artifacts():
    tokenizer = {
        "name_or_path": "tiny",
        "class": "_Tokenizer",
        "vocab_size": 128,
    }
    requests = [
        {
            "request_id": f"r{index}",
            "prompt": f"{index + 1} {index + 1}",
            "prompt_tokens": 2,
            "arrival_offset_ms": float(index),
            "phase": PHASES[index % len(PHASES)],
            "scenario": SCENARIOS[index % len(SCENARIOS)],
        }
        for index in range(18)
    ]
    rows, manifest = build_access_stream(
        requests,
        {
            "trace_sha256": "a" * 64,
            "trace_schema_version": "saver.adaptive-trace.v3",
            "tokenizer": tokenizer,
        },
        tokenizer=_Tokenizer(),
        geometry_identity={
            "model": "tiny-model",
            "revision": "frozen",
            "tokenizer": tokenizer,
            "logical_content_id_algorithm": "saver.policy-content-chain-sha256.v1",
            "native_hash_algorithm": "sha256",
            "namespace_identity": "structural-gate-test",
            "block_tokens": 2,
            "kv_group_count": 1,
            "row_bytes": 16,
            "logical_block_bytes": 16,
            "source": "unit-test-reviewed-geometry",
        },
    )
    baseline_policy = LRUPolicy()
    candidate_policy = CausalSurvivalAuditPolicy(
        ranker=PrefixSurvivalRanker(warmup_feedback=0)
    )
    config = ReplayConfig(
        capacity_bytes=16,
        mode="logical_production_bounded",
    )
    baseline_replay = replay_access_stream(rows, policy=baseline_policy, config=config)
    candidate_replay = replay_access_stream(rows, policy=candidate_policy, config=config)

    def evaluation(policy, replayed):
        decision_sha = sha256_bytes(jsonl_bytes(replayed.decision_rows))
        run = build_policy_eval_run(
            run_id=policy.policy_id,
            trace_role="calibration",
            argv=["structural-signal"],
            repository_commit="test",
            repository_dirty=False,
            access_manifest=manifest,
            access_stream_sha256=manifest["access_stream_sha256"],
            access_manifest_sha256=sha256_json(manifest),
            decision_trace_sha256=decision_sha,
            oracle_sha256=None,
            cost_profile_sha256=None,
            policy_id=policy.policy_id,
            is_oracle=False,
            adapter_source_sha256="b" * 64,
            policy_config=dict(getattr(policy, "policy_config", {})),
            capacity_bytes=16,
            replay_mode="logical_production_bounded",
            replay_started_ns=1,
            replay_finished_ns=2,
        )
        return analyze_policy_run(
            access_rows=rows,
            access_manifest=manifest,
            decision_rows=replayed.decision_rows,
            run_manifest=run,
            access_manifest_sha256=sha256_json(manifest),
            decision_trace_sha256=decision_sha,
            run_manifest_sha256=sha256_json(run),
        )

    return (
        rows,
        evaluation(baseline_policy, baseline_replay),
        evaluation(candidate_policy, candidate_replay),
        candidate_replay.decision_rows,
        candidate_policy.snapshot(),
    )


def _set_segment(segment, *, continuous):
    segment.update(
        eligible_prefix_tokens=10_000,
        ordinary_hit_tokens=10_000,
        continuous_prefix_hit_tokens=continuous,
        ordinary_hit_rate=1.0,
        continuous_prefix_hit_rate=continuous / 10_000,
    )


def _set_cost(
    evaluation,
    *,
    cost_profile_sha256,
    net_prefix_saved_us,
    timing_sum_ns,
):
    continuous = evaluation["metrics"]["overall"][
        "continuous_prefix_hit_tokens"
    ]
    assert continuous > 0
    timing = evaluation["metrics"]["decision_timing"]
    timing.update(
        scope="decision_total_wall",
        sum_ns=timing_sum_ns,
        mean_ns=timing_sum_ns / timing["count"],
        p50_ns=1_000_000.0,
        p95_ns=3_000_000.0,
        p99_ns=4_000_000.0,
    )
    decision_wall_us = timing_sum_ns / 1_000.0
    recompute_us_per_token = (
        net_prefix_saved_us + decision_wall_us
    ) / continuous
    cost = evaluation["metrics"]["cost"]
    cost.update(
        available=True,
        recompute_us_per_token=recompute_us_per_token,
        cpu_load_us_per_token=0.0,
        avoided_recompute_us=recompute_us_per_token * continuous,
        cpu_load_us=0.0,
        decision_wall_us=decision_wall_us,
        decision_timing_scope="decision_total_wall",
        net_prefix_saved_us=net_prefix_saved_us,
    )
    evaluation["identity"]["cost_profile_sha256"] = cost_profile_sha256
    qualification = evaluation["qualification"]
    qualification.update(
        cost_available=True,
        semantic_stable=True,
        logical_replay_candidate_eligible=True,
    )


def _make_legacy_select_wall(
    evaluation,
    *,
    net_prefix_saved_us,
    select_p95_ns,
):
    timing = evaluation["metrics"].pop("decision_timing")
    decision_cpu = evaluation["metrics"]["decision_cpu"]
    decision_cpu["p95_ns"] = select_p95_ns
    continuous = evaluation["metrics"]["overall"][
        "continuous_prefix_hit_tokens"
    ]
    decision_wall_us = decision_cpu["sum_ns"] / 1_000.0
    recompute_us_per_token = (
        net_prefix_saved_us + decision_wall_us
    ) / continuous
    evaluation["metrics"]["cost"].update(
        available=True,
        recompute_us_per_token=recompute_us_per_token,
        cpu_load_us_per_token=0.0,
        avoided_recompute_us=recompute_us_per_token * continuous,
        cpu_load_us=0.0,
        decision_wall_us=decision_wall_us,
        decision_timing_scope="select_wall_legacy_fallback",
        net_prefix_saved_us=net_prefix_saved_us,
    )
    qualification = evaluation["qualification"]
    qualification.update(
        cost_available=True,
        semantic_stable=True,
        logical_replay_candidate_eligible=True,
    )
    assert timing["scope"] == "decision_total_wall"


def test_structural_signal_gate_uses_dense_high_pressure_and_six_scenarios():
    rows, baseline, candidate, decisions, snapshot = _artifacts()
    for segment in (
        baseline["metrics"]["overall"],
        *baseline["metrics"]["by_phase"].values(),
        *baseline["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_000)
    for segment in (
        candidate["metrics"]["overall"],
        *candidate["metrics"]["by_phase"].values(),
        *candidate["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_200)
    snapshot["ranker"]["dense_feedback_updates"] = 1_000
    report = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=candidate,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
    )
    assert report["decision"]["signal_go"] is True
    assert report["decision"]["fast_go"] is False
    assert report["measurements"]["overall_continuous_gain_pp"] == pytest.approx(2.0)
    assert report["measurements"]["adaptive_scenario_count"] == 6

    dirty = copy.deepcopy(candidate)
    dirty["qualification"]["repository_clean"] = False
    dirty_report = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=dirty,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
    )
    assert dirty_report["decision"]["signal_go"] is False
    assert dirty_report["gates"]["signal"]["candidate_repository_clean"] is False

    regressed = copy.deepcopy(candidate)
    _set_segment(
        regressed["metrics"]["by_scenario"][SCENARIOS[0]],
        continuous=4_900,
    )
    failed = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=regressed,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
    )
    assert failed["decision"]["signal_go"] is False
    assert failed["gates"]["signal"]["maximum_scenario_loss_at_most_0_25pp"] is False


def test_structural_fast_gate_uses_explicit_total_wall_override():
    rows, baseline, candidate, decisions, snapshot = _artifacts()
    for segment in (
        baseline["metrics"]["overall"],
        *baseline["metrics"]["by_phase"].values(),
        *baseline["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_000)
    for segment in (
        candidate["metrics"]["overall"],
        *candidate["metrics"]["by_phase"].values(),
        *candidate["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_200)
    snapshot["ranker"]["dense_feedback_updates"] = 1_000

    baseline["identity"]["cost_profile_sha256"] = LEGACY_COST_SHA
    _make_legacy_select_wall(
        baseline,
        net_prefix_saved_us=PERFORMANCE_AUTHORITY["net_prefix_saved_us"] * 10,
        select_p95_ns=1.0,
    )
    candidate_net = PERFORMANCE_AUTHORITY["net_prefix_saved_us"] * 0.95
    _set_cost(
        candidate,
        cost_profile_sha256=PERFORMANCE_COST_SHA,
        net_prefix_saved_us=candidate_net,
        timing_sum_ns=60_000_000_000,
    )

    report = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=candidate,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
        baseline_performance_authority=PERFORMANCE_AUTHORITY,
        baseline_native_claim_sanitized=True,
    )

    assert report["decision"]["fast_go"] is True
    assert report["identity"][
        "baseline_performance_source_authority_sha256"
    ] == SOURCE_AUTHORITY_SHA
    assert report["measurements"]["baseline_decision_total_wall_sum_ns"] == (
        55_131_961_296
    )
    assert report["measurements"]["baseline_decision_total_wall_p95_ns"] == (
        1_295_734.0
    )
    assert report["measurements"]["baseline_net_prefix_saved_us"] == (
        16_774_036.393659942
    )
    assert report["measurements"]["candidate_net_saving_lru_ratio"] == (
        pytest.approx(0.95)
    )
    assert report["measurements"]["decision_p95_lru_ratio"] == pytest.approx(
        3_000_000.0 / 1_295_734.0
    )
    assert report["baseline_legacy"] == {
        "cost_profile_sha256": LEGACY_COST_SHA,
        "decision_timing_scope": "select_wall_legacy_fallback",
        "native_candidate_eligible_claim_sanitized": True,
        "cost_profile_override_applied": True,
        "cost_profile_differs_from_performance_authority": True,
    }


def test_structural_fast_gate_rejects_legacy_candidate_timing_and_wrong_cost():
    rows, baseline, candidate, decisions, snapshot = _artifacts()
    for segment in (
        baseline["metrics"]["overall"],
        *baseline["metrics"]["by_phase"].values(),
        *baseline["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_000)
    for segment in (
        candidate["metrics"]["overall"],
        *candidate["metrics"]["by_phase"].values(),
        *candidate["metrics"]["by_scenario"].values(),
    ):
        _set_segment(segment, continuous=5_200)
    snapshot["ranker"]["dense_feedback_updates"] = 1_000
    candidate["identity"]["cost_profile_sha256"] = LEGACY_COST_SHA
    _make_legacy_select_wall(
        candidate,
        net_prefix_saved_us=PERFORMANCE_AUTHORITY["net_prefix_saved_us"],
        select_p95_ns=1.0,
    )

    report = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=candidate,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
        baseline_performance_authority=PERFORMANCE_AUTHORITY,
    )
    assert report["decision"]["fast_go"] is False
    assert report["gates"]["fast"]["candidate_total_wall_available"] is False
    assert report["gates"]["fast"]["cost_identity_match"] is False
    assert report["measurements"]["candidate_decision_total_wall_p95_ns"] is None
    assert report["measurements"]["candidate_net_prefix_saved_us"] is None


def test_structural_signal_cli_is_explicitly_authority_bound():
    parsed = build_parser().parse_args(
        [
            "structural-signal",
            "--access",
            "access.jsonl",
            "--access-manifest",
            "access.manifest.json",
            "--bundle-lock",
            "bundle.json",
            "--baseline-carry-forward",
            "carry.json",
            "--baseline-current-identity",
            "identity.json",
            "--baseline-evaluation",
            "lru-evaluation.json",
            "--capacity-bytes",
            "16",
            "--run-id",
            "structural-test",
            "--output-dir",
            "output",
        ]
    )
    assert parsed.command == "structural-signal"
    assert parsed.cost_profile is None
    assert parsed.cost_samples is None


def test_structural_signal_runner_publishes_one_atomic_analysis_bundle(
    tmp_path: Path,
):
    rows, baseline, _, _, _ = _artifacts()
    baseline["qualification"]["native_candidate_eligible"] = True
    access_path = tmp_path / "access.jsonl"
    access_manifest_path = tmp_path / "access.manifest.json"
    access_sha = write_jsonl(access_path, rows)
    _, manifest = build_access_stream(
        [
            {
                "request_id": f"r{index}",
                "prompt": f"{index + 1} {index + 1}",
                "prompt_tokens": 2,
                "arrival_offset_ms": float(index),
                "phase": PHASES[index % len(PHASES)],
                "scenario": SCENARIOS[index % len(SCENARIOS)],
            }
            for index in range(18)
        ],
        {
            "trace_sha256": "a" * 64,
            "trace_schema_version": "saver.adaptive-trace.v3",
            "tokenizer": {
                "name_or_path": "tiny",
                "class": "_Tokenizer",
                "vocab_size": 128,
            },
        },
        tokenizer=_Tokenizer(),
        geometry_identity={
            "model": "tiny-model",
            "revision": "frozen",
            "tokenizer": {
                "name_or_path": "tiny",
                "class": "_Tokenizer",
                "vocab_size": 128,
            },
            "logical_content_id_algorithm": "saver.policy-content-chain-sha256.v1",
            "native_hash_algorithm": "sha256",
            "namespace_identity": "structural-gate-test",
            "block_tokens": 2,
            "kv_group_count": 1,
            "row_bytes": 16,
            "logical_block_bytes": 16,
            "source": "unit-test-reviewed-geometry",
        },
    )
    access_manifest_sha = write_json(access_manifest_path, manifest)
    assert access_sha == manifest["access_stream_sha256"]

    structural_argv = [
        "structural-signal",
        "--capacity-bytes",
        "16",
    ]
    resource = {
        "lane": "policy_replay",
        "capacity_bytes": 16,
        "replay_mode": "logical_production_bounded",
        "workload_gpu_blocks": None,
    }
    bundle = build_benchmark_bundle_lock(
        producer_commit="1" * 40,
        producer_dirty=False,
        trace={
            "schema_version": "saver.adaptive-trace.v3",
            "payload_sha256": manifest["trace_identity"]["trace_sha256"],
            "manifest_sha256": "b" * 64,
        },
        policy_access={
            "schema_version": manifest["schema_version"],
            "payload_sha256": access_sha,
            "manifest_sha256": access_manifest_sha,
        },
        oracle=None,
        workload={
            "model_id": manifest["geometry"]["model"],
            "model_revision": manifest["geometry"]["revision"],
            "tokenizer_sha256": sha256_json(manifest["geometry"]["tokenizer"]),
            "geometry_sha256": sha256_json(manifest["geometry"]),
            "arrival_sha256": manifest["trace_identity"][
                "arrival_identity_sha256"
            ],
            "resource_sha256": sha256_json(resource),
            "lane": resource["lane"],
            "argv": structural_argv,
            "argv_sha256": sha256_json(structural_argv),
            "capacity_bytes": resource["capacity_bytes"],
            "replay_mode": resource["replay_mode"],
            "workload_gpu_blocks": resource["workload_gpu_blocks"],
        },
        metric_contracts=[
            "saver.physical-prefix-reuse.v1",
            "saver.policy-evaluation.v1",
        ],
    )
    bundle_path = tmp_path / "bundle.json"
    write_json(bundle_path, bundle)
    baseline_path = tmp_path / "lru-evaluation.json"
    baseline_sha = write_json(baseline_path, baseline)
    baseline_bytes = baseline_path.read_bytes()
    authority = build_baseline_carry_forward(
        scope="semantic",
        bundle_lock_sha256=benchmark_bundle_lock_sha256(bundle),
        lru_policy_sha256="d" * 64,
        runner_sha256="e" * 64,
        metric_contracts_sha256="f" * 64,
        result_sha256=baseline_sha,
    )
    authority_path = tmp_path / "carry.json"
    identity_path = tmp_path / "identity.json"
    write_json(authority_path, authority)
    write_json(identity_path, authority["identity"])

    output_dir = tmp_path / "result"
    result = run_structural_signal_audit(
        access_path=access_path,
        access_manifest_path=access_manifest_path,
        bundle_lock_path=bundle_path,
        baseline_carry_forward_path=authority_path,
        baseline_current_identity_path=identity_path,
        baseline_evaluation_path=baseline_path,
        capacity_bytes=16,
        output_dir=output_dir,
        run_id="synthetic-structural-signal",
        argv=structural_argv,
    )
    assert output_dir.is_dir()
    assert result["heldout_authorized"] is False
    assert result["native_ab_authorized"] is False
    assert result["baseline_native_claim_sanitized"] is True
    assert result["baseline_performance_source_authority_sha256"] is None
    assert baseline_path.read_bytes() == baseline_bytes
    adjudication = load_json(output_dir / "adjudication.json")
    assert adjudication["baseline_legacy"][
        "native_candidate_eligible_claim_sanitized"
    ] is True
    assert adjudication["baseline_legacy"]["cost_profile_override_applied"] is False
    assert adjudication["gates"]["fast"]["performance_authority_available"] is False
    assert adjudication["measurements"][
        "baseline_decision_total_wall_sum_ns"
    ] is None
    assert adjudication["measurements"]["baseline_net_prefix_saved_us"] is None
    assert not list(tmp_path.glob(".structural-signal-*"))


def test_structural_baseline_compatibility_allows_only_native_claim_sanitize():
    _, baseline, _, _, _ = _artifacts()
    baseline["qualification"]["native_candidate_eligible"] = True
    compatible, sanitized = _baseline_evaluation_view(baseline)
    assert sanitized is True
    assert compatible["qualification"]["native_candidate_eligible"] is False
    assert baseline["qualification"]["native_candidate_eligible"] is True

    invalid = copy.deepcopy(baseline)
    invalid["qualification"]["fallback_free"] = not invalid["qualification"][
        "fallback_free"
    ]
    with pytest.raises(ContractError, match="errors beyond"):
        _baseline_evaluation_view(invalid)
