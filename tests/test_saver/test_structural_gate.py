from __future__ import annotations

import copy
from pathlib import Path

import pytest

from experiments.policy_replay import structural_run as structural_run_module
from experiments.policy_replay.artifacts import build_cost_profile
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
    build_candidate_external_logical_cost_proxy,
    run_structural_signal_audit,
    validate_external_logical_cost_inputs,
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
        manifest,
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


def _set_no_cost_total_wall(
    evaluation,
    *,
    timing_sum_ns,
    timing_p95_ns=3_000_000.0,
):
    timing = evaluation["metrics"]["decision_timing"]
    timing.update(
        scope="decision_total_wall",
        sum_ns=timing_sum_ns,
        mean_ns=timing_sum_ns / timing["count"],
        p50_ns=1_000_000.0,
        p95_ns=timing_p95_ns,
        p99_ns=4_000_000.0,
    )
    cost = evaluation["metrics"]["cost"]
    cost.update(
        decision_wall_us=timing_sum_ns / 1_000.0,
        decision_timing_scope="decision_total_wall",
    )
    evaluation["qualification"]["semantic_stable"] = True


def _external_proxy_for_target(
    evaluation,
    *,
    target_net_prefix_saved_us,
    cost_profile_sha256=PERFORMANCE_COST_SHA,
):
    continuous = evaluation["metrics"]["overall"][
        "continuous_prefix_hit_tokens"
    ]
    timing_sum_ns = evaluation["metrics"]["decision_timing"]["sum_ns"]
    block_tokens = 2
    cpu_load_p50 = 0.0
    recompute_p50 = (
        target_net_prefix_saved_us + timing_sum_ns / 1_000.0
    ) / (continuous / block_tokens)
    avoided = continuous / block_tokens * recompute_p50
    cpu_load = continuous / block_tokens * cpu_load_p50
    return {
        "schema_version": "saver.structural-external-logical-cost-proxy.v1",
        "scope": "external_logical_proxy_not_native_performance",
        "source": {
            "cost_profile_sha256": cost_profile_sha256,
            "cost_samples_sha256": "a" * 64,
            "cost_profile_commit": "1" * 40,
            "candidate_repository_commit": "2" * 40,
            "commit_equality_exempted": True,
        },
        "identity": {
            "model_id": "tiny-model",
            "model_revision": "frozen",
            "tokenizer_sha256": "b" * 64,
            "geometry_sha256": evaluation["identity"]["geometry_sha256"],
            "block_tokens": block_tokens,
            "context_tokens": 2,
        },
        "formula": {
            "expression": (
                "continuous_prefix_hit_tokens / block_tokens * "
                "(recompute_p50_us_per_block - cpu_load_p50_us_per_block) "
                "- decision_total_wall_sum_ns / 1000"
            ),
            "continuous_prefix_hit_tokens": continuous,
            "recompute_p50_us_per_block": recompute_p50,
            "cpu_load_p50_us_per_block": cpu_load_p50,
            "avoided_recompute_us": avoided,
            "cpu_load_us": cpu_load,
            "decision_total_wall_sum_ns": timing_sum_ns,
            "decision_total_wall_us": timing_sum_ns / 1_000.0,
            "net_prefix_saved_us": target_net_prefix_saved_us,
        },
        "claim_boundary": {
            "logical_proxy_only": True,
            "native_performance": False,
            "physical_hit": False,
            "goodput_or_throughput": False,
        },
    }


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
    rows, _, baseline, candidate, decisions, snapshot = _artifacts()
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
    rows, _, baseline, candidate, decisions, snapshot = _artifacts()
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
    _set_no_cost_total_wall(
        candidate,
        timing_sum_ns=60_000_000_000,
    )
    candidate_proxy = _external_proxy_for_target(
        candidate,
        target_net_prefix_saved_us=candidate_net,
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
        candidate_external_cost_proxy=candidate_proxy,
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
    assert report["identity"]["candidate_cost_profile_sha256"] is None
    assert report["identity"]["candidate_external_cost_profile_sha256"] == (
        PERFORMANCE_COST_SHA
    )
    assert report["candidate_external_proxy"]["claim_boundary"][
        "native_performance"
    ] is False
    assert report["baseline_legacy"] == {
        "cost_profile_sha256": LEGACY_COST_SHA,
        "decision_timing_scope": "select_wall_legacy_fallback",
        "native_candidate_eligible_claim_sanitized": True,
        "cost_profile_override_applied": True,
        "cost_profile_differs_from_performance_authority": True,
    }


def test_structural_fast_gate_rejects_wrong_external_cost_and_legacy_timing():
    rows, _, baseline, candidate, decisions, snapshot = _artifacts()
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
    _set_no_cost_total_wall(
        candidate,
        timing_sum_ns=60_000_000_000,
    )
    wrong_cost_proxy = _external_proxy_for_target(
        candidate,
        target_net_prefix_saved_us=PERFORMANCE_AUTHORITY[
            "net_prefix_saved_us"
        ],
        cost_profile_sha256=LEGACY_COST_SHA,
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
        candidate_external_cost_proxy=wrong_cost_proxy,
    )
    assert report["decision"]["fast_go"] is False
    assert report["gates"]["fast"]["candidate_total_wall_available"] is True
    assert report["gates"]["fast"]["cost_identity_match"] is False
    assert report["measurements"]["candidate_net_prefix_saved_us"] == pytest.approx(
        PERFORMANCE_AUTHORITY["net_prefix_saved_us"]
    )

    legacy_candidate = copy.deepcopy(candidate)
    legacy_candidate["metrics"].pop("decision_timing")
    legacy_candidate["metrics"]["cost"].update(
        decision_wall_us=(
            legacy_candidate["metrics"]["decision_cpu"]["sum_ns"] / 1_000.0
        ),
        decision_timing_scope="select_wall_legacy_fallback",
    )
    legacy_report = build_structural_adjudication(
        access_rows=rows,
        baseline_evaluation=baseline,
        candidate_evaluation=legacy_candidate,
        candidate_decisions=decisions,
        policy_snapshot=snapshot,
        baseline_authority_eligible=True,
        bundle_lock_sha256="c" * 64,
        baseline_evaluation_sha256="d" * 64,
        candidate_evaluation_sha256="e" * 64,
        baseline_performance_authority=PERFORMANCE_AUTHORITY,
    )
    assert legacy_report["decision"]["fast_go"] is False
    assert legacy_report["gates"]["fast"]["candidate_total_wall_available"] is False
    assert legacy_report["measurements"][
        "candidate_decision_total_wall_p95_ns"
    ] is None


def _write_external_cost_inputs(tmp_path, rows, manifest, *, identity_mutate=None):
    samples = [
        {
            "action": "recompute",
            "duration_us": 100.0,
            "unit": "physical_logical_block",
        },
        {
            "action": "cpu_load",
            "duration_us": 10.0,
            "unit": "physical_logical_block",
        },
    ]
    geometry = manifest["geometry"]
    identity = {
        "commit": "1" * 40,
        "model": geometry["model"],
        "revision": geometry["revision"],
        "tokenizer": geometry["tokenizer"],
        "geometry": copy.deepcopy(geometry),
        "geometry_sha256": sha256_json(geometry),
        "block_tokens": geometry["block_tokens"],
        "kv_group_count": geometry["kv_group_count"],
        "row_bytes": geometry["row_bytes"],
        "logical_block_bytes": geometry["logical_block_bytes"],
        "context": str(
            max(
                sum(
                    int(row["token_count"])
                    for row in rows
                    if row["request_id"] == request_id
                )
                for request_id in {row["request_id"] for row in rows}
            )
        ),
        "resource": "carried-test-resource",
    }
    if identity_mutate is not None:
        identity_mutate(identity)
    profile = build_cost_profile(identity=identity, samples=samples)
    profile_path = tmp_path / "cost-profile.json"
    samples_path = tmp_path / "cost-samples.jsonl"
    profile_sha = write_json(profile_path, profile)
    samples_sha = write_jsonl(samples_path, samples)
    authority = {
        **PERFORMANCE_AUTHORITY,
        "cost_profile_sha256": profile_sha,
    }
    return profile_path, samples_path, samples, authority, samples_sha


def test_external_cost_helper_accepts_different_commit_and_builds_proxy(tmp_path):
    rows, manifest, _, candidate, _, _ = _artifacts()
    profile_path, samples_path, _, authority, samples_sha = (
        _write_external_cost_inputs(tmp_path, rows, manifest)
    )
    validated = validate_external_logical_cost_inputs(
        cost_profile_path=profile_path,
        cost_samples_path=samples_path,
        access_rows=rows,
        access_manifest=manifest,
        performance_authority=authority,
        candidate_repository_commit="2" * 40,
    )
    assert validated["cost_profile_commit"] == "1" * 40
    assert validated["candidate_repository_commit"] == "2" * 40
    assert validated["cost_samples_sha256"] == samples_sha

    proxy = build_candidate_external_logical_cost_proxy(
        validated_cost=validated,
        candidate_evaluation=candidate,
    )
    assert candidate["identity"]["cost_profile_sha256"] is None
    assert candidate["metrics"]["cost"]["available"] is False
    assert proxy["source"]["commit_equality_exempted"] is True
    assert proxy["claim_boundary"]["native_performance"] is False


@pytest.mark.parametrize("failure", ["samples", "geometry", "context", "cost_sha"])
def test_external_cost_helper_fails_closed_on_identity_or_authority(
    tmp_path, failure
):
    rows, manifest, _, _, _, _ = _artifacts()

    def mutate(identity):
        if failure == "geometry":
            identity["geometry"]["block_tokens"] += 1
        elif failure == "context":
            identity["context"] = "3"

    profile_path, samples_path, samples, authority, _ = (
        _write_external_cost_inputs(
            tmp_path,
            rows,
            manifest,
            identity_mutate=mutate,
        )
    )
    if failure == "samples":
        changed = copy.deepcopy(samples)
        changed[0]["duration_us"] += 1.0
        write_jsonl(samples_path, changed)
    elif failure == "cost_sha":
        authority["cost_profile_sha256"] = "0" * 64

    with pytest.raises(ContractError):
        validate_external_logical_cost_inputs(
            cost_profile_path=profile_path,
            cost_samples_path=samples_path,
            access_rows=rows,
            access_manifest=manifest,
            performance_authority=authority,
            candidate_repository_commit="2" * 40,
        )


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


def _runner_arguments(tmp_path: Path, *, performance: bool):
    rows, manifest, baseline, _, _, _ = _artifacts()
    baseline["qualification"]["native_candidate_eligible"] = True
    access_path = tmp_path / "access.jsonl"
    access_manifest_path = tmp_path / "access.manifest.json"
    access_sha = write_jsonl(access_path, rows)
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
    performance_authority = None
    cost_profile_path = None
    cost_samples_path = None
    if performance:
        (
            cost_profile_path,
            cost_samples_path,
            _,
            performance_authority,
            _,
        ) = _write_external_cost_inputs(tmp_path, rows, manifest)
    authority = build_baseline_carry_forward(
        scope="performance" if performance else "semantic",
        bundle_lock_sha256=benchmark_bundle_lock_sha256(bundle),
        lru_policy_sha256="d" * 64,
        runner_sha256="e" * 64,
        metric_contracts_sha256="f" * 64,
        result_sha256=baseline_sha,
        environment_sha256="c" * 64 if performance else None,
        performance=performance_authority,
    )
    authority_path = tmp_path / "carry.json"
    identity_path = tmp_path / "identity.json"
    write_json(authority_path, authority)
    write_json(identity_path, authority["identity"])

    output_dir = tmp_path / "result"
    arguments = {
        "access_path": access_path,
        "access_manifest_path": access_manifest_path,
        "bundle_lock_path": bundle_path,
        "baseline_carry_forward_path": authority_path,
        "baseline_current_identity_path": identity_path,
        "baseline_evaluation_path": baseline_path,
        "capacity_bytes": 16,
        "output_dir": output_dir,
        "run_id": "synthetic-structural-signal",
        "argv": structural_argv,
        "cost_profile_path": cost_profile_path,
        "cost_samples_path": cost_samples_path,
    }
    return arguments, baseline_path, baseline_bytes


def test_structural_signal_runner_publishes_no_cost_candidate_and_proxy(
    tmp_path: Path,
):
    arguments, baseline_path, baseline_bytes = _runner_arguments(
        tmp_path, performance=True
    )
    output_dir = arguments["output_dir"]
    result = run_structural_signal_audit(**arguments)
    assert output_dir.is_dir()
    assert result["heldout_authorized"] is False
    assert result["native_ab_authorized"] is False
    assert result["baseline_native_claim_sanitized"] is True
    assert result["baseline_performance_source_authority_sha256"] == (
        SOURCE_AUTHORITY_SHA
    )
    assert baseline_path.read_bytes() == baseline_bytes
    run_manifest = load_json(output_dir / "run-manifest.json")
    evaluation = load_json(output_dir / "evaluation.json")
    assert run_manifest["inputs"]["cost_profile_sha256"] is None
    assert evaluation["identity"]["cost_profile_sha256"] is None
    assert evaluation["metrics"]["cost"]["available"] is False
    adjudication = load_json(output_dir / "adjudication.json")
    assert adjudication["baseline_legacy"][
        "native_candidate_eligible_claim_sanitized"
    ] is True
    assert adjudication["baseline_legacy"]["cost_profile_override_applied"] is True
    assert adjudication["gates"]["fast"]["performance_authority_available"] is True
    assert adjudication["gates"]["fast"]["candidate_evaluation_no_cost"] is True
    assert adjudication["candidate_external_proxy"]["scope"] == (
        "external_logical_proxy_not_native_performance"
    )
    assert adjudication["candidate_external_proxy"]["claim_boundary"][
        "native_performance"
    ] is False
    assert adjudication["candidate_external_proxy"]["source"][
        "cost_profile_commit"
    ] != run_manifest["repository"]["commit"]
    assert adjudication["candidate_external_proxy"]["source"][
        "candidate_repository_commit"
    ] == run_manifest["repository"]["commit"]
    assert (output_dir / "external-cost-profile.json").is_file()
    assert (output_dir / "external-cost-samples.jsonl").is_file()
    assert (output_dir / "external-cost-proxy.json").is_file()
    assert not Path(f"{output_dir}.failed-analysis").exists()
    assert not list(tmp_path.glob(".structural-signal-*"))


def test_structural_runner_preserves_post_replay_analysis_failure(
    tmp_path: Path, monkeypatch
):
    arguments, _, _ = _runner_arguments(tmp_path, performance=True)

    def fail_adjudication(**kwargs):
        raise ContractError("synthetic post-replay analysis failure")

    monkeypatch.setattr(
        structural_run_module,
        "build_structural_adjudication",
        fail_adjudication,
    )
    with pytest.raises(ContractError, match="synthetic post-replay"):
        run_structural_signal_audit(**arguments)

    output_dir = arguments["output_dir"]
    failed_dir = Path(f"{output_dir}.failed-analysis")
    assert not output_dir.exists()
    assert failed_dir.is_dir()
    failure = load_json(failed_dir / "failure.json")
    assert failure["replay_completed"] is True
    assert failure["postprocess_ready"] is True
    assert failure["exception"] == {
        "type": "ContractError",
        "message": "synthetic post-replay analysis failure",
    }
    assert failure["repository"] == load_json(
        failed_dir / "run-manifest.json"
    )["repository"]
    for filename in (
        "decision-trace.jsonl",
        "run-manifest.json",
        "policy-state.json",
        "evaluation.json",
        "external-cost-profile.json",
        "external-cost-samples.jsonl",
        "external-cost-proxy.json",
    ):
        assert (failed_dir / filename).is_file()
    assert failure["artifacts"]["decision_trace_sha256"] == sha256_bytes(
        (failed_dir / "decision-trace.jsonl").read_bytes()
    )
    assert load_json(failed_dir / "evaluation.json")["identity"][
        "cost_profile_sha256"
    ] is None
    assert not list(tmp_path.glob(".structural-signal-*"))


def test_structural_runner_cleans_pre_replay_failure_and_rejects_failed_dir(
    tmp_path: Path, monkeypatch
):
    first_root = tmp_path / "pre-replay"
    first_root.mkdir()
    arguments, _, _ = _runner_arguments(first_root, performance=False)

    def fail_replay(*args, **kwargs):
        raise ContractError("synthetic replay failure")

    monkeypatch.setattr(
        structural_run_module,
        "replay_access_stream",
        fail_replay,
    )
    with pytest.raises(ContractError, match="synthetic replay failure"):
        run_structural_signal_audit(**arguments)
    assert not arguments["output_dir"].exists()
    assert not Path(f"{arguments['output_dir']}.failed-analysis").exists()
    assert not list(first_root.glob(".structural-signal-*"))

    second_root = tmp_path / "existing-failure"
    second_root.mkdir()
    blocked_arguments, _, _ = _runner_arguments(second_root, performance=False)
    failed_dir = Path(f"{blocked_arguments['output_dir']}.failed-analysis")
    failed_dir.mkdir()
    with pytest.raises(ContractError, match="must not already exist"):
        run_structural_signal_audit(**blocked_arguments)
    assert failed_dir.is_dir()
    assert not list(second_root.glob(".structural-signal-*"))


def test_structural_baseline_compatibility_allows_only_native_claim_sanitize():
    _, _, baseline, _, _, _ = _artifacts()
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
