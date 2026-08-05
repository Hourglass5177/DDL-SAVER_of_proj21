from __future__ import annotations

import copy
import inspect
from pathlib import Path

import pytest

from experiments.policy_replay import admission_run as admission_run_module
from experiments.policy_replay.admission_gate import (
    build_admission_external_cost_proxy,
)
from experiments.policy_replay.admission_replay import replay_admission_stream
from experiments.policy_replay.admission_run import run_admission_analysis
from experiments.policy_replay.artifacts import build_cost_profile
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
from src.saver.scoring.prefix_admission import (
    AdaptivePrefixAdmission,
    AdmissionCandidate,
    PREFIX_ADMISSION_EVICTION_GHOST_CAP,
    PREFIX_ADMISSION_PENDING_CAP,
    PREFIX_ADMISSION_RECENT_CAP,
    PREFIX_ADMISSION_REJECTION_GHOST_CAP,
    PREFIX_ADMISSION_RESIDENT_CAP,
)


SCENARIOS = (
    "agent",
    "code-scan",
    "cold-hot-migration",
    "conversation",
    "multi-tenant",
    "rag",
)
PHASES = ("cold", "learn", "shift", "adapt", "recall")


class _Tokenizer:
    def encode(self, prompt, add_special_tokens=False):
        assert add_special_tokens is False
        return [int(value) for value in prompt.split()]


def _access_artifacts(tokens: list[int] | None = None):
    values = tokens if tokens is not None else [index % 4 for index in range(30)]
    tokenizer = {
        "name_or_path": "tiny",
        "class": "_Tokenizer",
        "vocab_size": 128,
    }
    requests = [
        {
            "request_id": f"r{index}",
            "prompt": str(token),
            "prompt_tokens": 1,
            "arrival_offset_ms": float(index),
            "phase": PHASES[index % len(PHASES)],
            "scenario": SCENARIOS[index % len(SCENARIOS)],
        }
        for index, token in enumerate(values)
    ]
    return build_access_stream(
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
            "logical_content_id_algorithm": (
                "saver.policy-content-chain-sha256.v1"
            ),
            "native_hash_algorithm": "sha256",
            "namespace_identity": "prefix-admission-test",
            "block_tokens": 1,
            "kv_group_count": 1,
            "row_bytes": 16,
            "logical_block_bytes": 16,
            "source": "unit-test-reviewed-geometry",
        },
    )


def _candidate(content_id: str, event_seq: int) -> AdmissionCandidate:
    return AdmissionCandidate(
        content_id=content_id,
        logical_bytes=16,
        last_access_event_seq=event_seq,
        access_count=1,
    )


def _admit_without_conflict(
    core: AdaptivePrefixAdmission,
    content_id: str,
    event_seq: int,
) -> None:
    plan = core.plan_admission(
        _candidate(content_id, event_seq),
        (),
        event_seq=event_seq,
        capacity_conflict=False,
        required_free_bytes=0,
        cpu_pressure=0.0,
    )
    assert plan.action == "admit"
    core.commit_admission(
        plan,
        action="admit",
        evicted_ids=(),
        inserted=True,
        success=True,
    )


def _observe(
    core: AdaptivePrefixAdmission,
    generation: int,
    content_id: str,
    event_seq: int,
    *,
    role: str = "unknown",
    prefix_break: str = "true",
    missed: bool = True,
    commit: bool = True,
) -> None:
    core.stage_completed_access(
        generation,
        content_id=content_id,
        event_seq=event_seq,
        access_role=role,
        prefix_break_recall=prefix_break,
        missed=missed,
    )
    core.finish_chain(
        generation,
        event_seq=event_seq,
        commit_allowed=commit,
    )


def _conflict_plan(
    core: AdaptivePrefixAdmission,
    incoming: str,
    victim: str,
    event_seq: int,
):
    return core.plan_admission(
        _candidate(incoming, event_seq),
        (_candidate(victim, event_seq - 1),),
        event_seq=event_seq,
        capacity_conflict=True,
        required_free_bytes=16,
        cpu_pressure=1.0,
    )


def _baseline_evaluation(rows, manifest, *, capacity_bytes=32):
    policy = LRUPolicy()
    replayed = replay_access_stream(
        rows,
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=capacity_bytes,
            mode="logical_production_bounded",
        ),
    )
    decision_sha = sha256_bytes(jsonl_bytes(replayed.decision_rows))
    run = build_policy_eval_run(
        run_id="lru-test",
        trace_role="calibration",
        argv=["replay", "--capacity-bytes", str(capacity_bytes)],
        repository_commit="1" * 40,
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
        policy_config={},
        capacity_bytes=capacity_bytes,
        replay_mode="logical_production_bounded",
        replay_started_ns=1,
        replay_finished_ns=2,
    )
    evaluation = analyze_policy_run(
        access_rows=rows,
        access_manifest=manifest,
        decision_rows=replayed.decision_rows,
        run_manifest=run,
        access_manifest_sha256=sha256_json(manifest),
        decision_trace_sha256=decision_sha,
        run_manifest_sha256=sha256_json(run),
    )
    return replayed, evaluation


def test_always_admit_reference_matches_legacy_lru_small_trace():
    rows, manifest = _access_artifacts([1, 2, 1, 3, 2, 1])
    legacy, _ = _baseline_evaluation(rows, manifest)
    admission = replay_admission_stream(
        rows,
        access_manifest=manifest,
        access_manifest_sha256=sha256_json(manifest),
        capacity_bytes=32,
        policy=None,
        policy_source_sha256="c" * 64,
        repository_clean=True,
    )
    assert admission["metrics"]["admission"]["logical_hits"] == legacy.summary[
        "logical_hits"
    ]
    assert admission["metrics"]["overall"]["ordinary_hit_tokens"] == legacy.summary[
        "hit_tokens"
    ]
    assert admission["metrics"]["admission"]["reject_count"] == 0


def test_reject_keeps_victim_and_rejection_ghost_updates_only_after_terminal():
    core = AdaptivePrefixAdmission(warmup=0, low_pressure=0.0, min_evidence=1)
    _admit_without_conflict(core, "victim", 0)
    _observe(
        core,
        1,
        "victim",
        1,
        role="prefix_hit",
        prefix_break="unknown",
        missed=False,
    )
    plan = _conflict_plan(core, "incoming", "victim", 2)
    assert plan.action == "reject"
    core.commit_admission(
        plan,
        action="reject",
        evicted_ids=(),
        inserted=False,
        success=True,
    )
    after_action = core.snapshot()
    assert after_action["resident_count"] == 1
    assert after_action["rejection_ghost_count"] == 1
    _observe(core, 2, "incoming", 2)
    assert core.snapshot()["action_weight_updates"] == 0
    assert core.snapshot()["rejection_ghost_count"] == 1
    _observe(core, 3, "incoming", 3)
    final = core.snapshot()
    assert final["rejection_ghost_feedback"] == 1
    assert final["action_weight_updates"] == 1
    assert final["action_weights"][1] < final["action_weights"][0]


def test_admit_victim_ghost_updates_symmetrically_after_terminal():
    core = AdaptivePrefixAdmission(warmup=0, low_pressure=0.0, min_evidence=1)
    _admit_without_conflict(core, "victim", 0)
    _observe(core, 1, "incoming", 1)
    plan = _conflict_plan(core, "incoming", "victim", 2)
    assert plan.action == "admit"
    core.commit_admission(
        plan,
        action="admit",
        evicted_ids=("victim",),
        inserted=True,
        success=True,
    )
    assert core.snapshot()["eviction_ghost_count"] == 1
    _observe(core, 2, "incoming", 2)
    assert core.snapshot()["action_weight_updates"] == 0
    _observe(core, 3, "victim", 3)
    final = core.snapshot()
    assert final["eviction_ghost_feedback"] == 1
    assert final["action_weight_updates"] == 1
    assert final["action_weights"][0] < final["action_weights"][1]


@pytest.mark.parametrize(
    ("role", "prefix_break"),
    [
        ("scatter_hit", "unknown"),
        ("unknown", "false"),
        ("unknown", "unknown"),
    ],
)
def test_scatter_and_unknown_ghost_recall_are_neutral(role, prefix_break):
    core = AdaptivePrefixAdmission(warmup=0, low_pressure=0.0, min_evidence=1)
    _admit_without_conflict(core, "victim", 0)
    _observe(
        core,
        1,
        "victim",
        1,
        role="prefix_hit",
        prefix_break="unknown",
        missed=False,
    )
    plan = _conflict_plan(core, "incoming", "victim", 2)
    core.commit_admission(
        plan,
        action="reject",
        evicted_ids=(),
        inserted=False,
        success=True,
    )
    _observe(core, 2, "incoming", 2)
    _observe(
        core,
        3,
        "incoming",
        3,
        role=role,
        prefix_break=prefix_break,
    )
    snapshot = core.snapshot()
    assert snapshot["action_weight_updates"] == 0
    assert snapshot["neutral_ghost_recalls"] == 1
    assert snapshot["rejection_ghost_count"] == 0


def test_failed_out_of_order_and_duplicate_transactions_do_not_commit():
    core = AdaptivePrefixAdmission(warmup=0, low_pressure=0.0)
    failed = core.plan_admission(
        _candidate("a", 0),
        (),
        event_seq=0,
        capacity_conflict=False,
        required_free_bytes=0,
        cpu_pressure=0.0,
    )
    core.commit_admission(
        failed,
        action="admit",
        evicted_ids=(),
        inserted=True,
        success=False,
    )
    assert core.snapshot()["resident_count"] == 0
    with pytest.raises(ValueError, match="consumed"):
        core.commit_admission(
            failed,
            action="admit",
            evicted_ids=(),
            inserted=True,
            success=True,
        )

    inexact = core.plan_admission(
        _candidate("b", 1),
        (),
        event_seq=1,
        capacity_conflict=False,
        required_free_bytes=0,
        cpu_pressure=0.0,
    )
    with pytest.raises(ValueError, match="inexact"):
        core.commit_admission(
            inexact,
            action="admit",
            evicted_ids=("missing",),
            inserted=True,
            success=True,
        )
    assert core.snapshot()["resident_count"] == 0

    core.stage_completed_access(
        1,
        content_id="a",
        event_seq=2,
        access_role="unknown",
        prefix_break_recall="unknown",
        missed=True,
    )
    with pytest.raises(ValueError, match="non-monotonic"):
        core.stage_completed_access(
            1,
            content_id="b",
            event_seq=2,
            access_role="unknown",
            prefix_break_recall="unknown",
            missed=True,
        )
    core.finish_chain(1, event_seq=2, commit_allowed=False)
    assert core.snapshot()["recent_observations"] == 0


def test_caps_window_and_window_construction_are_hard():
    with pytest.raises(ValueError):
        AdaptivePrefixAdmission(resident_cap=PREFIX_ADMISSION_RESIDENT_CAP + 1)
    with pytest.raises(ValueError):
        AdaptivePrefixAdmission(
            eviction_ghost_cap=PREFIX_ADMISSION_EVICTION_GHOST_CAP + 1
        )
    with pytest.raises(ValueError):
        AdaptivePrefixAdmission(
            rejection_ghost_cap=PREFIX_ADMISSION_REJECTION_GHOST_CAP + 1
        )
    with pytest.raises(ValueError):
        AdaptivePrefixAdmission(recent_cap=PREFIX_ADMISSION_RECENT_CAP + 1)
    with pytest.raises(ValueError):
        AdaptivePrefixAdmission(pending_cap=PREFIX_ADMISSION_PENDING_CAP + 1)

    bounded = AdaptivePrefixAdmission(
        resident_cap=1,
        rejection_ghost_cap=1,
        recent_cap=2,
        pending_cap=1,
        warmup=0,
        low_pressure=0.0,
        min_evidence=1,
    )
    _admit_without_conflict(bounded, "victim", 0)
    _observe(
        bounded,
        1,
        "victim",
        1,
        role="prefix_hit",
        prefix_break="unknown",
        missed=False,
    )
    for event_seq, incoming in ((2, "x"), (3, "y")):
        plan = _conflict_plan(bounded, incoming, "victim", event_seq)
        assert plan.action == "reject"
        bounded.commit_admission(
            plan,
            action="reject",
            evicted_ids=(),
            inserted=False,
            success=True,
        )
    snapshot = bounded.snapshot()
    assert snapshot["rejection_ghost_count"] == 1
    assert snapshot["censored_ghosts"] == 1

    full = AdaptivePrefixAdmission()
    candidates = []
    for index in range(65):
        content_id = f"k{index}"
        _admit_without_conflict(full, content_id, index)
        candidates.append(_candidate(content_id, index))
    with pytest.raises(ValueError, match="64-block"):
        full.plan_admission(
            _candidate("incoming", 100),
            tuple(candidates),
            event_seq=100,
            capacity_conflict=True,
            required_free_bytes=16,
            cpu_pressure=1.0,
        )
    source = inspect.getsource(admission_run_module.admission_replay)
    assert "itertools.islice" in source
    assert "list(resident.values())" not in source
    ghost_source = inspect.getsource(AdaptivePrefixAdmission._remove_prior_ghosts)
    assert "consume_prior" in ghost_source
    assert ".items()" not in ghost_source


def test_replay_rejects_without_evict_or_insert_and_preserves_future_hit():
    rows, manifest = _access_artifacts([1, 2, 1, 3, 2])
    candidate = replay_admission_stream(
        rows,
        access_manifest=manifest,
        access_manifest_sha256=sha256_json(manifest),
        capacity_bytes=32,
        policy=AdaptivePrefixAdmission(
            warmup=0,
            low_pressure=0.0,
            min_evidence=1,
        ),
        policy_source_sha256="d" * 64,
        repository_clean=True,
    )
    reference = replay_admission_stream(
        rows,
        access_manifest=manifest,
        access_manifest_sha256=sha256_json(manifest),
        capacity_bytes=32,
        policy=None,
        policy_source_sha256="e" * 64,
        repository_clean=True,
    )
    metrics = candidate["metrics"]["admission"]
    assert metrics["reject_count"] == 1
    assert metrics["conflict_admit_count"] == 0
    assert metrics["evicted_bytes"] == 0
    assert metrics["final_resident_count"] == 2
    assert metrics["logical_hits"] == reference["metrics"]["admission"][
        "logical_hits"
    ] + 1


def _runner_artifacts(tmp_path: Path):
    rows, manifest = _access_artifacts()
    _, baseline = _baseline_evaluation(rows, manifest)
    baseline["qualification"]["native_candidate_eligible"] = True
    access_path = tmp_path / "access.jsonl"
    access_manifest_path = tmp_path / "access.manifest.json"
    access_sha = write_jsonl(access_path, rows)
    access_manifest_sha = write_json(access_manifest_path, manifest)
    capacity_bytes = 32
    baseline_argv = ["replay", "--capacity-bytes", str(capacity_bytes)]
    resource = {
        "lane": "policy_replay",
        "capacity_bytes": capacity_bytes,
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
            "argv": baseline_argv,
            "argv_sha256": sha256_json(baseline_argv),
            "capacity_bytes": capacity_bytes,
            "replay_mode": resource["replay_mode"],
            "workload_gpu_blocks": None,
        },
        metric_contracts=[
            "saver.physical-prefix-reuse.v1",
            "saver.policy-evaluation.v1",
        ],
    )
    bundle_path = tmp_path / "bundle.json"
    write_json(bundle_path, bundle)
    baseline_path = tmp_path / "baseline.json"
    baseline_sha = write_json(baseline_path, baseline)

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
    profile = build_cost_profile(
        identity={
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
            "context": "1",
            "resource": "test-resource",
        },
        samples=samples,
    )
    profile_path = tmp_path / "cost-profile.json"
    samples_path = tmp_path / "cost-samples.jsonl"
    profile_sha = write_json(profile_path, profile)
    write_jsonl(samples_path, samples)
    performance = {
        "source_authority_sha256": "9" * 64,
        "cost_profile_sha256": profile_sha,
        "decision_total_wall_sum_ns": 100_000,
        "decision_total_wall_p95_ns": 1_000_000.0,
        "net_prefix_saved_us": 1_000.0,
    }
    authority = build_baseline_carry_forward(
        scope="performance",
        bundle_lock_sha256=benchmark_bundle_lock_sha256(bundle),
        lru_policy_sha256="c" * 64,
        runner_sha256="d" * 64,
        metric_contracts_sha256="e" * 64,
        result_sha256=baseline_sha,
        environment_sha256="f" * 64,
        performance=performance,
    )
    authority_path = tmp_path / "carry.json"
    identity_path = tmp_path / "identity.json"
    write_json(authority_path, authority)
    write_json(identity_path, authority["identity"])
    return {
        "access_path": access_path,
        "access_manifest_path": access_manifest_path,
        "bundle_lock_path": bundle_path,
        "baseline_carry_forward_path": authority_path,
        "baseline_current_identity_path": identity_path,
        "baseline_evaluation_path": baseline_path,
        "capacity_bytes": capacity_bytes,
        "run_id": "admission-test",
        "cost_profile_path": profile_path,
        "cost_samples_path": samples_path,
        "output_dir": tmp_path / "output",
        "argv": ["--run-id", "admission-test"],
    }


def test_evaluation_gate_cost_formula_and_runner_atomic_output(tmp_path, monkeypatch):
    arguments = _runner_artifacts(tmp_path)
    monkeypatch.setattr(
        admission_run_module,
        "_repository_identity",
        lambda: ("2" * 40, False),
    )
    result = run_admission_analysis(**arguments)
    output = arguments["output_dir"]
    assert output.is_dir()
    assert sorted(path.name for path in output.iterdir()) == [
        "adjudication.json",
        "evaluation.json",
        "external-cost-proxy.json",
        "policy-state.json",
        "run-manifest.json",
        "summary.json",
    ]
    evaluation = load_json(output / "evaluation.json")
    proxy = load_json(output / "external-cost-proxy.json")
    adjudication = load_json(output / "adjudication.json")
    formula = proxy["formula"]
    expected_net = (
        formula["continuous_prefix_hit_tokens"]
        / formula["block_tokens"]
        * (
            formula["recompute_p50_us_per_block"]
            - formula["cpu_load_p50_us_per_block"]
        )
        - formula["policy_total_wall_sum_ns"] / 1_000.0
    )
    assert formula["net_prefix_saved_us"] == pytest.approx(expected_net)
    assert adjudication["gates"]["identity_match"] is True
    assert adjudication["baseline_legacy"][
        "runner_and_metric_contract_unchanged"
    ] is True
    assert result["heldout_authorized"] is False
    assert evaluation["qualification"]["streaming_summary_only"] is True
    with pytest.raises(ContractError, match="must be new"):
        run_admission_analysis(**arguments)


def test_runner_rejects_dirty_and_wrong_authority(tmp_path, monkeypatch):
    dirty_arguments = {
        "access_path": tmp_path / "missing-access",
        "access_manifest_path": tmp_path / "missing-manifest",
        "bundle_lock_path": tmp_path / "missing-bundle",
        "baseline_carry_forward_path": tmp_path / "missing-carry",
        "baseline_current_identity_path": tmp_path / "missing-identity",
        "baseline_evaluation_path": tmp_path / "missing-baseline",
        "capacity_bytes": 16,
        "run_id": "dirty",
        "cost_profile_path": tmp_path / "missing-cost",
        "cost_samples_path": tmp_path / "missing-samples",
        "output_dir": tmp_path / "dirty-output",
        "argv": ["--run-id", "dirty"],
    }
    monkeypatch.setattr(
        admission_run_module,
        "_repository_identity",
        lambda: ("2" * 40, True),
    )
    with pytest.raises(ContractError, match="clean repository"):
        run_admission_analysis(**dirty_arguments)

    clean_root = tmp_path / "wrong-authority"
    clean_root.mkdir()
    arguments = _runner_artifacts(clean_root)
    identity = load_json(arguments["baseline_current_identity_path"])
    identity["runner_sha256"] = "0" * 64
    write_json(arguments["baseline_current_identity_path"], identity)
    monkeypatch.setattr(
        admission_run_module,
        "_repository_identity",
        lambda: ("2" * 40, False),
    )
    with pytest.raises(ContractError, match="ineligible"):
        run_admission_analysis(**arguments)
    assert not arguments["output_dir"].exists()


def test_cost_proxy_rejects_non_admission_identity():
    rows, manifest = _access_artifacts([1, 2, 1])
    reference = replay_admission_stream(
        rows,
        access_manifest=manifest,
        access_manifest_sha256=sha256_json(manifest),
        capacity_bytes=32,
        policy=None,
        policy_source_sha256="a" * 64,
        repository_clean=True,
    )
    proxy = build_admission_external_cost_proxy(
        candidate_evaluation=reference,
        cost_profile_sha256="b" * 64,
        cost_samples_sha256="c" * 64,
        cost_profile_commit="1" * 40,
        candidate_repository_commit="2" * 40,
        block_tokens=1,
        recompute_p50_us_per_block=100.0,
        cpu_load_p50_us_per_block=10.0,
    )
    assert proxy["claim_boundary"]["native_performance"] is False
