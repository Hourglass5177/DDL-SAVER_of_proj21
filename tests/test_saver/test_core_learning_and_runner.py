"""Minimal checks for optional learner isolation and runner identity helpers."""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import experiments.run_competition_metrics as competition_metrics
from experiments.policy_replay.artifacts import (
    build_cost_profile,
    reconcile_physical_sources,
)
from experiments.policy_replay.__main__ import build_parser as build_policy_replay_parser
from experiments.policy_replay.contracts import (
    ContractError,
    jsonl_bytes,
    sha256_bytes,
    sha256_json,
    validate_access_event,
    validate_access_stream,
    validate_cost_profile,
    validate_decision_trace,
    validate_native_reference_snapshot,
    validate_oracle_sidecar,
    validate_physical_reconciliation,
    validate_policy_comparison,
    validate_policy_alpha_selection,
    validate_policy_eval_run,
    validate_policy_evaluation,
    validate_policy_window_analysis,
    validate_policy_window_comparison,
    write_json,
    write_jsonl,
)
from experiments.policy_replay.evaluation import (
    _assert_run_reproduces_from_sources,
    _compare_reconstructed_evaluations,
    _select_reconstructed_prefix_density_alpha,
    _validate_shared_alpha_authority,
    _validate_heldout_preregistration,
    analyze_policy_run,
    build_policy_eval_run,
    compare_policy_evaluations,
    select_prefix_density_alpha,
)
from experiments.policy_replay.materialize import (
    build_access_stream,
    build_oracle_sidecar,
    load_access_artifact,
)
from experiments.policy_replay.native_snapshot import (
    _reproduce_current_decision,
    build_native_reference_snapshot,
    reproduce_native_reference_snapshot,
)
from experiments.policy_replay.policies import (
    ARCLRUWindowPolicy,
    ByteAwareARCPolicy,
    GhostPACEPolicy,
    PrefixDensityPolicy,
    SIEVEPolicy,
    ValueDensityPolicy,
    create_policy,
)
from experiments.policy_replay.replay import (
    AccessEvent,
    BeladyPolicy,
    EvictionContext,
    LRUPolicy,
    PolicyAccessEvent,
    PressureSnapshot,
    PRODUCTION_BOUNDED,
    ReplayConfig,
    ReplayError,
    ReplayFeedback,
    ResidentCandidate,
    VictimDecision,
    _ResidentBlock,
    decision_semantic_sha256,
    reconstruct_eviction_context,
    replay_access_stream,
    replay_reference_snapshot,
)
from experiments.policy_replay.window_analysis import build_policy_window_reports

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.engine.pace_eviction import PACEEvictionEngine
from src.saver.runtime.admission import AdmissionSignals, SAVERAdmissionPolicy
from src.saver.runtime.policy_engine import PolicySignals, SAVERPolicyEngine
from src.saver.scoring.features import SAVER_DIMS
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.scoring.ghost_tracker import GhostTracker
from src.saver.scoring.pace_learner import (
    PACE_ACCESS_PREFIX_HIT,
    PACE_ACCESS_SCATTER_HIT,
    PACE_ACCESS_UNKNOWN,
    PACE_COMPILED_STATE_CONTRACT,
    PACE_EXPERTS,
    PACE_LEGACY_COMPILED_STATE_CONTRACT,
    PACE_POLICY_ID,
    PACE_PREFIX_BREAK_FALSE,
    PACE_PREFIX_BREAK_TRUE,
    PACE_PREFIX_BREAK_UNKNOWN,
    PACE_SCORING_CONTRACT,
    PACE_TIER_MAX,
    PACEChainCreditLedger,
    PACEExpertProposals,
    PACEExpertSelector,
    PACEGhostTracker,
    PACEResidentShadowTracker,
    PACEProposalCandidate,
    PACEPressureEpisodeTracker,
    PACEChainAnchorRecencyTracker,
    PACEProtection,
    PrefixBreakOutcomeTracker,
    PressureAdaptiveExpertWeights,
    build_expert_proposals,
    build_single_victim_expert_proposals,
    compile_candidate_protection,
    pace_effective_pressure,
    pace_prefix_break_feedback_scale,
)
from src.saver.storage.base import Tier
from src.runtime.saver_bench import _build_server_cmd as _build_saver_server_command
from src.runtime.saver_bench import _effective_policy_mode, _saver_same_boundary_request_id, _single_result_policy_config
from experiments.run_competition_metrics import (
    _build_vllm_bench_command,
    _ghost_clock_ab_evidence,
    _needs_recompute_calibration,
    _require_ghost_clock_pair_one_rps,
    _run_saver_ghost_clock_pair_connectivity,
    _saver_policy_identity,
)
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
    _validate_ghost_clock_config,
)


def test_ghost_events_are_consumed_once_and_ftrl_update_is_bounded():
    ghosts, learner = GhostTracker(), FTRLLearner()
    ghosts.record_eviction("block", layer=0, dimension_scores={"recency": 2})
    assert ghosts.check_ghost("block") == (True, 0)
    pending = ghosts.consume_pending(0)
    before = learner.get_weights(0).copy()
    assert learner.update(0, pending)
    assert np.isclose(learner.get_weights(0).sum(), 1)
    assert not learner.update(0, ghosts.consume_pending(0))
    assert not np.array_equal(before, learner.get_weights(0))


def test_ghost_blame_is_normalized_and_delayed_recall_is_decayed():
    ghosts = GhostTracker(feedback_half_life_steps=4)
    ghosts.record_eviction(
        "recent",
        layer=0,
        dimension_scores={"recency": 3.0, "frequency": 1.0, "phase": 0.0},
        observation_step=10,
    )
    assert ghosts.check_ghost("recent", current_step=10) == (True, 0)
    recent = ghosts.consume_pending(0)
    assert recent["recency"] == pytest.approx(0.75)
    assert recent["frequency"] == pytest.approx(0.25)
    assert sum(recent.values()) == pytest.approx(1.0)

    ghosts.record_eviction(
        "delayed",
        layer=0,
        dimension_scores={"recency": 3.0, "frequency": 1.0},
        observation_step=10,
    )
    assert ghosts.check_ghost("delayed", current_step=14) == (True, 0)
    delayed = ghosts.consume_pending(0)
    assert sum(delayed.values()) == pytest.approx(0.5)
    assert ghosts.last_feedback_weight == pytest.approx(0.5)


def test_ftrl_feedback_recovers_toward_group_prior():
    learner = FTRLLearner(prior_recovery_rate=0.1)
    prior = learner._init_weights(0)
    assert learner.update(0, {"recency": 8.0})
    penalized = learner.get_weights(0).copy()
    assert penalized[3] < prior[3]
    assert learner.update(0, {"frequency": 8.0})
    recovered = learner.get_weights(0)
    assert recovered[3] > penalized[3]


def test_ftrl_large_feedback_batch_remains_finite_and_normalized():
    learner = FTRLLearner()
    assert learner.update(
        0,
        {dimension: 10**9 for dimension in SAVER_DIMS},
    )
    weights = learner.get_weights(0)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.isclose(weights.sum(), 1.0)

def test_lru_disables_learning_events_while_saver_keeps_explicit_feedback_path():
    lru = SAVEREvictionEngine(shared_state=False)
    lru.disable_ftrl_updates()
    before = lru.ftrl.get_weights(0).copy()
    lru.record_eviction("x", {"token_start": 0})
    assert lru.on_access("x") is True
    assert np.array_equal(lru.ftrl.get_weights(0), before)
    saver = SAVEREvictionEngine(shared_state=False)
    saver.record_eviction("x", {"token_start": 0})
    assert saver.on_access("x") is True


def test_eviction_exploration_waits_for_cold_start_and_stays_in_sample_window():
    engine = SAVEREvictionEngine(
        sample_size=2,
        cold_start_steps=5,
        exploration_rate=1.0,
        random_seed=7,
        shared_state=False,
    )
    engine._score = lambda block_id, meta, *_args, **_kwargs: meta["score"]
    candidates = [(index, {"score": float(index)}) for index in range(10)]
    assert engine.select_victims(
        candidates, 1, Tier.CPU,
        current_step=4,
    ) == [9]
    explored = engine.select_victims(
        candidates, 1, Tier.CPU,
        current_step=5,
    )
    assert explored[0] in {8, 9}


def test_physical_eviction_uses_scheduler_step_not_access_counter(monkeypatch):
    engine = SAVEREvictionEngine(
        exploration_rate=0.0,
        ghost_feedback_half_life_steps=16,
        shared_state=False,
    )
    metadata = {"score": 1.0, "token_start": 0}
    engine._score = lambda _block_id, meta, *_args, **_kwargs: meta["score"]
    assert engine.select_victims(
        [("victim", metadata)],
        1,
        Tier.CPU,
        current_step=12,
    ) == ["victim"]

    # A large number of accesses in the same scheduler step must not age the
    # recall: the local access counter is a different clock.
    for index in range(43):
        assert engine.on_access(
            f"unrelated-{index}",
            current_step=12,
        ) is False
    engine.record_eviction("victim", metadata, observation_step=12)
    assert engine.ghosts.evicted_registry["victim"]["step"] == 12
    assert engine.on_access("victim", current_step=12) is True
    assert engine.ghosts.last_feedback_weight == pytest.approx(1.0)

    delayed = {"score": 1.0, "token_start": 0}
    assert engine.select_victims(
        [("delayed", delayed)],
        1,
        Tier.CPU,
        current_step=20,
    ) == ["delayed"]
    engine.record_eviction("delayed", delayed, observation_step=20)
    assert engine.on_access("delayed", current_step=36) is True
    assert engine.ghosts.last_feedback_weight == pytest.approx(0.5)

    def capture_clock_calls(coordinator):
        assert coordinator.eviction_engine is not None
        calls = {"select": [], "access": [], "record": []}
        select_victims = coordinator.eviction_engine.select_victims
        on_access = coordinator.eviction_engine.on_access
        record_eviction = coordinator.eviction_engine.record_eviction

        def capture_select(*args, **kwargs):
            calls["select"].append(
                {
                    "keys": [key for key, _meta in args[0]],
                    "current_step": kwargs.get("current_step"),
                }
            )
            return select_victims(*args, **kwargs)

        def capture_access(*args, **kwargs):
            calls["access"].append(dict(kwargs))
            return on_access(*args, **kwargs)

        def capture_record(*args, **kwargs):
            calls["record"].append(
                {"metadata": dict(args[1]), "kwargs": dict(kwargs)}
            )
            return record_eviction(*args, **kwargs)

        monkeypatch.setattr(
            coordinator.eviction_engine, "select_victims", capture_select
        )
        monkeypatch.setattr(
            coordinator.eviction_engine, "on_access", capture_access
        )
        monkeypatch.setattr(
            coordinator.eviction_engine, "record_eviction", capture_record
        )
        return calls

    keys = [
        b"c" * 32 + (0).to_bytes(4, "big"),
        b"d" * 32 + (0).to_bytes(4, "big"),
    ]
    candidates = [(key, SimpleNamespace(ref_cnt=0)) for key in keys]
    scheduler = SAVERPolicyCoordinator(block_tokens=16)
    scheduler_calls = capture_clock_calls(scheduler)
    scheduler._step = 12
    scheduler_selected = scheduler.rank_eviction_candidates(candidates, 2)
    scheduler.record_eviction(scheduler_selected[0])
    scheduler.touch([scheduler_selected[0]])
    assert scheduler_calls["select"] == [{"keys": keys, "current_step": 12}]
    assert scheduler_calls["access"] == [{"current_step": 13}]
    assert len(scheduler_calls["record"]) == 1
    assert scheduler_calls["record"][0]["kwargs"] == {"observation_step": 12}
    assert "_saver_observation_step" not in scheduler_calls["record"][0]["metadata"]

    local = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics_mode="diagnostic",
        ghost_clock_mode="local_access",
        ghost_clock_ab=True,
    )
    local_calls = capture_clock_calls(local)
    local._step = 12
    local_selected = local.rank_eviction_candidates(candidates, 2)
    local.record_eviction(local_selected[0])
    local.touch([local_selected[0]])
    assert scheduler_selected == local_selected
    assert local_calls["select"] == [{"keys": keys, "current_step": 12}]
    assert local_calls["access"] == [{}]
    assert len(local_calls["record"]) == 1
    assert local_calls["record"][0]["kwargs"] == {}
    assert "_saver_observation_step" not in local_calls["record"][0]["metadata"]

    class EventRecorder:
        def __init__(self):
            self.events = []

        def record(self, event, **fields):
            self.events.append({"event": event, **fields})

    recorder = EventRecorder()
    diagnostic = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=recorder,
        metrics_mode="diagnostic",
    )
    diagnostic_policy = SAVERAdvisoryCachePolicy(2, diagnostic)
    for key in keys:
        diagnostic_policy.insert(key, SimpleNamespace(ref_cnt=0))
    diagnostic_policy.observe_request(keys, 16, req_id="trace-request")
    diagnostic.finish_request("trace-request")
    victims = diagnostic_policy.evict(1, set())
    assert victims is not None and len(victims) == 1
    decision = next(
        event
        for event in recorder.events
        if event["event"] == "policy_eviction_decision"
    )
    assert (
        decision["decision_schema_version"]
        == "saver.native-eviction-decision.v1"
    )
    assert decision["selected_key_ids"] == [diagnostic.key_text(victims[0][0])]
    assert decision["candidate_signals"][0]["request_positions"] == {}
    assert decision["candidate_signals"][0]["last_request_binding"] == {
        "request_id": "trace-request",
        "logical_position": 0,
    }
    feedback = next(
        event
        for event in recorder.events
        if event["event"] == "policy_feedback"
        and event.get("feedback") == "eviction"
    )
    assert feedback["decision_id"] == decision["decision_id"]
    applied = next(
        event
        for event in recorder.events
        if event["event"] == "policy_eviction_applied"
    )
    assert applied["decision_id"] == decision["decision_id"]
    assert applied["key_id"] == decision["selected_key_ids"][0]
    closed = next(
        event
        for event in recorder.events
        if event["event"] == "policy_eviction_decision_closed"
    )
    assert closed["decision_id"] == decision["decision_id"]
    assert closed["selected_key_ids"] == closed["applied_key_ids"]
    assert decision["reference_snapshot_schema_version"] == (
        "saver.native-reference-snapshot.v1"
    )
    assert decision["producer_invariant_failures"] == []
    assert decision["future_gpu_or_ssd_completion_is_policy_input"] is False
    assert decision["resident_rows"]
    assert decision["native_key_mapping"]
    assert decision["policy_state"]["ghost"][
        "registry_required_for_current_decision"
    ] is False
    assert all(
        set(row["signals"])
        >= {
            "key",
            "token_start",
            "token_count",
            "access_count",
            "ref_count",
            "cpu_resident",
            "ssd_resident",
            "recompute_cost_us",
            "load_cost_us",
        }
        for row in decision["resident_rows"]
        if row["eligible"]
    )

    # The raw producer intentionally leaves model/revision/logical identity to
    # authoritative joins.  Materialization closes those fields from the
    # process envelope, geometry manifest, and exact request positions.
    class NativeTokenizer:
        def encode(self, prompt, add_special_tokens=False):
            assert add_special_tokens is False
            return [int(value) for value in prompt.split()]

    native_tokenizer_identity = {
        "name_or_path": "native-tiny",
        "class": "NativeTokenizer",
        "vocab_size": 64,
    }
    native_geometry = {
        "model": "native-tiny-model",
        "revision": "native-frozen",
        "tokenizer": native_tokenizer_identity,
        "logical_content_id_algorithm": (
            "saver.policy-content-chain-sha256.v1"
        ),
        "native_hash_algorithm": "sha256",
        "namespace_identity": "native-test",
        "block_tokens": 16,
        "kv_group_count": 1,
        "row_bytes": 8,
        "logical_block_bytes": 8,
        "source": "unit-test-native-geometry",
    }
    native_access_rows, native_access_manifest = build_access_stream(
        [
            {
                "request_id": "trace-request",
                "prompt": " ".join(str(index) for index in range(32)),
                "prompt_tokens": 32,
                "arrival_offset_ms": 0.0,
                "phase": "learn",
                "scenario": "rag",
            }
        ],
        {
            "trace_sha256": "e" * 64,
            "trace_schema_version": "saver.adaptive-trace.v3",
            "tokenizer": native_tokenizer_identity,
        },
        tokenizer=NativeTokenizer(),
        geometry_identity=native_geometry,
    )
    first_native_decision_events = copy.deepcopy(recorder.events)
    raw_native_events = [
        {
            "schema_version": 4,
            "run_id": "native-reference-test",
            "role": "scheduler",
            "pid": 1,
            "timestamp_ns": 1,
            "event": "process_start",
            "git_commit": "native-test-commit",
            "git_dirty": False,
            "model_id": "native-tiny-model",
        },
        *[
            {
                "schema_version": 4,
                "run_id": "native-reference-test",
                "role": "scheduler",
                "pid": 1,
                "timestamp_ns": index + 2,
                **event,
            }
            for index, event in enumerate(first_native_decision_events)
        ],
    ]
    native_snapshot = build_native_reference_snapshot(
        access_rows=native_access_rows,
        access_manifest=native_access_manifest,
        native_events=raw_native_events,
        access_manifest_sha256=sha256_json(native_access_manifest),
    )
    validate_native_reference_snapshot(native_snapshot)
    native_reproduction = reproduce_native_reference_snapshot(
        native_snapshot,
        access_rows=native_access_rows,
        access_manifest=native_access_manifest,
        native_events=raw_native_events,
        access_manifest_sha256=sha256_json(native_access_manifest),
    )
    assert native_reproduction["valid"] is True
    assert native_reproduction["match_rate"] == 1.0
    assert native_reproduction["authority_qualified"] is False
    assert native_snapshot["authority"]["native_ab_eligible"] is False
    assert native_snapshot["physical_reconciliation"] == {
        "sha256": None,
        "policy_input": False,
    }
    native_physical_events = [
        {
            "event": event_name,
            "timestamp_ns": timestamp,
            "run_id": "native-reference-test",
            "git_commit": "native-test-commit",
            "git_dirty": False,
            "model_id": "native-tiny-model",
            "request_id": native_access_rows[0]["request_id"],
            "logical_content_id": native_access_rows[0][
                "logical_content_id"
            ],
            "group_index": 0,
            "source": "cpu_primary",
            "job_id": None,
            "flight_generation": None,
            "physical_key": "native-physical-0",
        }
        for event_name, timestamp in (
            ("external_gpu_load_prepared", 100),
            ("external_gpu_load_completed", 101),
        )
    ]
    native_physical = reconcile_physical_sources(
        access_rows=native_access_rows,
        normalized_gpu_events=native_physical_events,
    )
    bound_native_snapshot = build_native_reference_snapshot(
        access_rows=native_access_rows,
        access_manifest=native_access_manifest,
        native_events=raw_native_events,
        access_manifest_sha256=sha256_json(native_access_manifest),
        physical_reconciliation=native_physical,
    )
    assert reproduce_native_reference_snapshot(
        bound_native_snapshot,
        access_rows=native_access_rows,
        access_manifest=native_access_manifest,
        native_events=raw_native_events,
        access_manifest_sha256=sha256_json(native_access_manifest),
        physical_reconciliation=native_physical,
    )["valid"]
    wrong_physical = copy.deepcopy(native_physical)
    wrong_physical["identity"]["run_id"] = "other-run"
    with pytest.raises(ContractError, match="snapshot authority"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=raw_native_events,
            access_manifest_sha256=sha256_json(native_access_manifest),
            physical_reconciliation=wrong_physical,
        )
    with pytest.raises(ContractError, match="physical reconciliation differs"):
        reproduce_native_reference_snapshot(
            bound_native_snapshot,
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=raw_native_events,
            access_manifest_sha256=sha256_json(native_access_manifest),
            physical_reconciliation=wrong_physical,
        )

    dirty_events = copy.deepcopy(raw_native_events)
    dirty_events[0]["git_dirty"] = True
    with pytest.raises(ContractError, match="clean commit"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=dirty_events,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    cross_owner_events = copy.deepcopy(raw_native_events)
    next(
        event
        for event in cross_owner_events
        if event["event"] == "policy_eviction_applied"
    )["pid"] = 2
    with pytest.raises(ContractError, match="scheduler authority"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=cross_owner_events,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    missing_mapping = copy.deepcopy(raw_native_events)
    raw_decision = next(
        event
        for event in missing_mapping
        if event["event"] == "policy_eviction_decision"
    )
    raw_decision["native_key_mapping"][0]["request_positions"] = {}
    raw_decision["native_key_mapping"][0]["last_request_binding"] = None
    with pytest.raises(ContractError, match="request/position authority"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=missing_mapping,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    missing_applied = [
        event
        for event in copy.deepcopy(raw_native_events)
        if event["event"] != "policy_eviction_applied"
    ]
    with pytest.raises(ContractError, match="per-key applied"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=missing_applied,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    unknown_candidate = copy.deepcopy(raw_native_events)
    unknown_candidate_decision = next(
        event
        for event in unknown_candidate
        if event["event"] == "policy_eviction_decision"
    )
    unknown_candidate_decision["candidate_key_ids"][0] = "unknown-native-key"
    with pytest.raises(ContractError, match="candidate window"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=unknown_candidate,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    diagnostic_scan_only = copy.deepcopy(raw_native_events)
    diagnostic_scan_decision = next(
        event
        for event in diagnostic_scan_only
        if event["event"] == "policy_eviction_decision"
    )
    diagnostic_scan_decision["native_scan_window_truncated"] = not bool(
        diagnostic_scan_decision["native_scan_window_truncated"]
    )
    build_native_reference_snapshot(
        access_rows=native_access_rows,
        access_manifest=native_access_manifest,
        native_events=diagnostic_scan_only,
        access_manifest_sha256=sha256_json(native_access_manifest),
    )
    invalid_final_window = copy.deepcopy(raw_native_events)
    invalid_final_decision = next(
        event
        for event in invalid_final_window
        if event["event"] == "policy_eviction_decision"
    )
    invalid_final_decision["candidate_window_truncated"] = not bool(
        invalid_final_decision["candidate_window_truncated"]
    )
    with pytest.raises(ContractError, match="truncation evidence"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=invalid_final_window,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    mismatched_resident = copy.deepcopy(raw_native_events)
    mismatched_resident_decision = next(
        event
        for event in mismatched_resident
        if event["event"] == "policy_eviction_decision"
    )
    mismatched_resident_decision["resident_rows"][0][
        "request_positions"
    ] = {"other-request": 0}
    with pytest.raises(ContractError, match="mapping authority"):
        build_native_reference_snapshot(
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=mismatched_resident,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    forged_snapshot = copy.deepcopy(native_snapshot)
    forged_snapshot["identity"]["access_manifest_sha256"] = "f" * 64
    with pytest.raises(ContractError, match="raw/access authority"):
        reproduce_native_reference_snapshot(
            forged_snapshot,
            access_rows=native_access_rows,
            access_manifest=native_access_manifest,
            native_events=raw_native_events,
            access_manifest_sha256=sha256_json(native_access_manifest),
        )
    invalid_snapshots = []
    invalid_filter = copy.deepcopy(native_snapshot)
    invalid_filter["decisions"][0]["resident_rows"][0].update(
        eligible=False,
        filter_reasons=[],
    )
    invalid_snapshots.append((invalid_filter, "eligibility"))
    invalid_weight = copy.deepcopy(native_snapshot)
    invalid_weight["decisions"][0]["policy_state"]["ftrl"]["weights"][
        "group_0"
    ][0] += 0.01
    invalid_snapshots.append((invalid_weight, "state digest"))
    invalid_applied = copy.deepcopy(native_snapshot)
    invalid_applied["decisions"][0]["applied_key_ids"] = []
    invalid_snapshots.append((invalid_applied, "selected→applied"))
    invalid_future = copy.deepcopy(native_snapshot)
    invalid_future["physical_reconciliation"]["policy_input"] = True
    invalid_snapshots.append((invalid_future, "cannot be policy input"))
    for invalid_snapshot, message in invalid_snapshots:
        with pytest.raises(ContractError, match=message):
            validate_native_reference_snapshot(invalid_snapshot)

    diagnostic_policy.clear()
    for key in keys:
        diagnostic_policy.insert(key, SimpleNamespace(ref_cnt=0))
    assert diagnostic_policy.evict(1, set()) is not None
    decision_ids = [
        event["decision_id"]
        for event in recorder.events
        if event["event"] == "policy_eviction_decision"
    ]
    applied_ids = [
        event["decision_id"]
        for event in recorder.events
        if event["event"] == "policy_eviction_applied"
    ]
    assert len(decision_ids) == 2
    assert len(set(decision_ids)) == 2
    assert applied_ids == decision_ids

    lru_recorder = EventRecorder()
    lru_policy = SAVERAdvisoryCachePolicy(
        2,
        SAVERPolicyCoordinator(
            block_tokens=16,
            metrics=lru_recorder,
            metrics_mode="diagnostic",
            policy_mode="lru",
        ),
    )
    for key in keys:
        lru_policy.insert(key, SimpleNamespace(ref_cnt=0))
    assert lru_policy.evict(1, set()) is not None
    lru_decision = next(
        event
        for event in lru_recorder.events
        if event["event"] == "policy_eviction_decision"
    )
    lru_applied = next(
        event
        for event in lru_recorder.events
        if event["event"] == "policy_eviction_applied"
    )
    assert lru_applied["decision_id"] == lru_decision["decision_id"]
    assert not any(
        event["event"] == "policy_feedback"
        for event in lru_recorder.events
    )

    window_recorder = EventRecorder()
    window_policy = SAVERAdvisoryCachePolicy(
        65,
        SAVERPolicyCoordinator(
            block_tokens=16,
            metrics=window_recorder,
            metrics_mode="diagnostic",
            policy_mode="lru",
        ),
    )
    for index in range(65):
        key = index.to_bytes(32, "big") + (0).to_bytes(4, "big")
        window_policy.insert(key, SimpleNamespace(ref_cnt=0))
    assert window_policy.evict(1, set()) is not None
    window_decision = next(
        event
        for event in window_recorder.events
        if event["event"] == "policy_eviction_decision"
    )
    assert len(window_decision["candidate_key_ids"]) == 64
    assert window_decision["candidate_window_truncated"] is True

    summary_recorder = EventRecorder()
    summary_policy = SAVERAdvisoryCachePolicy(
        2,
        SAVERPolicyCoordinator(
            block_tokens=16,
            metrics=summary_recorder,
            metrics_mode="summary",
        ),
    )
    for key in keys:
        summary_policy.insert(key, SimpleNamespace(ref_cnt=0))
    assert summary_policy.evict(1, set()) is not None
    assert not any(
        event["event"] == "policy_eviction_decision"
        for event in summary_recorder.events
    )


def test_policy_replay_v1_contract_is_deterministic_isolated_and_fail_closed(
    tmp_path,
):
    class TinyTokenizer:
        def encode(self, prompt, add_special_tokens=False):
            assert add_special_tokens is False
            return [int(value) for value in prompt.split()]

    tokenizer_identity = {
        "name_or_path": "tiny",
        "class": "TinyTokenizer",
        "vocab_size": 32,
    }
    requests = [
        {
            "request_id": "r1",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 0.0,
            "scenario": "rag",
        },
        {
            "request_id": "r2",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 1.0,
            "scenario": "agent",
        },
        {
            "request_id": "r3",
            "prompt": "9 9 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 2.0,
            "scenario": "code",
        },
    ]
    trace_manifest = {
        "trace_sha256": "a" * 64,
        "trace_schema_version": "saver.adaptive-trace.v3",
        "tokenizer": tokenizer_identity,
    }
    geometry = {
        "model": "tiny-model",
        "revision": "frozen",
        "tokenizer": tokenizer_identity,
        "logical_content_id_algorithm": (
            "saver.policy-content-chain-sha256.v1"
        ),
        "native_hash_algorithm": "sha256",
        "namespace_identity": "test-namespace",
        "block_tokens": 2,
        "kv_group_count": 2,
        "row_bytes": 8,
        "logical_block_bytes": 16,
        "source": "unit-test-reviewed-geometry",
    }
    rows, manifest = build_access_stream(
        requests,
        trace_manifest,
        tokenizer=TinyTokenizer(),
        geometry_identity=geometry,
    )
    repeated_rows, repeated_manifest = build_access_stream(
        requests,
        trace_manifest,
        tokenizer=TinyTokenizer(),
        geometry_identity=geometry,
    )
    assert rows == repeated_rows
    assert manifest == repeated_manifest
    assert rows[0]["logical_content_id"] == rows[2]["logical_content_id"]
    assert rows[1]["logical_content_id"] == rows[3]["logical_content_id"]
    assert rows[1]["logical_content_id"] != rows[5]["logical_content_id"]
    relabelled_heldout = copy.deepcopy(manifest)
    relabelled_heldout["trace_identity"].update(
        layout_variant="policy-heldout-v1",
        layout_contract_sha256="f" * 64,
        content_salt="ddl-saver-policy-heldout-v1",
    )
    with pytest.raises(ContractError, match="frozen Qwen3-4B revision"):
        validate_access_stream(rows, relabelled_heldout)
    canonical_access = tmp_path / "access.jsonl"
    canonical_manifest = tmp_path / "access.manifest.json"
    write_jsonl(canonical_access, rows)
    write_json(canonical_manifest, manifest)
    assert load_access_artifact(canonical_access, canonical_manifest) == (
        rows,
        manifest,
    )
    canonical_access.write_bytes(b" " + canonical_access.read_bytes())
    with pytest.raises(ContractError, match="canonical JSONL"):
        load_access_artifact(canonical_access, canonical_manifest)

    oracle_rows, oracle_manifest = build_oracle_sidecar(rows)
    repeated_oracle = build_oracle_sidecar(rows)
    assert (oracle_rows, oracle_manifest) == repeated_oracle
    corrupted_oracle = [dict(row) for row in oracle_rows]
    corrupted_oracle[0] = {
        **corrupted_oracle[0],
        "next_use_event_seq": 99,
        "next_use_distance": 99,
        "future_use_count": 777,
    }
    corrupted_oracle_manifest = {
        **oracle_manifest,
        "oracle_sha256": sha256_bytes(jsonl_bytes(corrupted_oracle)),
    }
    with pytest.raises(ContractError, match="future labels"):
        validate_oracle_sidecar(
            corrupted_oracle,
            corrupted_oracle_manifest,
            access_rows=rows,
        )
    leaked = dict(rows[0])
    leaked["metadata"] = {"nested": {"next_use_distance": 1}}
    with pytest.raises(ContractError, match="leaks oracle"):
        validate_access_event(leaked)
    wrong_geometry_rows = [dict(row) for row in rows]
    wrong_geometry_rows[0] = {
        **wrong_geometry_rows[0],
        "logical_bytes": 8,
    }
    wrong_geometry_manifest = {
        **manifest,
        "access_stream_sha256": sha256_bytes(
            jsonl_bytes(wrong_geometry_rows)
        ),
    }
    with pytest.raises(ContractError, match="frozen geometry"):
        validate_access_stream(
            wrong_geometry_rows,
            wrong_geometry_manifest,
        )
    malformed_accesses = []
    duplicate_position = [dict(row) for row in rows]
    duplicate_position[1] = {
        **duplicate_position[1],
        "token_start": 0,
    }
    malformed_accesses.append(
        (duplicate_position, "token positions")
    )
    changed_arrival = [dict(row) for row in rows]
    changed_arrival[1] = {
        **changed_arrival[1],
        "arrival_offset_us": 1,
    }
    malformed_accesses.append(
        (changed_arrival, "arrival must be constant")
    )
    reflowed = [
        dict(rows[index])
        for index in (0, 2, 3, 1, 4, 5)
    ]
    for sequence, row in enumerate(reflowed):
        row["event_seq"] = sequence
    reflowed[3]["arrival_offset_us"] = 1_000
    malformed_accesses.append(
        (reflowed, "request rows must be contiguous")
    )
    for malformed_rows, message in malformed_accesses:
        malformed_manifest = {
            **manifest,
            "access_stream_sha256": sha256_bytes(
                jsonl_bytes(malformed_rows)
            ),
        }
        with pytest.raises(ContractError, match=message):
            validate_access_stream(
                malformed_rows,
                malformed_manifest,
            )

    class VisibilityPolicy(LRUPolicy):
        def __init__(self):
            self.visible_fields = []
            self.contexts = []
            self.feedback = []

        def on_access(self, event):
            self.visible_fields.append(set(vars(event)))

        def select_victims(self, context):
            self.contexts.append(context)
            return super().select_victims(context)

        def on_feedback(self, feedback):
            self.feedback.append(feedback)

    visibility_policy = VisibilityPolicy()
    replay = replay_access_stream(
        rows,
        policy=visibility_policy,
        config=ReplayConfig(capacity_bytes=32),
    )
    assert replay.summary["logical_hits"] == 2
    assert replay.summary["decision_semantic_sha256"]
    assert all(
        "metadata" not in fields and "request_id" not in fields
        for fields in visibility_policy.visible_fields
    )
    assert replay.decision_rows[0]["candidate_rows"]
    first_decision = replay.decision_rows[0]
    assert first_decision["decision_cpu_ns"] == first_decision["timing_ns"][
        "select_wall_ns"
    ]
    assert first_decision["timing_ns"]["decision_total_wall_ns"] >= sum(
        value
        for field, value in first_decision["timing_ns"].items()
        if field != "decision_total_wall_ns"
    )
    first_context = visibility_policy.contexts[0]
    pressure = first_context.pressure_snapshot
    assert pressure.source == "logical_resident_bytes_over_capacity_bytes"
    assert pressure.scope == "decision_pre_insert_logical_resident"
    assert pressure.cpu_pressure == pressure.resident_bytes / pressure.capacity_bytes
    assert all(
        getattr(pressure, field) is None
        for field in (
            "ssd_pressure",
            "pending_ssd_jobs",
            "pending_ssd_read_jobs",
            "pending_ssd_write_jobs",
            "pending_ssd_write_bytes",
            "max_pending_ssd_write_jobs",
            "max_pending_ssd_write_bytes",
        )
    )
    eviction_feedback = [
        feedback for feedback in visibility_policy.feedback
        if feedback.action == "evict"
    ]
    assert eviction_feedback
    assert all(
        feedback.success
        and feedback.outcome == "logical_applied"
        and feedback.scope == "logical_replay"
        for feedback in eviction_feedback
    )
    relabelled_rows = copy.deepcopy(rows)
    for row in relabelled_rows:
        row["metadata"].update(
            pressure_class="forbidden-label",
            phase="relabelled-phase",
            scenario="relabelled-scenario",
        )
    relabelled_replay = replay_access_stream(
        relabelled_rows,
        policy=LRUPolicy(),
        config=ReplayConfig(capacity_bytes=32),
    )
    assert decision_semantic_sha256(
        relabelled_replay.decision_rows
    ) == decision_semantic_sha256(replay.decision_rows)
    legacy_decisions = copy.deepcopy(list(replay.decision_rows))
    for row in legacy_decisions:
        row.pop("pressure_snapshot")
        row.pop("candidate_window_contract")
        row.pop("timing_ns")
    validate_decision_trace(legacy_decisions)
    for policy_name in (
        "ghost-pace",
        "ghost-pace.v2",
        "ghost-pace.v3",
        "ghost-pace.v4",
        "ghost-pace.v5",
        "ghost-pace.v6",
        "ghost-pace.v7",
        "ghost-pace.v8",
        "ghost-pace.v11",
        "ghost-pace.v12",
        "pace",
    ):
        parsed_replay = build_policy_replay_parser().parse_args(
            [
                "replay",
                "--access",
                "access.jsonl",
                "--access-manifest",
                "access.manifest.json",
                "--capacity-bytes",
                "32",
                "--policy",
                policy_name,
                "--run-id",
                "parser-only",
                "--trace-role",
                "calibration",
                "--output-dir",
                "parser-only-output",
            ]
        )
        assert parsed_replay.policy == policy_name

    assert pace_effective_pressure(1.0, 0.0) == 0.15
    assert pace_effective_pressure(1.0, 1.0) == 1.0
    assert pace_effective_pressure(None, None) == 0.5
    pace_learner = PressureAdaptiveExpertWeights()
    low_before = pace_learner.weights(0.0)
    high_before = pace_learner.weights(1.0)
    assert low_before == high_before == {
        "recency": 0.5,
        "chain_anchor_recency": 0.5,
    }
    assert pace_learner.update(
        {"recency": 1.0}, pressure=1.0, feedback_weight=1.0
    )
    assert pace_learner.weights(0.0) == low_before
    assert pace_learner.weights(1.0)["recency"] < high_before["recency"]
    pace_learner_snapshot = pace_learner.snapshot()
    assert pace_learner_snapshot["expert_order"] == list(PACE_EXPERTS)
    assert PressureAdaptiveExpertWeights.from_snapshot(
        pace_learner_snapshot
    ).snapshot() == pace_learner_snapshot

    primitive_proposals = build_expert_proposals(
        (
            PACEProposalCandidate("early", 1, 10),
            PACEProposalCandidate("one-touch", 1, 3),
            PACEProposalCandidate("reused", 1, 3),
        ),
        required_size=1,
    )
    assert primitive_proposals.recency == ("early",)
    assert primitive_proposals.chain_anchor_recency == ("one-touch",)

    pace_tracker = PACEGhostTracker(
        max_registry=2,
        feedback_half_life_steps=1.0,
        min_feedback_weight=0.1,
    )
    for step, key in enumerate(("a", "b", "c")):
        pace_tracker.record_eviction(
            key,
            pressure=0.5,
            selected_expert="recency",
            observation_step=step,
        )
    assert list(pace_tracker.evicted_registry) == ["b", "c"]
    assert pace_tracker.registry_overflow_evictions == 1
    stale_recall = pace_tracker.recall("b", current_step=16)
    assert stale_recall is not None and stale_recall["censored"]

    replay_pace = create_policy("ghost-pace")
    assert isinstance(replay_pace, GhostPACEPolicy)

    def observe_pace_event(event, *, access_role, action="hit"):
        replay_pace.on_access(event)
        replay_pace.on_feedback(
            ReplayFeedback(
                event.event_seq,
                action,
                True,
                (event.logical_content_id,),
                access_role=access_role,
            )
        )

    observe_pace_event(
        PolicyAccessEvent(0, 0, "anchor", 0, 16, (0,), 64, 1),
        access_role=PACE_ACCESS_PREFIX_HIT,
        action="miss_insert",
    )
    observe_pace_event(
        PolicyAccessEvent(1, 1, "early", 16, 16, (0,), 64, 1),
        access_role=PACE_ACCESS_SCATTER_HIT,
    )
    replay_pace.finish_chain(1, event_seq=1, commit_allowed=True)
    observe_pace_event(
        PolicyAccessEvent(2, 2, "body", 0, 16, (0,), 64, 2),
        access_role=PACE_ACCESS_PREFIX_HIT,
    )
    replay_pace.finish_chain(2, event_seq=2, commit_allowed=True)
    observe_pace_event(
        PolicyAccessEvent(3, 3, "anchor", 0, 16, (0,), 64, 3),
        access_role=PACE_ACCESS_PREFIX_HIT,
    )
    replay_pace.finish_chain(3, event_seq=3, commit_allowed=True)
    pace_context = EvictionContext(
        decision_seq=0,
        event_seq=4,
        required_free_bytes=64,
        capacity_bytes=128,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="pace-resident",
        candidates=(
            ResidentCandidate("early", 64, 16, (0,), 1, 1),
            ResidentCandidate("body", 64, 16, (0,), 2, 1),
        ),
        candidate_window_truncated=False,
        pressure_snapshot=PressureSnapshot(
            cpu_pressure=1.0,
            ssd_pressure=None,
            pending_ssd_jobs=None,
            pending_ssd_read_jobs=None,
            pending_ssd_write_jobs=None,
            pending_ssd_write_bytes=None,
            max_pending_ssd_write_jobs=None,
            max_pending_ssd_write_bytes=None,
            resident_bytes=128,
            capacity_bytes=128,
            source="logical_resident_bytes_over_capacity_bytes",
            scope="decision_pre_insert_logical_resident",
        ),
    )
    pace_decision = replay_pace.select_victims(pace_context)
    assert pace_decision.logical_content_ids == ("body",)
    with pytest.raises(ReplayError, match="cannot release required bytes"):
        GhostPACEPolicy().select_victims(
            replace(pace_context, event_seq=5, required_free_bytes=129)
        )
    assert "shared_prefix_degree" not in replay_pace.policy_config
    assert "dependent_count" not in replay_pace.policy_config
    assert "is_complete" not in replay_pace.policy_config
    assert replay_pace._ghosts.evicted_registry == {}
    replay_pace.on_feedback(
        ReplayFeedback(
            4,
            "evict",
            True,
            pace_decision.logical_content_ids,
            fallback_reason="forced_test_fallback",
        )
    )
    assert replay_pace._ghosts.evicted_registry == {}
    pace_decision = replay_pace.select_victims(
        replace(pace_context, decision_seq=1, event_seq=5)
    )
    replay_pace.on_feedback(
        ReplayFeedback(5, "evict", True, pace_decision.logical_content_ids)
    )
    assert pace_decision.logical_content_ids == ("early",)
    assert list(replay_pace._ghosts.evicted_registry) == ["early"]
    assert replay_pace._ghost_fingerprint != 0
    learner_updates = replay_pace._learner.update_count
    learner_state_before = replay_pace._learner_state_sha256
    replay_pace.on_access(
        PolicyAccessEvent(5, 5, "early", 0, 16, (0,), 64, 4)
    )
    assert list(replay_pace._ghosts.evicted_registry) == ["early"]
    assert replay_pace._learner.update_count == learner_updates
    replay_pace.on_feedback(
        ReplayFeedback(
            5,
            "miss_insert",
            True,
            ("early",),
            prefix_break_recall=PACE_PREFIX_BREAK_TRUE,
        )
    )
    assert replay_pace._ghosts.evicted_registry == {}
    assert replay_pace._ghost_fingerprint == 0
    assert replay_pace._learner.update_count == learner_updates
    replay_pace.finish_chain(4, event_seq=5, commit_allowed=True)
    assert replay_pace._learner.update_count == learner_updates + 1
    assert replay_pace._learner_state_sha256 != learner_state_before

    assert replay_pace._record_ghost(
        "failed-ready",
        pressure=1.0,
        selected_expert="chain_anchor_recency",
        observation_step=6,
        episode_generation=replay_pace._pressure_episodes.current_generation,
    )
    original_ghost = copy.deepcopy(
        replay_pace._ghosts.evicted_registry["failed-ready"]
    )
    original_fingerprint = replay_pace._ghost_fingerprint
    assert replay_pace._record_ghost(
        "failed-ready",
        pressure=0.0,
        selected_expert="recency",
        observation_step=99,
        episode_generation=replay_pace._pressure_episodes.current_generation,
    ) is False
    assert replay_pace._ghosts.evicted_registry["failed-ready"] == original_ghost
    assert replay_pace._ghost_fingerprint == original_fingerprint
    assert replay_pace._ghosts.overwritten_evictions == 0
    replay_pace.on_access(
        PolicyAccessEvent(6, 6, "failed-ready", 0, 16, (0,), 64)
    )
    pressure_samples_before_failed_ready = replay_pace._pressure_samples
    replay_pace.on_feedback(
        ReplayFeedback(6, "miss_insert", False, ("failed-ready",))
    )
    assert "failed-ready" in replay_pace._ghosts.evicted_registry
    assert not hasattr(replay_pace, "_history")
    assert replay_pace._pressure_samples == pressure_samples_before_failed_ready + 1

    native_pace = PACEEvictionEngine().snapshot(1.0)
    native_signals = {
        "token_count": 16,
        "access_count": 1,
        "reuse_count": 0,
        "ref_count": 0,
        "shared_prefix_degree": 0,
        "is_complete": True,
    }

    native_early_compiled = {
        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
        "pace_compiled_only": True,
        "pace_chain_anchor_recency_clock": 12,
    }
    native_body_compiled = {
        "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
        "pace_compiled_only": True,
        "pace_chain_anchor_recency_clock": 1,
    }
    native_pace_decision = {
        "policy_mode": "pace",
        "step": 10,
        "required_free_blocks": 1,
        "candidate_key_ids": ["early", "body"],
        "resident_rows": [
            {
                "native_key_id": "early",
                "signals": {
                    **native_signals,
                    **native_early_compiled,
                    "token_start": 0,
                    "recency_steps": 10,
                    "dependent_count": 16,
                },
            },
            {
                "native_key_id": "body",
                "signals": {
                    **native_signals,
                    **native_body_compiled,
                    "token_start": 2048,
                    "recency_steps": 9,
                    "dependent_count": 0,
                },
            },
        ],
        "policy_state": {
            "policy_mode": "pace",
            "selection_tier": Tier.CPU.name,
            "coordinator_step": 10,
            "ftrl": None,
            "eviction_engine": {
                "snapshot_version": native_pace["snapshot_version"],
                "algorithm": native_pace["algorithm"],
                "selection_contract": native_pace[
                    "selection_contract"
                ],
                "ghost_key_scope": native_pace["ghost_key_scope"],
                "scoring_contract": native_pace["scoring_contract"],
                "compiled_state_contract": native_pace[
                    "compiled_state_contract"
                ],
                "requested_victims": 1,
                "candidate_count": 2,
                "selection_count": native_pace["selection_count"],
                "fallback_count": native_pace["fallback_count"],
                "lru_bypass_count": native_pace["lru_bypass_count"],
                "pending_proposal_count": native_pace[
                    "pending_proposal_count"
                ],
                "current_step": native_pace["current_step"],
            },
            "pace": {
                "pressure_available": native_pace["pressure_available"],
                "pressure": native_pace["pressure"],
                "weights": native_pace["weights"],
                "compiled_weights": native_pace["compiled_weights"],
                "learner": native_pace["learner"],
                "pressure_episode": native_pace["pressure_episode"],
                "expert_selector": native_pace["expert_selector"],
                "chain_credit": native_pace["chain_credit"],
                "chain_anchor_recency": native_pace["chain_anchor_recency"],
                "resident_shadow": native_pace["resident_shadow"],
                "last_applied_prefix_break_feedback": native_pace[
                    "last_applied_prefix_break_feedback"
                ],
                "lru_bypass_pressure": native_pace[
                    "lru_bypass_pressure"
                ],
                "pressure_components": {
                    "cpu_pressure": 1.0,
                    "recent_cpu_miss_ewma": None,
                    "sample_count": 0,
                    "incomplete_logical_observation_count": 0,
                    "pending_incomplete_logical_observation_count": 0,
                    "source": (
                        "complete_logical_cpu_miss_ewma_0.05_with_"
                        "cpu_occupancy_floor_0.15"
                    ),
                },
            },
            "ghost": {
                **native_pace["ghost"],
                "registry_included": False,
                "registry_required_for_current_decision": False,
                "event_stream_audited_separately": True,
            },
        },
    }
    assert _reproduce_current_decision(native_pace_decision) == ["body"]
    for field, forged_value in (
        ("pace_compiled_contract", "forged"),
        ("pace_compiled_only", False),
        ("pace_chain_anchor_recency_clock", 1 << 63),
    ):
        forged_candidate = copy.deepcopy(native_pace_decision)
        forged_candidate["resident_rows"][1]["signals"][field] = forged_value
        with pytest.raises(
            ContractError,
            match="compiled chain anchor candidate state is invalid",
        ):
            _reproduce_current_decision(forged_candidate)
    grouped_native_pace = copy.deepcopy(native_pace_decision)
    grouped_native_pace["required_free_blocks"] = 2
    grouped_native_pace["candidate_key_ids"] = [
        "early:g0",
        "body:g0",
        "early:g1",
        "body:g1",
    ]
    grouped_native_pace["resident_rows"] = [
        {
            "native_key_id": key_id,
            "logical_content_id": logical_id,
            "group_index": group_index,
            "signals": {
                **native_signals,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": (
                    12 if logical_id == "early" else 1
                ),
                "token_start": token_start,
                "recency_steps": recency_steps,
                "dependent_count": dependent_count,
            },
        }
        for key_id, logical_id, group_index, token_start, recency_steps, dependent_count in (
            ("early:g0", "early", 0, 0, 10, 16),
            ("body:g0", "body", 0, 2048, 9, 0),
            ("early:g1", "early", 1, 0, 10, 16),
            ("body:g1", "body", 1, 2048, 9, 0),
        )
    ]
    grouped_native_pace["policy_state"]["expected_kv_groups"] = 2
    grouped_native_pace["policy_state"]["eviction_engine"].update(
        {"requested_victims": 2, "candidate_count": 4}
    )
    assert _reproduce_current_decision(grouped_native_pace) == [
        "body:g0",
        "body:g1",
    ]
    forged_pace_pressure = copy.deepcopy(native_pace_decision)
    forged_pace_pressure["policy_state"]["pace"]["pressure"] = 0.5
    with pytest.raises(ContractError, match="does not close components"):
        _reproduce_current_decision(forged_pace_pressure)
    forged_pace_compiled = copy.deepcopy(native_pace_decision)
    forged_pace_compiled["policy_state"]["pace"]["compiled_weights"][
        "learner_update_count"
    ] += 1
    with pytest.raises(ContractError, match="engine snapshot"):
        _reproduce_current_decision(forged_pace_compiled)
    forged_pace_selector = copy.deepcopy(native_pace_decision)
    forged_pace_selector["policy_state"]["pace"]["expert_selector"][
        "chain_anchor_recency_credit"
    ] = 2.0
    with pytest.raises(ContractError, match="engine snapshot"):
        _reproduce_current_decision(forged_pace_selector)
    forged_pace_grouping = copy.deepcopy(native_pace_decision)
    forged_pace_grouping["policy_state"]["eviction_engine"].pop(
        "selection_contract"
    )
    with pytest.raises(ContractError, match="identity differs"):
        _reproduce_current_decision(forged_pace_grouping)

    def reconstructed_window(group_count, requested_physical_victims):
        row_bytes = 8
        logical_bytes = row_bytes * group_count
        resident = OrderedDict(
            (
                f"resident-{index}",
                _ResidentBlock(
                    logical_content_id=f"resident-{index}",
                    logical_bytes=logical_bytes,
                    token_count=2,
                    expected_group_indices=tuple(range(group_count)),
                    last_access_event_seq=index,
                    access_count=1,
                ),
            )
            for index in range(80)
        )
        event = AccessEvent(
            event_seq=100,
            request_id="analysis-only",
            arrival_offset_us=0,
            logical_content_id="incoming",
            token_start=0,
            token_count=2,
            expected_group_indices=tuple(range(group_count)),
            logical_bytes=logical_bytes,
            metadata={
                "pressure_class": "must-not-be-read",
                "phase": "must-not-be-read",
                "scenario": "must-not-be-read",
            },
        )
        context, _ = reconstruct_eviction_context(
            resident,
            event=event,
            required_free_bytes=requested_physical_victims * row_bytes,
            capacity_bytes=80 * logical_bytes,
            replay_mode="logical_production_bounded",
            decision_seq=0,
        )
        return context

    for group_count, requested, physical_limit, logical_limit in (
        (1, 1, 64, 64),
        (2, 2, 64, 32),
        (4, 4, 64, 16),
        (1, 16, 64, 64),
        (1, 17, 68, 68),
    ):
        window_context = reconstructed_window(group_count, requested)
        window_contract = window_context.candidate_window_contract
        assert window_contract.candidate_window_unit == "physical_key"
        assert window_contract.kv_group_count == group_count
        assert window_contract.requested_physical_victims == requested
        assert window_contract.physical_candidate_limit == physical_limit
        assert window_contract.logical_candidate_limit == logical_limit
        assert len(window_context.candidates) == logical_limit
    with pytest.raises(ReplayError, match="inconsistent"):
        ReplayFeedback(
            0,
            "evict",
            False,
            ("victim",),
            outcome="logical_applied",
        )
    malformed_decisions = []
    no_victim = copy.deepcopy(list(replay.decision_rows))
    no_victim[0]["selected_logical_ids"] = []
    malformed_decisions.append((no_victim, "at least one victim"))
    future_candidate = copy.deepcopy(list(replay.decision_rows))
    future_candidate[0]["candidate_rows"][0][
        "last_access_event_seq"
    ] = future_candidate[0]["event_seq"] + 1
    malformed_decisions.append(
        (future_candidate, "after the decision")
    )
    mixed_policy = copy.deepcopy(list(replay.decision_rows))
    mixed_policy[-1]["policy_id"] = "other-policy"
    malformed_decisions.append(
        (mixed_policy, "cannot mix")
    )
    for decision_rows, message in malformed_decisions:
        with pytest.raises(ContractError, match=message):
            validate_decision_trace(decision_rows)
    with pytest.raises(ReplayError, match="requires native"):
        replay_reference_snapshot(
            rows,
            recorded_decisions=replay.decision_rows,
            capacity_bytes=32,
        )

    cost = build_cost_profile(
        identity={
            "commit": "test",
            "model": "tiny",
            "context": "4",
            "resource": "cpu",
        },
        samples=[
            {
                "action": "recompute",
                "duration_us": 10.0,
                "unit": "physical_logical_block",
            },
            {
                "action": "cpu_load",
                "duration_us": 2.0,
                "unit": "physical_logical_block",
            },
        ],
    )
    assert cost["actions"]["recompute"]["p50_us"] == 10.0
    assert cost["actions"]["ssd_load"]["p50_us"] is None
    legacy_cost = copy.deepcopy(cost)
    legacy_cost["schema_version"] = "saver.policy-cost-profile.v1"
    legacy_cost.pop("samples_sha256")
    legacy_cost["actions"].pop("cpu_load")
    validate_cost_profile(legacy_cost)
    invalid_cost = copy.deepcopy(cost)
    invalid_cost["actions"]["recompute"]["p50_us"] = -1.0
    with pytest.raises(ContractError, match="non-negative"):
        validate_cost_profile(invalid_cost)
    reversed_quantiles = copy.deepcopy(cost)
    reversed_quantiles["actions"]["recompute"]["p95_us"] = 5.0
    with pytest.raises(ContractError, match="at least p50"):
        validate_cost_profile(reversed_quantiles)

    # Replacement quality is measured by the gap-free prefix from token zero,
    # not by isolated resident blocks after the first request miss.
    prefix_requests = [
        {
            "request_id": "prefix-a",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 0.0,
            "phase": "learn",
            "scenario": "rag",
        },
        {
            "request_id": "interference",
            "prompt": "5 6 7 8",
            "prompt_tokens": 4,
            "arrival_offset_ms": 1.0,
            "phase": "learn",
            "scenario": "rag",
        },
        {
            "request_id": "prefix-recall",
            "prompt": "1 2 3 4",
            "prompt_tokens": 4,
            "arrival_offset_ms": 2.0,
            "phase": "recall",
            "scenario": "rag",
        },
    ]
    prefix_rows, prefix_manifest = build_access_stream(
        prefix_requests,
        trace_manifest,
        tokenizer=TinyTokenizer(),
        geometry_identity=geometry,
    )

    class SequencedVictimPolicy(LRUPolicy):
        policy_id = "test-sequenced-victim.v1"

        def select_victims(self, context):
            index = 0 if context.decision_seq == 0 else -1
            return VictimDecision(
                (context.candidates[index].logical_content_id,),
                reason="test_sequence",
            )

    isolated_replay = replay_access_stream(
        prefix_rows,
        policy=SequencedVictimPolicy(),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_production_bounded",
        ),
    )
    isolated_semantic_sha = decision_semantic_sha256(
        isolated_replay.decision_rows
    )
    evaluation_cost_samples = [
        {
            "action": "recompute",
            "duration_us": 10_000.0,
            "unit": "physical_logical_block",
        },
        {
            "action": "cpu_load",
            "duration_us": 1_000.0,
            "unit": "physical_logical_block",
        },
    ]
    evaluation_cost = build_cost_profile(
        identity={
            "commit": "test-commit",
            "model": "tiny-model",
            "revision": "frozen",
            "tokenizer": tokenizer_identity,
            "geometry": geometry,
            "context": "4",
            "resource": "test-gpu",
        },
        samples=evaluation_cost_samples,
    )
    decision_sha = sha256_bytes(jsonl_bytes(isolated_replay.decision_rows))
    evaluation_cost_sha = sha256_json(evaluation_cost)
    evaluation_cost_samples_sha = sha256_bytes(
        jsonl_bytes(evaluation_cost_samples)
    )
    run_manifest = build_policy_eval_run(
        run_id="isolated-hit",
        trace_role="calibration",
        argv=["replay", "--policy", "test-sequenced-victim"],
        repository_commit="test-commit",
        repository_dirty=False,
        access_manifest=prefix_manifest,
        access_stream_sha256=prefix_manifest["access_stream_sha256"],
        access_manifest_sha256=sha256_json(prefix_manifest),
        decision_trace_sha256=decision_sha,
        oracle_sha256=None,
        cost_profile_sha256=evaluation_cost_sha,
        policy_id="test-sequenced-victim.v1",
        is_oracle=False,
        adapter_source_sha256="b" * 64,
        policy_config={
            "expected_semantic_sha256": isolated_semantic_sha,
        },
        capacity_bytes=48,
        replay_mode="logical_production_bounded",
        replay_started_ns=10,
        replay_finished_ns=20,
    )
    validate_policy_eval_run(run_manifest)
    isolated_evaluation = analyze_policy_run(
        access_rows=prefix_rows,
        access_manifest=prefix_manifest,
        decision_rows=isolated_replay.decision_rows,
        run_manifest=run_manifest,
        access_manifest_sha256=sha256_json(prefix_manifest),
        decision_trace_sha256=decision_sha,
        run_manifest_sha256=sha256_json(run_manifest),
        cost_profile=evaluation_cost,
        cost_profile_sha256=evaluation_cost_sha,
        cost_samples=evaluation_cost_samples,
        cost_samples_sha256=evaluation_cost_samples_sha,
    )
    validate_policy_evaluation(isolated_evaluation)
    assert isolated_evaluation["metrics"]["overall"]["ordinary_hit_tokens"] == 2
    assert (
        isolated_evaluation["metrics"]["overall"][
            "continuous_prefix_hit_tokens"
        ]
        == 0
    )
    assert isolated_evaluation["metrics"]["by_phase"]["recall"][
        "ordinary_hit_tokens"
    ] == 2
    assert isolated_evaluation["metrics"]["cost"]["net_prefix_saved_us"] < 0
    assert isolated_evaluation["qualification"][
        "logical_replay_candidate_eligible"
    ]
    assert not isolated_evaluation["qualification"]["native_candidate_eligible"]
    assert isolated_evaluation["metrics"]["decision_timing"]["scope"] == (
        "decision_total_wall"
    )
    assert isolated_evaluation["metrics"]["cost"]["scope"] == (
        "logical_replay_proxy_not_native_performance"
    )
    assert isolated_evaluation["metrics"]["cost"]["decision_wall_us"] >= (
        isolated_evaluation["metrics"]["cost"]["decision_cpu_us"]
    )
    forged_cost_profile = copy.deepcopy(evaluation_cost)
    forged_cost_profile["actions"]["recompute"].update(
        p50_us=20_000.0,
        p95_us=20_000.0,
    )
    forged_cost_profile_sha = sha256_json(forged_cost_profile)
    forged_cost_run = copy.deepcopy(run_manifest)
    forged_cost_run["inputs"][
        "cost_profile_sha256"
    ] = forged_cost_profile_sha
    with pytest.raises(ContractError, match="raw sample re-aggregation"):
        analyze_policy_run(
            access_rows=prefix_rows,
            access_manifest=prefix_manifest,
            decision_rows=isolated_replay.decision_rows,
            run_manifest=forged_cost_run,
            access_manifest_sha256=sha256_json(prefix_manifest),
            decision_trace_sha256=decision_sha,
            run_manifest_sha256=sha256_json(forged_cost_run),
            cost_profile=forged_cost_profile,
            cost_profile_sha256=forged_cost_profile_sha,
            cost_samples=evaluation_cost_samples,
            cost_samples_sha256=evaluation_cost_samples_sha,
        )
    forged_context_rows = copy.deepcopy(list(isolated_replay.decision_rows))
    forged_context_rows[0]["resident_set_hash"] = "f" * 64
    forged_context_sha = sha256_bytes(jsonl_bytes(forged_context_rows))
    forged_context_run = copy.deepcopy(run_manifest)
    forged_context_run["inputs"]["decision_trace_sha256"] = (
        forged_context_sha
    )
    forged_context_run["policy"]["config"][
        "expected_semantic_sha256"
    ] = decision_semantic_sha256(forged_context_rows)
    with pytest.raises(ContractError, match="candidate context"):
        analyze_policy_run(
            access_rows=prefix_rows,
            access_manifest=prefix_manifest,
            decision_rows=forged_context_rows,
            run_manifest=forged_context_run,
            access_manifest_sha256=sha256_json(prefix_manifest),
            decision_trace_sha256=forged_context_sha,
            run_manifest_sha256=sha256_json(forged_context_run),
            cost_profile=evaluation_cost,
            cost_profile_sha256=evaluation_cost_sha,
            cost_samples=evaluation_cost_samples,
            cost_samples_sha256=evaluation_cost_samples_sha,
        )

    # Adapter smoke stays table-driven inside this existing test so the frozen
    # tests/test_saver collection remains exactly 200 items.
    adapter_cost = {
        **evaluation_cost,
        "identity": {
            **evaluation_cost["identity"],
            "context": "4",
        },
    }
    adapter_replays = {}
    for policy_name in (
        "sieve",
        "arc",
        "value-density-v2",
        "prefix-density-v3",
    ):
        adapter = create_policy(
            policy_name,
            cost_profile=(
                adapter_cost
                if policy_name in {"value-density-v2", "prefix-density-v3"}
                else None
            ),
            expected_model="tiny-model",
            alpha=2,
        )
        first_adapter_replay = replay_access_stream(
            prefix_rows,
            policy=adapter,
            config=ReplayConfig(
                capacity_bytes=48,
                mode="logical_production_bounded",
            ),
        )
        repeated_adapter_replay = replay_access_stream(
            prefix_rows,
            policy=create_policy(
                policy_name,
                cost_profile=(
                    adapter_cost
                    if policy_name
                    in {"value-density-v2", "prefix-density-v3"}
                    else None
                ),
                expected_model="tiny-model",
                alpha=2,
            ),
            config=ReplayConfig(
                capacity_bytes=48,
                mode="logical_production_bounded",
            ),
        )
        assert decision_semantic_sha256(
            first_adapter_replay.decision_rows
        ) == decision_semantic_sha256(repeated_adapter_replay.decision_rows)
        assert all(
            row["fallback_reason"] is None
            for row in first_adapter_replay.decision_rows
        )
        adapter_replays[policy_name] = first_adapter_replay
    assert all(
        score is not None
        for row in adapter_replays["value-density-v2"].decision_rows
        for score in row["candidate_scores"].values()
    )
    assert all(
        score is not None
        for row in adapter_replays["prefix-density-v3"].decision_rows
        for score in row["candidate_scores"].values()
    )

    prefix_density = PrefixDensityPolicy(alpha=2)
    prefix_parent = PolicyAccessEvent(
        0, 0, "prefix-parent", 0, 2, (0,), 16
    )
    prefix_child = PolicyAccessEvent(
        1, 0, "prefix-child", 2, 2, (0,), 16
    )
    for event in (prefix_parent, prefix_child):
        prefix_density.on_access(event)
        prefix_density.on_feedback(
            ReplayFeedback(
                event.event_seq,
                "miss_insert",
                True,
                (event.logical_content_id,),
            )
        )
    assert prefix_density._spans["prefix-parent"] == 4
    child_candidate = ResidentCandidate(
        "prefix-child", 16, 2, (0,), 1, 1
    )
    prefix_density.on_feedback(
        ReplayFeedback(2, "evict", True, ("prefix-parent",))
    )
    assert prefix_density._is_orphan(child_candidate)
    assert "prefix-child" in prefix_density._resident_children[
        "prefix-parent"
    ]
    prefix_parent_recall = PolicyAccessEvent(
        2, 1_000, "prefix-parent", 0, 2, (0,), 16
    )
    prefix_density.on_access(prefix_parent_recall)
    prefix_density.on_feedback(
        ReplayFeedback(2, "miss_insert", True, ("prefix-parent",))
    )
    assert not prefix_density._is_orphan(child_candidate)
    assert prefix_density._spans["prefix-parent"] == 4

    arc = ByteAwareARCPolicy()
    arc_event = PolicyAccessEvent(0, 0, "arc-a", 0, 2, (0,), 16)
    arc.on_access(arc_event)
    arc.on_feedback(ReplayFeedback(0, "miss_insert", True, ("arc-a",)))
    arc.on_access(PolicyAccessEvent(1, 1, "arc-b", 0, 2, (0,), 16))
    arc.on_feedback(ReplayFeedback(1, "miss_insert", True, ("arc-b",)))
    arc_before = (
        tuple(arc._t1.items()),
        tuple(arc._t2.items()),
        tuple(arc._b1.items()),
        tuple(arc._b2.items()),
        arc._p_bytes,
    )
    arc.on_access(PolicyAccessEvent(2, 2, "arc-c", 0, 2, (0,), 16))
    arc_context = EvictionContext(
        decision_seq=0,
        event_seq=2,
        required_free_bytes=16,
        capacity_bytes=32,
        replay_mode="logical_full_resident",
        resident_set_hash="resident",
        candidates=(
            ResidentCandidate("arc-a", 16, 2, (0,), 0, 1),
            ResidentCandidate("arc-b", 16, 2, (0,), 1, 1),
        ),
        candidate_window_truncated=False,
    )
    arc.select_victims(arc_context)
    assert (
        tuple(arc._t1.items()),
        tuple(arc._t2.items()),
        tuple(arc._b1.items()),
        tuple(arc._b2.items()),
        arc._p_bytes,
    ) == arc_before
    arc.on_feedback(
        ReplayFeedback(
            2,
            "evict",
            False,
            ("arc-a",),
            outcome="logical_apply_failed",
            scope="logical_replay",
        )
    )
    assert arc._pending_projection is None and not arc._pending_access

    assert create_policy("arc").policy_id == "arc-lru-window.v2"
    assert create_policy("arc-lru-window.v2").policy_id == "arc-lru-window.v2"
    assert create_policy("arc-byte-aware.v1").policy_id == "arc-byte-aware.v1"

    def seed_arc_v2(*, hidden_id, hidden_hit):
        policy = ARCLRUWindowPolicy()
        for sequence, content_id in enumerate(("visible-t1", "visible-t2", hidden_id)):
            policy.on_access(
                PolicyAccessEvent(sequence, sequence, content_id, 0, 2, (0,), 16)
            )
            policy.on_feedback(
                ReplayFeedback(sequence, "miss_insert", True, (content_id,))
            )
        policy.on_access(
            PolicyAccessEvent(3, 3, "visible-t2", 0, 2, (0,), 16)
        )
        policy.on_feedback(ReplayFeedback(3, "hit", True, ("visible-t2",)))
        if hidden_hit:
            policy.on_access(PolicyAccessEvent(4, 4, hidden_id, 0, 2, (0,), 16))
            policy.on_feedback(ReplayFeedback(4, "hit", True, (hidden_id,)))
        policy._capacity_bytes = 48
        policy._p_bytes = 16
        policy.on_access(PolicyAccessEvent(5, 5, "incoming", 0, 2, (0,), 16))
        return policy

    window_context = EvictionContext(
        decision_seq=0,
        event_seq=5,
        required_free_bytes=16,
        capacity_bytes=48,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(
            ResidentCandidate("visible-t1", 16, 2, (0,), 0, 1),
            ResidentCandidate("visible-t2", 16, 2, (0,), 1, 2),
        ),
        candidate_window_truncated=True,
    )
    hidden_t1_arc = seed_arc_v2(hidden_id="hidden-t1", hidden_hit=False)
    hidden_t2_arc = seed_arc_v2(hidden_id="hidden-t2", hidden_hit=True)
    hidden_t1_decision = hidden_t1_arc.select_victims(window_context)
    hidden_t2_decision = hidden_t2_arc.select_victims(window_context)
    assert hidden_t1_decision.logical_content_ids == ("visible-t1",)
    assert hidden_t2_decision.logical_content_ids == ("visible-t1",)
    assert (
        hidden_t1_decision.policy_state_digest
        == hidden_t2_decision.policy_state_digest
    )
    assert hidden_t1_arc.last_scan_steps <= 2 * len(window_context.candidates)
    assert hidden_t2_arc.last_scan_steps <= 2 * len(window_context.candidates)
    hidden_t1_arc.on_feedback(
        ReplayFeedback(5, "evict", False, hidden_t1_decision.logical_content_ids)
    )
    hidden_t2_arc.on_feedback(
        ReplayFeedback(5, "evict", False, hidden_t2_decision.logical_content_ids)
    )

    class NoIterationOrderedDict(OrderedDict):
        def __iter__(self):
            raise AssertionError("bounded ARC iterated hidden resident state")

        def __reversed__(self):
            raise AssertionError("bounded ARC reversed hidden resident state")

        def items(self):
            raise AssertionError("bounded ARC enumerated hidden resident state")

        def keys(self):
            raise AssertionError("bounded ARC enumerated hidden resident state")

        def values(self):
            raise AssertionError("bounded ARC enumerated hidden resident state")

    guarded_arc = seed_arc_v2(hidden_id="guarded-hidden", hidden_hit=False)
    for name in guarded_arc._LIST_NAMES:
        original = guarded_arc._values(name)
        guarded = NoIterationOrderedDict()
        for content_id, logical_bytes in OrderedDict.items(original):
            OrderedDict.__setitem__(guarded, content_id, logical_bytes)
        setattr(guarded_arc, f"_{name}", guarded)
    guarded_decision = guarded_arc.select_victims(window_context)
    assert guarded_decision.logical_content_ids == ("visible-t1",)
    assert guarded_arc.last_scan_steps <= 2 * len(window_context.candidates)
    guarded_arc.on_feedback(
        ReplayFeedback(5, "evict", False, guarded_decision.logical_content_ids)
    )

    ghost_arc = ARCLRUWindowPolicy()
    ghost_arc.on_access(PolicyAccessEvent(0, 0, "ghost-a", 0, 2, (0,), 16))
    ghost_arc.on_feedback(ReplayFeedback(0, "miss_insert", True, ("ghost-a",)))
    ghost_arc.on_access(PolicyAccessEvent(1, 1, "resident-b", 0, 2, (0,), 16))
    one_candidate_context = EvictionContext(
        decision_seq=0,
        event_seq=1,
        required_free_bytes=16,
        capacity_bytes=16,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(ResidentCandidate("ghost-a", 16, 2, (0,), 0, 1),),
        candidate_window_truncated=False,
    )
    first_ghost_decision = ghost_arc.select_victims(one_candidate_context)
    ghost_arc.on_feedback(
        ReplayFeedback(
            1,
            "evict",
            True,
            first_ghost_decision.logical_content_ids,
        )
    )
    ghost_arc.on_feedback(ReplayFeedback(1, "miss_insert", True, ("resident-b",)))
    assert tuple(ghost_arc._b1) == ("ghost-a",)
    ghost_state_before_failed_recall = (
        tuple(ghost_arc._t1.items()),
        tuple(ghost_arc._t2.items()),
        tuple(ghost_arc._b1.items()),
        tuple(ghost_arc._b2.items()),
        dict(ghost_arc._list_bytes),
        ghost_arc._p_bytes,
        ghost_arc._capacity_bytes,
    )
    ghost_arc.on_access(PolicyAccessEvent(2, 2, "ghost-a", 0, 2, (0,), 16))
    ghost_arc.on_feedback(ReplayFeedback(2, "miss_insert", False, ("ghost-a",)))
    assert (
        tuple(ghost_arc._t1.items()),
        tuple(ghost_arc._t2.items()),
        tuple(ghost_arc._b1.items()),
        tuple(ghost_arc._b2.items()),
        dict(ghost_arc._list_bytes),
        ghost_arc._p_bytes,
        ghost_arc._capacity_bytes,
    ) == ghost_state_before_failed_recall
    assert not ghost_arc._pending_access and not ghost_arc._pending_ghost_hit

    fallback_arc = ARCLRUWindowPolicy()
    fallback_arc.on_access(PolicyAccessEvent(0, 0, "old", 0, 2, (0,), 16))
    fallback_arc.on_feedback(ReplayFeedback(0, "miss_insert", True, ("old",)))
    fallback_arc.on_access(PolicyAccessEvent(1, 1, "new", 0, 2, (0,), 16))
    fallback_context = EvictionContext(
        decision_seq=0,
        event_seq=1,
        required_free_bytes=16,
        capacity_bytes=16,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(ResidentCandidate("old", 16, 2, (0,), 0, 1),),
        candidate_window_truncated=False,
    )
    fallback_decision = fallback_arc.select_victims(fallback_context)
    fallback_arc.on_feedback(
        ReplayFeedback(
            1,
            "evict",
            True,
            fallback_decision.logical_content_ids,
            fallback_reason="invalid_or_insufficient_policy_selection",
        )
    )
    fallback_arc.on_feedback(ReplayFeedback(1, "miss_insert", True, ("new",)))
    assert tuple(fallback_arc._t1) == ("new",)
    assert not fallback_arc._t2 and not fallback_arc._b1 and not fallback_arc._b2
    assert fallback_arc._p_bytes == 0
    for name in fallback_arc._LIST_NAMES:
        values = fallback_arc._values(name)
        assert fallback_arc._list_bytes[name] == sum(
            OrderedDict.values(values)
        )

    class RaisingARC(ARCLRUWindowPolicy):
        def select_victims(self, context):
            raise RuntimeError(f"synthetic policy failure at {context.event_seq}")

    class InvalidARC(ARCLRUWindowPolicy):
        def select_victims(self, context):
            return VictimDecision((), reason="synthetic_invalid")

    for fallback_policy in (RaisingARC(), InvalidARC()):
        fallback_replay = replay_access_stream(
            prefix_rows,
            policy=fallback_policy,
            config=ReplayConfig(
                capacity_bytes=48,
                mode="logical_production_bounded",
            ),
        )
        assert fallback_replay.decision_rows
        assert all(
            row["fallback_reason"] is not None
            for row in fallback_replay.decision_rows
        )
        assert not fallback_policy._b1 and not fallback_policy._b2
        assert fallback_policy._p_bytes == 0

    delayed_arc = ARCLRUWindowPolicy()
    delayed_arc.on_access(PolicyAccessEvent(0, 0, "delayed-old", 0, 2, (0,), 16))
    delayed_arc.on_feedback(
        ReplayFeedback(0, "miss_insert", True, ("delayed-old",))
    )
    delayed_arc.on_access(PolicyAccessEvent(1, 1, "delayed-new", 0, 2, (0,), 16))
    delayed_context = EvictionContext(
        decision_seq=0,
        event_seq=1,
        required_free_bytes=16,
        capacity_bytes=16,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(ResidentCandidate("delayed-old", 16, 2, (0,), 0, 1),),
        candidate_window_truncated=False,
    )
    delayed_decision = delayed_arc.select_victims(delayed_context)
    delayed_before = tuple(delayed_arc._t1.items())
    delayed_arc.on_feedback(
        ReplayFeedback(99, "evict", True, delayed_decision.logical_content_ids)
    )
    assert tuple(delayed_arc._t1.items()) == delayed_before
    assert delayed_arc._pending_projection is not None
    delayed_arc.on_feedback(
        ReplayFeedback(1, "evict", True, delayed_decision.logical_content_ids)
    )
    after_exact_eviction = (
        tuple(delayed_arc._t1.items()),
        tuple(delayed_arc._b1.items()),
        delayed_arc._p_bytes,
    )
    delayed_arc.on_feedback(
        ReplayFeedback(1, "evict", True, delayed_decision.logical_content_ids)
    )
    assert (
        tuple(delayed_arc._t1.items()),
        tuple(delayed_arc._b1.items()),
        delayed_arc._p_bytes,
    ) == after_exact_eviction
    delayed_arc.on_feedback(
        ReplayFeedback(99, "miss_insert", True, ("delayed-new",))
    )
    assert "delayed-new" not in delayed_arc._t1
    delayed_arc.on_feedback(
        ReplayFeedback(1, "miss_insert", True, ("delayed-new",))
    )
    after_exact_insert = (
        tuple(delayed_arc._t1.items()),
        tuple(delayed_arc._b1.items()),
        delayed_arc._p_bytes,
    )
    delayed_arc.on_feedback(
        ReplayFeedback(1, "miss_insert", True, ("delayed-new",))
    )
    assert (
        tuple(delayed_arc._t1.items()),
        tuple(delayed_arc._b1.items()),
        delayed_arc._p_bytes,
    ) == after_exact_insert

    failed_insert_arc = ARCLRUWindowPolicy()
    failed_insert_arc._add("t1", "failed-old", 16)
    failed_insert_arc._capacity_bytes = 16
    failed_insert_arc.on_access(
        PolicyAccessEvent(1, 1, "failed-new", 0, 2, (0,), 16)
    )
    failed_insert_context = EvictionContext(
        decision_seq=0,
        event_seq=1,
        required_free_bytes=16,
        capacity_bytes=16,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(ResidentCandidate("failed-old", 16, 2, (0,), 0, 1),),
        candidate_window_truncated=False,
    )
    failed_insert_decision = failed_insert_arc.select_victims(
        failed_insert_context
    )
    failed_insert_arc.on_feedback(
        ReplayFeedback(
            1,
            "evict",
            True,
            failed_insert_decision.logical_content_ids,
        )
    )
    failed_insert_state = (
        tuple(failed_insert_arc._t1.items()),
        tuple(failed_insert_arc._b1.items()),
        failed_insert_arc._p_bytes,
    )
    failed_insert_arc.on_feedback(
        ReplayFeedback(1, "miss_insert", False, ("failed-new",))
    )
    assert (
        tuple(failed_insert_arc._t1.items()),
        tuple(failed_insert_arc._b1.items()),
        failed_insert_arc._p_bytes,
    ) == failed_insert_state
    assert "failed-new" not in failed_insert_arc._t1
    assert not failed_insert_arc._pending_access

    partial_arc = ARCLRUWindowPolicy()
    for sequence, content_id in enumerate(("partial-a", "partial-b")):
        partial_arc.on_access(
            PolicyAccessEvent(sequence, sequence, content_id, 0, 2, (0,), 16)
        )
        partial_arc.on_feedback(
            ReplayFeedback(sequence, "miss_insert", True, (content_id,))
        )
    partial_arc.on_access(
        PolicyAccessEvent(2, 2, "partial-new", 0, 2, (0,), 32)
    )
    partial_context = EvictionContext(
        decision_seq=0,
        event_seq=2,
        required_free_bytes=32,
        capacity_bytes=32,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(
            ResidentCandidate("partial-a", 16, 2, (0,), 0, 1),
            ResidentCandidate("partial-b", 16, 2, (0,), 1, 1),
        ),
        candidate_window_truncated=False,
    )
    partial_decision = partial_arc.select_victims(partial_context)
    partial_state = tuple(partial_arc._t1.items())
    partial_arc.on_feedback(
        ReplayFeedback(2, "evict", True, partial_decision.logical_content_ids[:1])
    )
    assert tuple(partial_arc._t1.items()) == partial_state
    assert partial_arc._pending_projection is not None
    partial_arc.on_feedback(
        ReplayFeedback(2, "evict", False, partial_decision.logical_content_ids)
    )
    assert tuple(partial_arc._t1.items()) == partial_state
    assert partial_arc._pending_projection is None

    ghost_ratio_arcs = []
    for extra_b2_bytes in (0, 32):
        policy = ARCLRUWindowPolicy()
        policy._add("t1", "ratio-t1", 16)
        policy._add("t2", "ratio-t2", 16)
        policy._add("b1", "ratio-recall", 16)
        if extra_b2_bytes:
            policy._add("b2", "hidden-ratio-history", extra_b2_bytes)
        policy._capacity_bytes = 64
        policy._p_bytes = 16
        policy.on_access(
            PolicyAccessEvent(10, 10, "ratio-recall", 0, 2, (0,), 16)
        )
        ghost_ratio_arcs.append(policy)
    ratio_context = EvictionContext(
        decision_seq=0,
        event_seq=10,
        required_free_bytes=16,
        capacity_bytes=64,
        replay_mode="logical_production_bounded",
        resident_set_hash="resident",
        candidates=(
            ResidentCandidate("ratio-t1", 16, 2, (0,), 0, 1),
            ResidentCandidate("ratio-t2", 16, 2, (0,), 1, 2),
        ),
        candidate_window_truncated=True,
    )
    ratio_decisions = [policy.select_victims(ratio_context) for policy in ghost_ratio_arcs]
    assert ratio_decisions[0].logical_content_ids == ratio_decisions[1].logical_content_ids
    assert ratio_decisions[0].policy_state_digest == ratio_decisions[1].policy_state_digest
    for policy, decision in zip(ghost_ratio_arcs, ratio_decisions, strict=True):
        policy.on_feedback(
            ReplayFeedback(10, "evict", True, decision.logical_content_ids)
        )
        policy.on_feedback(
            ReplayFeedback(10, "miss_insert", True, ("ratio-recall",))
        )
    assert ghost_ratio_arcs[0]._p_bytes != ghost_ratio_arcs[1]._p_bytes

    legacy_bounded = ByteAwareARCPolicy()
    legacy_bounded.on_access(PolicyAccessEvent(0, 0, "legacy", 0, 2, (0,), 16))
    legacy_bounded.on_feedback(
        ReplayFeedback(0, "miss_insert", True, ("legacy",))
    )
    legacy_bounded.on_access(
        PolicyAccessEvent(1, 1, "legacy-incoming", 0, 2, (0,), 16)
    )
    legacy_bounded_decision = legacy_bounded.select_victims(
        EvictionContext(
            decision_seq=0,
            event_seq=1,
            required_free_bytes=16,
            capacity_bytes=16,
            replay_mode="logical_production_bounded",
            resident_set_hash="resident",
            candidates=(ResidentCandidate("legacy", 16, 2, (0,), 0, 1),),
            candidate_window_truncated=False,
        )
    )
    assert legacy_bounded_decision.logical_content_ids == ("legacy",)

    sieve = SIEVEPolicy()
    for sequence, content_id in enumerate(("outside", "inside-a", "inside-b")):
        sieve.on_access(
            PolicyAccessEvent(sequence, sequence, content_id, 0, 2, (0,), 16)
        )
        sieve.on_feedback(
            ReplayFeedback(sequence, "miss_insert", True, (content_id,))
        )
    sieve._visited["outside"] = True
    outside_before = sieve._visited["outside"]
    bounded_sieve = sieve.select_victims(
        EvictionContext(
            decision_seq=0,
            event_seq=4,
            required_free_bytes=16,
            capacity_bytes=48,
            replay_mode="logical_production_bounded",
            resident_set_hash="resident",
            candidates=(
                ResidentCandidate("inside-a", 16, 2, (0,), 1, 1),
                ResidentCandidate("inside-b", 16, 2, (0,), 2, 1),
            ),
            candidate_window_truncated=True,
        )
    )
    sieve.on_feedback(
        ReplayFeedback(
            4,
            "evict",
            True,
            bounded_sieve.logical_content_ids,
        )
    )
    assert sieve._visited["outside"] is outside_before
    assert "candidate_window_bounded" in bounded_sieve.reason

    belady_rows, _ = build_oracle_sidecar(prefix_rows)
    baseline_replay = replay_access_stream(
        prefix_rows,
        policy=LRUPolicy(),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_production_bounded",
        ),
    )
    belady_replay = replay_access_stream(
        prefix_rows,
        policy=BeladyPolicy.from_oracle_rows(belady_rows),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_production_bounded",
            allow_oracle_policy=True,
        ),
    )
    baseline_repeat = replay_access_stream(
        prefix_rows,
        policy=LRUPolicy(),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_production_bounded",
        ),
    )
    belady_repeat = replay_access_stream(
        prefix_rows,
        policy=BeladyPolicy.from_oracle_rows(belady_rows),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_production_bounded",
            allow_oracle_policy=True,
        ),
    )
    assert decision_semantic_sha256(
        baseline_replay.decision_rows
    ) == decision_semantic_sha256(baseline_repeat.decision_rows)
    assert decision_semantic_sha256(
        belady_replay.decision_rows
    ) == decision_semantic_sha256(belady_repeat.decision_rows)
    timing_only_change = copy.deepcopy(list(baseline_replay.decision_rows))
    for row in timing_only_change:
        row.pop("timing_ns")
    timing_only_change[0]["decision_cpu_ns"] += 1
    assert decision_semantic_sha256(
        timing_only_change
    ) == decision_semantic_sha256(baseline_replay.decision_rows)
    total_timing_only_change = copy.deepcopy(list(baseline_replay.decision_rows))
    total_timing_only_change[0]["timing_ns"]["decision_total_wall_ns"] += 1
    assert decision_semantic_sha256(
        total_timing_only_change
    ) == decision_semantic_sha256(baseline_replay.decision_rows)
    assert all(
        row["fallback_reason"] is None
        for replayed in (baseline_replay, baseline_repeat, belady_replay, belady_repeat)
        for row in replayed.decision_rows
    )
    full_baseline_replay = replay_access_stream(
        prefix_rows,
        policy=LRUPolicy(),
        config=ReplayConfig(
            capacity_bytes=48,
            mode="logical_full_resident",
        ),
    )
    full_arc_replay = replay_access_stream(
        prefix_rows,
        policy=ARCLRUWindowPolicy(),
        config=ReplayConfig(capacity_bytes=48, mode="logical_full_resident"),
    )
    full_arc_repeat = replay_access_stream(
        prefix_rows,
        policy=ARCLRUWindowPolicy(),
        config=ReplayConfig(capacity_bytes=48, mode="logical_full_resident"),
    )
    assert decision_semantic_sha256(
        full_arc_replay.decision_rows
    ) == decision_semantic_sha256(full_arc_repeat.decision_rows)
    assert all(row["fallback_reason"] is None for row in full_arc_replay.decision_rows)

    def evaluation_for(
        replayed,
        *,
        policy_id,
        oracle,
        alpha=None,
        policy_config_extra=None,
    ):
        replay_mode = getattr(replayed, "summary", {}).get(
            "replay_mode",
            "logical_production_bounded",
        )
        semantic_sha = decision_semantic_sha256(replayed.decision_rows)
        replayed_sha = sha256_bytes(jsonl_bytes(replayed.decision_rows))
        policy_config = {"expected_semantic_sha256": semantic_sha}
        if alpha is not None:
            policy_config["alpha"] = alpha
        if policy_config_extra is not None:
            policy_config.update(policy_config_extra)
        candidate_run = build_policy_eval_run(
            run_id=f"{policy_id}-{replay_mode}",
            trace_role="calibration",
            argv=["replay", "--policy", policy_id],
            repository_commit="test-commit",
            repository_dirty=False,
            access_manifest=prefix_manifest,
            access_stream_sha256=prefix_manifest["access_stream_sha256"],
            access_manifest_sha256=sha256_json(prefix_manifest),
            decision_trace_sha256=replayed_sha,
            oracle_sha256=("c" * 64 if oracle else None),
            cost_profile_sha256=evaluation_cost_sha,
            policy_id=policy_id,
            is_oracle=oracle,
            adapter_source_sha256="d" * 64,
            policy_config=policy_config,
            capacity_bytes=48,
            replay_mode=replay_mode,
            replay_started_ns=1,
            replay_finished_ns=2,
        )
        evaluation = analyze_policy_run(
            access_rows=prefix_rows,
            access_manifest=prefix_manifest,
            decision_rows=replayed.decision_rows,
            run_manifest=candidate_run,
            access_manifest_sha256=sha256_json(prefix_manifest),
            decision_trace_sha256=replayed_sha,
            run_manifest_sha256=sha256_json(candidate_run),
            cost_profile=evaluation_cost,
            cost_profile_sha256=evaluation_cost_sha,
            cost_samples=evaluation_cost_samples,
            cost_samples_sha256=evaluation_cost_samples_sha,
        )
        return evaluation, candidate_run

    baseline_evaluation, baseline_run = evaluation_for(
        baseline_replay,
        policy_id="lru-reference.v1",
        oracle=False,
    )
    belady_evaluation, belady_run = evaluation_for(
        belady_replay,
        policy_id="belady-oracle.v1",
        oracle=True,
    )
    full_baseline_evaluation, full_baseline_run = evaluation_for(
        full_baseline_replay,
        policy_id="lru-reference.v1",
        oracle=False,
    )
    arc_v2_evaluation, arc_v2_run = evaluation_for(
        adapter_replays["arc"],
        policy_id="arc-lru-window.v2",
        oracle=False,
        policy_config_extra=dict(create_policy("arc").policy_config),
    )
    _assert_run_reproduces_from_sources(
        role="candidate",
        access_rows=prefix_rows,
        access_manifest=prefix_manifest,
        decision_rows=adapter_replays["arc"].decision_rows,
        run_manifest=arc_v2_run,
        cost_profile=evaluation_cost,
    )
    assert arc_v2_evaluation["identity"]["policy_id"] == "arc-lru-window.v2"
    bounded_window_rows = copy.deepcopy(list(baseline_replay.decision_rows))
    full_window_rows = copy.deepcopy(list(full_baseline_replay.decision_rows))
    assert all(
        "timing_ns" in row
        for row in bounded_window_rows + full_window_rows
    )
    bounded_window_evaluation, bounded_window_run = evaluation_for(
        SimpleNamespace(
            decision_rows=bounded_window_rows,
            summary={"replay_mode": "logical_production_bounded"},
        ),
        policy_id="lru-reference.v1",
        oracle=False,
    )
    full_window_evaluation, full_window_run = evaluation_for(
        SimpleNamespace(
            decision_rows=full_window_rows,
            summary={"replay_mode": "logical_full_resident"},
        ),
        policy_id="lru-reference.v1",
        oracle=False,
    )
    prefix_access_path = tmp_path / "prefix-access.jsonl"
    prefix_access_manifest_path = tmp_path / "prefix-access.manifest.json"
    write_jsonl(prefix_access_path, prefix_rows)
    write_json(prefix_access_manifest_path, prefix_manifest)
    bounded_decision_path = tmp_path / "bounded-lru-decisions.jsonl"
    bounded_run_path = tmp_path / "bounded-lru-run.json"
    bounded_evaluation_path = tmp_path / "bounded-lru-evaluation.json"
    full_decision_path = tmp_path / "full-lru-decisions.jsonl"
    full_run_path = tmp_path / "full-lru-run.json"
    full_evaluation_path = tmp_path / "full-lru-evaluation.json"
    write_jsonl(bounded_decision_path, bounded_window_rows)
    write_json(bounded_run_path, bounded_window_run)
    write_json(bounded_evaluation_path, bounded_window_evaluation)
    write_jsonl(full_decision_path, full_window_rows)
    write_json(full_run_path, full_window_run)
    write_json(full_evaluation_path, full_window_evaluation)
    window_analysis, window_comparison = build_policy_window_reports(
        access_stream=prefix_access_path,
        access_manifest=prefix_access_manifest_path,
        bounded_decision_trace=bounded_decision_path,
        bounded_run_manifest=bounded_run_path,
        bounded_evaluation=bounded_evaluation_path,
        full_decision_trace=full_decision_path,
        full_run_manifest=full_run_path,
        full_evaluation=full_evaluation_path,
    )
    validate_policy_window_analysis(window_analysis)
    validate_policy_window_comparison(window_comparison)
    assert window_analysis["decision_alignment"]["first_divergence_event_seq"] is None
    assert window_analysis["decision_alignment"]["different_victim_events"] == 0
    assert window_comparison["qualification"] == {
        "same_authority": True,
        "cross_mode_diagnostic": True,
        "cost_available": False,
        "semantic_stable": True,
        "native_claim_eligible": False,
    }
    forged_cost_qualification = copy.deepcopy(window_comparison)
    forged_cost_qualification["qualification"]["cost_available"] = True
    with pytest.raises(ContractError, match="cannot qualify cost"):
        validate_policy_window_comparison(forged_cost_qualification)
    tampered_full_path = tmp_path / "tampered-full-lru-decisions.jsonl"
    tampered_full_rows = copy.deepcopy(list(full_baseline_replay.decision_rows))
    tampered_full_rows[0]["reason"] = "tampered"
    write_jsonl(tampered_full_path, tampered_full_rows)
    with pytest.raises(ContractError, match="not bound to source artifacts"):
        build_policy_window_reports(
            access_stream=prefix_access_path,
            access_manifest=prefix_access_manifest_path,
            bounded_decision_trace=bounded_decision_path,
            bounded_run_manifest=bounded_run_path,
            bounded_evaluation=bounded_evaluation_path,
            full_decision_trace=tampered_full_path,
            full_run_manifest=full_run_path,
            full_evaluation=full_evaluation_path,
        )
    forged_full_evaluation = copy.deepcopy(full_window_evaluation)
    forged_full_evaluation["metrics"]["overall"]["ordinary_hit_tokens"] += 2
    forged_full_evaluation["metrics"]["overall"]["ordinary_hit_rate"] = (
        forged_full_evaluation["metrics"]["overall"]["ordinary_hit_tokens"]
        / forged_full_evaluation["metrics"]["overall"]["eligible_prefix_tokens"]
    )
    forged_full_evaluation_path = tmp_path / "forged-full-lru-evaluation.json"
    write_json(forged_full_evaluation_path, forged_full_evaluation)
    with pytest.raises(ContractError, match="differs from source reconstruction"):
        build_policy_window_reports(
            access_stream=prefix_access_path,
            access_manifest=prefix_access_manifest_path,
            bounded_decision_trace=bounded_decision_path,
            bounded_run_manifest=bounded_run_path,
            bounded_evaluation=bounded_evaluation_path,
            full_decision_trace=full_decision_path,
            full_run_manifest=full_run_path,
            full_evaluation=forged_full_evaluation_path,
        )
    parsed_window_compare = build_policy_replay_parser().parse_args(
        [
            "compare-windows",
            "--access",
            str(prefix_access_path),
            "--access-manifest",
            str(prefix_access_manifest_path),
            "--bounded-decision-trace",
            str(bounded_decision_path),
            "--bounded-run-manifest",
            str(bounded_run_path),
            "--bounded-evaluation",
            str(bounded_evaluation_path),
            "--full-decision-trace",
            str(full_decision_path),
            "--full-run-manifest",
            str(full_run_path),
            "--full-evaluation",
            str(full_evaluation_path),
            "--output-dir",
            str(tmp_path / "window-comparison"),
        ]
    )
    assert parsed_window_compare.command == "compare-windows"
    window_cli_result = parsed_window_compare.handler(parsed_window_compare)
    assert Path(window_cli_result["window_analysis"]).is_file()
    assert Path(window_cli_result["comparison_summary"]).is_file()
    comparison = compare_policy_evaluations(
        access_rows=prefix_rows,
        access_manifest=prefix_manifest,
        access_manifest_sha256=sha256_json(prefix_manifest),
        cost_profile=evaluation_cost,
        cost_profile_sha256=evaluation_cost_sha,
        cost_samples=evaluation_cost_samples,
        cost_samples_sha256=evaluation_cost_samples_sha,
        baseline_decision_rows=baseline_replay.decision_rows,
        baseline_decision_trace_sha256=sha256_bytes(
            jsonl_bytes(baseline_replay.decision_rows)
        ),
        baseline_run_manifest=baseline_run,
        baseline_run_manifest_sha256=sha256_json(baseline_run),
        candidate_decision_rows=isolated_replay.decision_rows,
        candidate_decision_trace_sha256=decision_sha,
        candidate_run_manifest=run_manifest,
        candidate_run_manifest_sha256=sha256_json(run_manifest),
        bounded_belady_decision_rows=belady_replay.decision_rows,
        bounded_belady_decision_trace_sha256=sha256_bytes(
            jsonl_bytes(belady_replay.decision_rows)
        ),
        bounded_belady_run_manifest=belady_run,
        bounded_belady_run_manifest_sha256=sha256_json(belady_run),
    )
    validate_policy_comparison(comparison)
    assert not comparison["gates"]["continuous_prefix_above_lru"]
    assert comparison["identity"]["trace_role"] == "calibration"
    assert comparison["gates"][
        "heldout_authority_satisfied_if_required"
    ]
    assert "heldout_trace" not in comparison["gates"]
    assert not comparison["gates"]["primary_capacity_and_mode"]
    assert not comparison["gates"][
        "calibration_minimum_continuous_prefix_gain"
    ]
    assert not comparison["gates"]["native_ab_qualified"]
    assert not comparison["gates"]["logical_replay_candidate_eligible"]

    current_comparison = copy.deepcopy(comparison)
    current_comparison["identity"].pop("trace_role")
    current_comparison["deltas"].pop(
        "continuous_prefix_hit_tokens_below_belady_continuous"
    )
    current_comparison["gates"]["heldout_trace"] = current_comparison[
        "gates"
    ].pop("heldout_authority_satisfied_if_required")
    validate_policy_comparison(current_comparison)

    legacy_comparison = copy.deepcopy(current_comparison)
    legacy_comparison["identity"].pop("gate_contract")
    for field in (
        "decision_total_wall_us_vs_lru",
        "continuous_prefix_hit_rate_pp_vs_lru",
    ):
        legacy_comparison["deltas"].pop(field)
    for field in (
        "calibration_minimum_continuous_prefix_gain",
        "candidate_total_wall_p95_within_lru_3x",
        "logical_replay_candidate_eligible",
    ):
        legacy_comparison["gates"].pop(field)
    validate_policy_comparison(legacy_comparison)

    authority_without_role = copy.deepcopy(comparison)
    authority_without_role["identity"].pop("trace_role")
    with pytest.raises(ContractError, match="mixes artifact version fields"):
        validate_policy_comparison(authority_without_role)

    role_with_current_shape = copy.deepcopy(current_comparison)
    role_with_current_shape["identity"]["trace_role"] = "calibration"
    with pytest.raises(ContractError, match="mixes artifact version fields"):
        validate_policy_comparison(role_with_current_shape)

    source_without_continuous_delta = copy.deepcopy(comparison)
    source_without_continuous_delta["deltas"].pop(
        "continuous_prefix_hit_tokens_below_belady_continuous"
    )
    with pytest.raises(ContractError, match="mixes artifact version fields"):
        validate_policy_comparison(source_without_continuous_delta)

    parsed_calibration_compare = build_policy_replay_parser().parse_args(
        [
            "compare",
            "--access",
            "access.jsonl",
            "--access-manifest",
            "access.manifest.json",
            "--cost-profile",
            "cost-profile.json",
            "--cost-samples",
            "cost-samples.jsonl",
            "--baseline-decision-trace",
            "lru/decision-trace.jsonl",
            "--baseline-run-manifest",
            "lru/run-manifest.json",
            "--candidate-decision-trace",
            "pace/decision-trace.jsonl",
            "--candidate-run-manifest",
            "pace/run-manifest.json",
            "--bounded-belady-decision-trace",
            "belady/decision-trace.jsonl",
            "--bounded-belady-run-manifest",
            "belady/run-manifest.json",
            "--output",
            "comparison.json",
        ]
    )
    assert parsed_calibration_compare.trace is None
    assert parsed_calibration_compare.alpha_selection is None

    # Standard farthest-next-use Belady maximizes ordinary block hits, not its
    # own gap-free prefix metric.  Its ordinary-hit total is nevertheless a
    # valid ceiling because every continuous prefix hit is also an ordinary
    # hit.  Preserve the counterexample shape where candidate continuous hits
    # exceed Belady continuous hits but remain below Belady ordinary hits.
    ceiling_baseline = copy.deepcopy(baseline_evaluation)
    ceiling_candidate = copy.deepcopy(isolated_evaluation)
    ceiling_belady = copy.deepcopy(belady_evaluation)

    def set_ceiling_metrics(report, *, ordinary, continuous):
        overall = report["metrics"]["overall"]
        eligible = overall["eligible_prefix_tokens"]
        overall.update(
            ordinary_hit_tokens=ordinary,
            continuous_prefix_hit_tokens=continuous,
            ordinary_hit_rate=ordinary / eligible,
            continuous_prefix_hit_rate=continuous / eligible,
        )
        cost = report["metrics"]["cost"]
        avoided = continuous * cost["recompute_us_per_token"]
        loaded = continuous * cost["cpu_load_us_per_token"]
        cost["avoided_recompute_us"] = avoided
        cost["cpu_load_us"] = loaded
        cost["net_prefix_saved_us"] = (
            avoided
            - loaded
            - cost.get("decision_wall_us", cost["decision_cpu_us"])
        )

    set_ceiling_metrics(ceiling_baseline, ordinary=0, continuous=0)
    set_ceiling_metrics(ceiling_candidate, ordinary=2, continuous=2)
    set_ceiling_metrics(ceiling_belady, ordinary=3, continuous=1)
    ceiling_comparison = _compare_reconstructed_evaluations(
        baseline=ceiling_baseline,
        candidate=ceiling_candidate,
        bounded_belady=ceiling_belady,
        baseline_sha256=sha256_json(ceiling_baseline),
        candidate_sha256=sha256_json(ceiling_candidate),
        bounded_belady_sha256=sha256_json(ceiling_belady),
        identity_match=True,
        heldout_source_verified=False,
    )
    assert ceiling_comparison["gates"][
        "does_not_exceed_bounded_belady_ordinary_ceiling"
    ]
    assert ceiling_comparison["deltas"][
        "continuous_prefix_hit_tokens_below_belady_ordinary_ceiling"
    ] == 1
    assert ceiling_comparison["deltas"][
        "continuous_prefix_hit_tokens_below_belady_continuous"
    ] == -1

    calibration_gate_baseline = copy.deepcopy(ceiling_baseline)
    calibration_gate_candidate = copy.deepcopy(ceiling_candidate)
    calibration_gate_belady = copy.deepcopy(ceiling_belady)

    def set_calibration_gate_metrics(report, *, ordinary, continuous):
        overall = report["metrics"]["overall"]
        overall.update(
            eligible_prefix_tokens=400,
            ordinary_hit_tokens=ordinary,
            continuous_prefix_hit_tokens=continuous,
            ordinary_hit_rate=ordinary / 400,
            continuous_prefix_hit_rate=continuous / 400,
        )
        cost = report["metrics"]["cost"]
        cost["avoided_recompute_us"] = (
            continuous * cost["recompute_us_per_token"]
        )
        cost["cpu_load_us"] = continuous * cost["cpu_load_us_per_token"]
        cost["net_prefix_saved_us"] = (
            cost["avoided_recompute_us"]
            - cost["cpu_load_us"]
            - cost["decision_wall_us"]
        )

    set_calibration_gate_metrics(
        calibration_gate_baseline,
        ordinary=0,
        continuous=0,
    )
    set_calibration_gate_metrics(
        calibration_gate_candidate,
        ordinary=1,
        continuous=1,
    )
    set_calibration_gate_metrics(
        calibration_gate_belady,
        ordinary=2,
        continuous=1,
    )

    def set_total_wall_p95(report, value):
        timing = report["metrics"]["decision_timing"]
        count = timing["count"]
        timing.update(
            scope="decision_total_wall",
            sum_ns=value * count,
            mean_ns=float(value),
            p50_ns=float(value),
            p95_ns=float(value),
            p99_ns=float(value),
        )
        cost = report["metrics"]["cost"]
        cost["decision_wall_us"] = timing["sum_ns"] / 1_000.0
        cost["decision_timing_scope"] = timing["scope"]
        cost["net_prefix_saved_us"] = (
            cost["avoided_recompute_us"]
            - cost["cpu_load_us"]
            - cost["decision_wall_us"]
        )

    set_total_wall_p95(calibration_gate_baseline, 100)
    set_total_wall_p95(calibration_gate_candidate, 290)
    set_total_wall_p95(calibration_gate_belady, 100)
    gate_2_9x = _compare_reconstructed_evaluations(
        baseline=calibration_gate_baseline,
        candidate=calibration_gate_candidate,
        bounded_belady=calibration_gate_belady,
        baseline_sha256=sha256_json(calibration_gate_baseline),
        candidate_sha256=sha256_json(calibration_gate_candidate),
        bounded_belady_sha256=sha256_json(calibration_gate_belady),
        identity_match=True,
        heldout_source_verified=False,
    )
    assert gate_2_9x["gates"]["calibration_minimum_continuous_prefix_gain"]
    assert gate_2_9x["gates"]["candidate_total_wall_p95_within_lru_3x"]
    set_total_wall_p95(calibration_gate_candidate, 310)
    gate_3_1x = _compare_reconstructed_evaluations(
        baseline=calibration_gate_baseline,
        candidate=calibration_gate_candidate,
        bounded_belady=calibration_gate_belady,
        baseline_sha256=sha256_json(calibration_gate_baseline),
        candidate_sha256=sha256_json(calibration_gate_candidate),
        bounded_belady_sha256=sha256_json(calibration_gate_belady),
        identity_match=True,
        heldout_source_verified=False,
    )
    assert not gate_3_1x["gates"]["candidate_total_wall_p95_within_lru_3x"]
    assert not gate_3_1x["gates"]["native_ab_qualified"]

    alpha_decisions = {}
    alpha_evaluations = {}
    alpha_runs = {}
    for alpha, decision_cpu_ns in {1: 20, 2: 10, 3: 30}.items():
        alpha_policy = PrefixDensityPolicy(
            evaluation_cost,
            expected_model="tiny-model",
            alpha=alpha,
        )
        alpha_replay = replay_access_stream(
            prefix_rows,
            policy=alpha_policy,
            config=ReplayConfig(
                capacity_bytes=48,
                mode="logical_production_bounded",
            ),
        )
        alpha_rows = copy.deepcopy(list(alpha_replay.decision_rows))
        for row in alpha_rows:
            row.pop("timing_ns")
            row["decision_cpu_ns"] = decision_cpu_ns
        alpha_decisions[alpha] = alpha_rows
        alpha_evaluations[alpha], alpha_runs[alpha] = evaluation_for(
            SimpleNamespace(decision_rows=alpha_rows),
            policy_id="lhd-inspired-prefix-density.v3",
            oracle=False,
            alpha=alpha,
            policy_config_extra=dict(alpha_policy.policy_config),
        )
    with pytest.raises(ContractError, match="trace/tokenizer authority"):
        select_prefix_density_alpha(
            access_rows=prefix_rows,
            access_manifest=prefix_manifest,
            access_manifest_sha256=sha256_json(prefix_manifest),
            cost_profile=evaluation_cost,
            cost_profile_sha256=evaluation_cost_sha,
            cost_samples=evaluation_cost_samples,
            cost_samples_sha256=evaluation_cost_samples_sha,
            decision_rows_by_alpha=alpha_decisions,
            decision_trace_sha256_by_alpha={
                alpha: sha256_bytes(jsonl_bytes(decisions))
                for alpha, decisions in alpha_decisions.items()
            },
            run_manifests_by_alpha=alpha_runs,
            run_manifest_sha256_by_alpha={
                alpha: sha256_json(manifest)
                for alpha, manifest in alpha_runs.items()
            },
        )
    for alpha in (1, 2, 3):
        _assert_run_reproduces_from_sources(
            role="candidate",
            access_rows=prefix_rows,
            access_manifest=prefix_manifest,
            decision_rows=alpha_decisions[alpha],
            run_manifest=alpha_runs[alpha],
            cost_profile=evaluation_cost,
        )
    _validate_shared_alpha_authority(
        access_manifest=prefix_manifest,
        access_manifest_sha256=sha256_json(prefix_manifest),
        cost_profile_sha256=evaluation_cost_sha,
        run_manifests_by_alpha=alpha_runs,
    )
    alpha_selection = _select_reconstructed_prefix_density_alpha(
        evaluations_by_alpha=alpha_evaluations,
        evaluation_sha256_by_alpha={
            alpha: sha256_json(evaluation)
            for alpha, evaluation in alpha_evaluations.items()
        },
        run_manifests_by_alpha=alpha_runs,
        run_manifest_sha256_by_alpha={
            alpha: sha256_json(manifest)
            for alpha, manifest in alpha_runs.items()
        },
    )
    validate_policy_alpha_selection(alpha_selection)
    assert alpha_selection["selected_alpha"] == 2
    assert [row["alpha"] for row in alpha_selection["ranking"]] == [2, 1, 3]
    selected_alpha = int(alpha_selection["selected_alpha"])
    selected_run = alpha_runs[selected_alpha]
    heldout_candidate_run = copy.deepcopy(selected_run)
    heldout_candidate_run["trace_role"] = "heldout"
    _validate_heldout_preregistration(
        alpha_selection=alpha_selection,
        alpha_selection_sha256=sha256_json(alpha_selection),
        calibration_winner_run_manifest=selected_run,
        calibration_winner_run_manifest_sha256=sha256_json(selected_run),
        candidate_run_manifest=heldout_candidate_run,
    )
    wrong_alpha_candidate = copy.deepcopy(heldout_candidate_run)
    wrong_alpha_candidate["policy"]["config"]["alpha"] = 1
    with pytest.raises(ContractError, match="calibration-frozen winner"):
        _validate_heldout_preregistration(
            alpha_selection=alpha_selection,
            alpha_selection_sha256=sha256_json(alpha_selection),
            calibration_winner_run_manifest=selected_run,
            calibration_winner_run_manifest_sha256=sha256_json(selected_run),
            candidate_run_manifest=wrong_alpha_candidate,
        )
    forged_victim_rows = copy.deepcopy(alpha_decisions[selected_alpha])
    first_candidates = forged_victim_rows[0]["candidate_window_ids"]
    if len(first_candidates) > 1:
        forged_victim_rows[0]["selected_logical_ids"] = [
            first_candidates[-1]
        ]
        with pytest.raises(ContractError, match="decision semantics"):
            _assert_run_reproduces_from_sources(
                role="candidate",
                access_rows=prefix_rows,
                access_manifest=prefix_manifest,
                decision_rows=forged_victim_rows,
                run_manifest=selected_run,
                cost_profile=evaluation_cost,
            )
    dirty_alpha_evaluations = copy.deepcopy(alpha_evaluations)
    dirty_alpha_evaluations[1]["qualification"].update(
        repository_clean=False,
        logical_replay_candidate_eligible=False,
        native_candidate_eligible=False,
    )
    with pytest.raises(ContractError, match="unqualified"):
        _select_reconstructed_prefix_density_alpha(
            evaluations_by_alpha=dirty_alpha_evaluations,
            evaluation_sha256_by_alpha={
                alpha: sha256_json(evaluation)
                for alpha, evaluation in dirty_alpha_evaluations.items()
            },
            run_manifests_by_alpha=alpha_runs,
            run_manifest_sha256_by_alpha={
                alpha: sha256_json(manifest)
                for alpha, manifest in alpha_runs.items()
            },
        )

    first = rows[0]
    normalized_events = []
    physical_identity = {
        "run_id": "test-run",
        "git_commit": "test-commit",
        "git_dirty": False,
        "model_id": "tiny-model",
    }
    for group_index in first["expected_group_indices"]:
        for event, timestamp_ns in (
            ("external_gpu_load_prepared", 10 + group_index),
            ("external_gpu_load_completed", 20 + group_index),
        ):
            normalized_events.append(
                {
                    "event": event,
                    "timestamp_ns": timestamp_ns,
                    **physical_identity,
                    "request_id": first["request_id"],
                    "logical_content_id": first["logical_content_id"],
                    "group_index": group_index,
                    "source": "ssd_promotion",
                    "job_id": 7,
                    "flight_generation": 1,
                    "physical_key": f"native-{group_index}",
                }
            )
    reconciliation = reconcile_physical_sources(
        access_rows=rows,
        normalized_gpu_events=normalized_events,
    )
    assert reconciliation["summary"]["valid"] is True
    assert reconciliation["summary"]["completed_groups"] == 2
    assert (
        reconciliation["summary"][
            "longest_completed_external_prefix_tokens"
        ]
        == 2
    )
    forged_reconciliation = copy.deepcopy(reconciliation)
    forged_reconciliation["records"][0].update(
        prepared=False,
        completed=False,
        source=None,
        physical_key=None,
    )
    with pytest.raises(ContractError, match="lifecycle identity"):
        validate_physical_reconciliation(forged_reconciliation)
    forged_generation = copy.deepcopy(reconciliation)
    forged_generation["records"][0]["flight_generation"] = 0
    with pytest.raises(ContractError, match="flight_generation"):
        validate_physical_reconciliation(forged_generation)
    incomplete = reconcile_physical_sources(
        access_rows=rows,
        normalized_gpu_events=[
            event
            for event in normalized_events
            if event["event"] == "external_gpu_load_prepared"
        ],
    )
    assert incomplete["summary"]["valid"] is False
    assert incomplete["summary"]["completed_groups"] == 0
    incomplete_group = reconcile_physical_sources(
        access_rows=rows,
        normalized_gpu_events=[
            event
            for event in normalized_events
            if event["group_index"] == 0
        ],
    )
    assert incomplete_group["summary"]["valid"] is False
    assert incomplete_group["records"][0]["status"] == "incomplete_logical_group"
    with pytest.raises(ContractError, match="map to the frozen access"):
        reconcile_physical_sources(
            access_rows=rows,
            normalized_gpu_events=[
                {**normalized_events[0], "logical_content_id": "unknown"}
            ],
        )
    with pytest.raises(ContractError, match="clean git worktree"):
        reconcile_physical_sources(
            access_rows=rows,
            normalized_gpu_events=[
                {**event, "git_dirty": True}
                for event in normalized_events
            ],
        )
    with pytest.raises(SystemExit):
        build_policy_replay_parser().parse_args(
            [
                "reconcile",
                "--access",
                "access.jsonl",
                "--access-manifest",
                "access.manifest.json",
                "--events",
                "handwritten.jsonl",
                "--output",
                "report.json",
            ]
        )


def test_ghost_pace_digest_binds_pending_access_and_projection_responsibility(
    monkeypatch,
):
    context = EvictionContext(
        decision_seq=0,
        event_seq=7,
        required_free_bytes=64,
        capacity_bytes=128,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="digest-resident",
        candidates=(
            ResidentCandidate("lru-head", 64, 16, (0,), 1, 8),
            ResidentCandidate("victim", 64, 16, (0,), 6, 1),
        ),
        candidate_window_truncated=False,
    )
    pending_access = PolicyAccessEvent(
        7,
        100,
        "incoming",
        32,
        16,
        (0,),
        64,
    )

    first = GhostPACEPolicy()
    first.on_access(pending_access)
    first_decision = first.select_victims(context)
    different_access = GhostPACEPolicy()
    different_access.on_access(
        replace(pending_access, arrival_offset_us=101)
    )
    different_access_decision = different_access.select_victims(context)
    assert (
        first_decision.logical_content_ids
        == different_access_decision.logical_content_ids
    )
    assert (
        first._pending_projection == different_access._pending_projection
    )
    assert (
        first_decision.policy_state_digest
        != different_access_decision.policy_state_digest
    )

    import experiments.policy_replay.policies as replay_policies

    monkeypatch.setattr(
        replay_policies.GhostPACEPolicy,
        "_trusted_single_victim_proposals",
        lambda *_args, **_kwargs: PACEExpertProposals(
            ("victim",), ("victim",)
        ),
    )
    different_responsibility = GhostPACEPolicy()
    different_responsibility.on_access(pending_access)
    different_responsibility_decision = (
        different_responsibility.select_victims(context)
    )
    assert first._pending_access_event == (
        different_responsibility._pending_access_event
    )
    assert first._pending_projection is not None
    assert different_responsibility._pending_projection is not None
    assert (
        first._pending_projection.responsible_expert
        != different_responsibility._pending_projection.responsible_expert
    )
    assert (
        first_decision.policy_state_digest
        != different_responsibility_decision.policy_state_digest
    )


def test_ghost_pace_v12_real_proposals_causal_ghost_and_drift_transaction():
    proposal_rows = (
        PACEProposalCandidate("lru-head", 1, 10),
        PACEProposalCandidate("utility-victim", 1, 0),
    )
    proposals = build_expert_proposals(proposal_rows, required_size=1)
    assert proposals.recency == ("lru-head",)
    assert proposals.chain_anchor_recency == ("utility-victim",)

    learner = PressureAdaptiveExpertWeights()
    selector = PACEExpertSelector()
    selected_expert = selector.choose(
        proposals,
        pressure=1.0,
        compiled=learner.compiled_weights(1.0),
    )
    assert selected_expert == "chain_anchor_recency"
    assert proposals.responsible_expert(
        "utility-victim", selected_expert=selected_expert
    ) == "chain_anchor_recency"
    assert PACEExpertSelector.from_snapshot(selector.snapshot()).snapshot() == (
        selector.snapshot()
    )
    forged_selector = dict(selector.snapshot())
    forged_selector["disagreement_count"] += 1
    with pytest.raises(ValueError, match="counters"):
        PACEExpertSelector.from_snapshot(forged_selector)
    forged_selector = dict(selector.snapshot())
    forged_selector["initial_credit"] = "0.5"
    with pytest.raises(ValueError, match="initial credit"):
        PACEExpertSelector.from_snapshot(forged_selector)

    engine = PACEEvictionEngine()
    candidates = [
        (
            "lru-head",
            {
                "last_access_step": 0,
                "logical_content_id": "lru-head",
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 10,
            },
        ),
        (
            "utility-victim",
            {
                "last_access_step": 63,
                "logical_content_id": "utility-victim",
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": 0,
            },
        ),
    ]
    assert engine.select_victims(
        candidates,
        1,
        Tier.CPU,
        current_step=64,
        pressure=1.0,
    ) == ["utility-victim"]
    assert engine.ghosts.evicted_registry == {}
    assert engine.record_eviction("utility-victim", observation_step=64)
    engine.finalize_eviction_decision(
        selected=["utility-victim"], applied=["utility-victim"]
    )
    assert engine.ghosts.evicted_registry["utility-victim"][
        "selected_expert"
    ] == "chain_anchor_recency"
    before_true = engine.learner.weights(1.0)
    assert engine.on_access(
        "utility-victim",
        {
            "prefix_break_recall": PACE_PREFIX_BREAK_TRUE,
            "pace_chain_generation": 1,
        },
        current_step=65,
    )
    engine.finish_feedback_chain(
        1,
        commit_allowed=True,
        current_pressure=1.0,
    )
    assert engine.learner.weights(1.0)["chain_anchor_recency"] < before_true[
        "chain_anchor_recency"
    ]

    consensus = PACEEvictionEngine()
    assert consensus.select_victims(
        [candidates[0]],
        1,
        Tier.CPU,
        current_step=64,
        pressure=1.0,
    ) == ["lru-head"]
    assert consensus.record_eviction("lru-head", observation_step=64)
    assert consensus.finalize_eviction_decision(
        selected=["lru-head"], applied=["lru-head"]
    ) == {"ghosts": 0, "shadows": 0}
    assert consensus.ghosts.evicted_registry == {}

    false_only = PACEEvictionEngine()
    assert false_only.select_victims(
        candidates,
        1,
        Tier.CPU,
        current_step=64,
        pressure=1.0,
    ) == ["utility-victim"]
    assert false_only.record_eviction("utility-victim", observation_step=64)
    false_only.finalize_eviction_decision(
        selected=["utility-victim"], applied=["utility-victim"]
    )
    assert false_only.on_access(
        "utility-victim",
        {
            "prefix_break_recall": PACE_PREFIX_BREAK_FALSE,
            "pace_chain_generation": 1,
        },
        current_step=65,
    )
    updates_before_false = false_only.learner.update_count
    assert false_only.finish_feedback_chain(
        1,
        commit_allowed=True,
        current_pressure=1.0,
    ) == ()
    assert false_only.learner.update_count == updates_before_false

    drifting = PACEEvictionEngine()
    drifting.observe_pressure(0.0)
    assert drifting.learner.update(
        {"recency": 1.0},
        pressure=0.0,
    )
    altered = drifting.learner.snapshot()
    slow_before_reset = altered["slow"]["low"]
    assert altered["fast"]["low"] != altered["priors"]["low"]
    drifting.observe_pressure(1.0)
    drifting.observe_pressure(0.0)
    reset_count = drifting.learner.fast_reset_count
    drifting.finish_feedback_chain(
        10,
        commit_allowed=False,
        current_pressure=0.0,
    )
    assert drifting.learner.fast_reset_count == reset_count
    drifting.finish_feedback_chain(
        11,
        commit_allowed=True,
        current_pressure=0.0,
    )
    reset = drifting.learner.snapshot()
    assert reset["fast"]["low"] == reset["priors"]["low"]
    assert reset["slow"]["low"] == slow_before_reset
    assert drifting.learner.fast_reset_count == reset_count + 1
    drifting.finish_feedback_chain(
        12,
        commit_allowed=True,
        current_pressure=0.0,
    )
    assert drifting.learner.fast_reset_count == reset_count + 1


def test_ghost_pace_v12_keeps_legacy_compile_read_only_and_updates_identity():
    assert PACE_SCORING_CONTRACT.endswith(".v12")
    assert PACE_COMPILED_STATE_CONTRACT.endswith(".v8")
    assert PACE_LEGACY_COMPILED_STATE_CONTRACT.endswith(".v7")
    priors = PressureAdaptiveExpertWeights().snapshot()["priors"]
    assert priors == {"low": [0.5, 0.5], "high": [0.5, 0.5]}
    assert compile_candidate_protection(
        access_count=1,
        reuse_count=0,
        token_start=0,
        token_count=16,
    ).snapshot()["contract"] == (
        "pace.compiled-two-expert-pressure-bank-candidate-tier.v3"
    )
    token_starts = (0, 256, 1408, 4096)
    frontier_tiers = [
        compile_candidate_protection(
            access_count=1,
            reuse_count=0,
            token_start=token_start,
            token_count=16,
        ).frontier_tier
        for token_start in token_starts
    ]
    assert frontier_tiers == [10, 5, 3, 1]
    assert frontier_tiers == sorted(frontier_tiers, reverse=True)
    assert frontier_tiers[2] > 0

    with pytest.raises(ValueError, match="compiled protection identity"):
        PACEProtection.from_snapshot(
            {
                "contract": "pace.compiled-pressure-bank-candidate-tier.v1",
                "reuse_tier": 0,
                "frontier_tier": 0,
            }
        )
    old_engine_snapshot = PACEEvictionEngine().snapshot(1.0)
    old_engine_snapshot["compiled_state_contract"] = (
        "pace.compiled-pressure-bank-candidate-tier.v1"
    )
    with pytest.raises(ValueError, match="snapshot identity"):
        PACEEvictionEngine.from_snapshot(old_engine_snapshot)
    v11_coverage_snapshot = PACEEvictionEngine().snapshot(1.0)
    v11_coverage = v11_coverage_snapshot["chain_anchor_recency"]
    v11_coverage["snapshot_version"] = 5
    v11_coverage["contract"] = (
        "pace.transactional-marginal-prefix-coverage.v5"
    )
    v11_coverage.pop("value_mode")
    v11_coverage.pop("anchor_horizon")
    v11_coverage["half_life_unit"] = "request_chain_generations"
    v11_coverage["half_life_generations"] = 64
    with pytest.raises(ValueError, match="chain anchor recency"):
        PACEEvictionEngine.from_snapshot(v11_coverage_snapshot)


def test_ghost_pace_v12_production_and_replay_share_chain_anchor_recency():
    replay_policy = GhostPACEPolicy(diagnostic=True)
    events = [
        PolicyAccessEvent(
            0, 0, "older-tail", 4096, 16, (0,), 64, chain_generation=1
        ),
        PolicyAccessEvent(
            4096, 4096, "frontier-1408", 1408, 16, (0,), 64,
            chain_generation=2,
        ),
        *[
            PolicyAccessEvent(
                generation * 4096,
                generation * 4096,
                "frontier-1408",
                1408,
                16,
                (0,),
                64,
                chain_generation=generation,
            )
            for generation in range(3, 10)
        ],
    ]
    for event in events:
        replay_policy.on_access(event)
        replay_policy.on_feedback(
            ReplayFeedback(
                event.event_seq,
                "miss_insert" if event.chain_generation <= 2 else "hit",
                True,
                (event.logical_content_id,),
                access_role=(
                    PACE_ACCESS_UNKNOWN
                    if event.event_seq <= 1
                    else PACE_ACCESS_PREFIX_HIT
                ),
            )
        )
        assert event.chain_generation is not None
        replay_policy.finish_chain(
            event.chain_generation,
            event_seq=event.event_seq,
            commit_allowed=True,
        )

    context = EvictionContext(
        decision_seq=0,
        event_seq=10 * 4096,
        required_free_bytes=64,
        capacity_bytes=128,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="pace-v4-frontier",
        candidates=(
            ResidentCandidate("older-tail", 64, 16, (0,), 0, 1),
            ResidentCandidate("frontier-1408", 64, 16, (0,), 8, 8),
        ),
        candidate_window_truncated=False,
        pressure_snapshot=PressureSnapshot(
            cpu_pressure=1.0,
            ssd_pressure=None,
            pending_ssd_jobs=None,
            pending_ssd_read_jobs=None,
            pending_ssd_write_jobs=None,
            pending_ssd_write_bytes=None,
            max_pending_ssd_write_jobs=None,
            max_pending_ssd_write_bytes=None,
            resident_bytes=128,
            capacity_bytes=128,
            source="logical_resident_bytes_over_capacity_bytes",
            scope="decision_pre_insert_logical_resident",
        ),
    )
    replay_decision = replay_policy.select_victims(context)
    assert replay_decision.logical_content_ids == ("older-tail",)
    assert "v12" in replay_decision.reason
    assert replay_policy.policy_id == PACE_POLICY_ID
    assert replay_decision.policy_state_digest is not None

    pressure = pace_effective_pressure(
        1.0,
        replay_policy._recent_miss_pressure,
    )
    production = PACEEvictionEngine()
    for generation, content_id, token_start, role, step in (
        (1, "older-tail", 4096, PACE_ACCESS_UNKNOWN, 0),
        (2, "frontier-1408", 1408, PACE_ACCESS_PREFIX_HIT, 4096),
    ):
        production.stage_access_role(
            content_id,
            token_start=token_start,
            access_role=role,
            observation_step=step,
            chain_generation=generation,
        )
        production.finish_feedback_chain(
            generation,
            commit_allowed=True,
            current_pressure=pressure,
        )
    for generation, step in enumerate(
        range(3 * 4096, 10 * 4096, 4096), start=3
    ):
        production.stage_access_role(
            "frontier-1408",
            token_start=1408,
            access_role=PACE_ACCESS_PREFIX_HIT,
            observation_step=step,
            chain_generation=generation,
        )
        production.finish_feedback_chain(
            generation,
            commit_allowed=True,
            current_pressure=pressure,
        )
    production_candidates = [
        (
            content_id,
            {
                "last_access_step": last_access_step,
                "logical_content_id": content_id,
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": production.chain_anchor_recency_clock(
                    content_id, current_step=10 * 4096
                ),
            },
        )
        for content_id, last_access_step in (
            ("older-tail", 0),
            ("frontier-1408", 8),
        )
    ]
    production_victims = production.select_victims(
        production_candidates,
        1,
        Tier.CPU,
        current_step=10 * 4096,
        pressure=pressure,
    )
    assert production_victims == list(replay_decision.logical_content_ids)
    assert production.scoring_contract == PACE_SCORING_CONTRACT
    production_digest = sha256_json(production.snapshot(pressure))
    assert len(production_digest) == 64
    production_table = production.diagnostic_candidate_table(
        production_candidates,
        production_victims,
        current_step=10 * 4096,
        pressure=pressure,
    )
    assert [row["key"] for row in production_table] == [
        row["logical_content_id"] for row in replay_decision.candidate_table
    ]
    assert [row["expert_ranks"] for row in production_table] == [
        row["expert_ranks"] for row in replay_decision.candidate_table
    ]
    for production_row, replay_row in zip(
        production_table,
        replay_decision.candidate_table,
        strict=True,
    ):
        assert {
            name: value
            for name, value in production_row.items()
            if name != "key"
        } == {
            name: value
            for name, value in replay_row.items()
            if name != "logical_content_id"
        }

    assert production.chain_anchor_recency_clock(
        "older-tail", current_step=10 * 4096
    ) < production.chain_anchor_recency_clock(
        "frontier-1408", current_step=10 * 4096
    )


def test_ghost_pace_v12_removes_v6_frontier_history_and_caps_utility():
    policy = GhostPACEPolicy(max_history=1)
    for event in (
        PolicyAccessEvent(
            0, 0, "truncated", 0, 16, (0,), 64, chain_generation=1
        ),
        PolicyAccessEvent(
            1, 1, "survivor", 1408, 16, (0,), 64, chain_generation=2
        ),
    ):
        policy.on_access(event)
        policy.on_feedback(
            ReplayFeedback(
                event.event_seq,
                "hit",
                True,
                (event.logical_content_id,),
                access_role=PACE_ACCESS_PREFIX_HIT,
            )
        )
        assert event.chain_generation is not None
        policy.finish_chain(
            event.chain_generation,
            event_seq=event.event_seq,
            commit_allowed=True,
        )

    assert not hasattr(policy, "_history")
    coverage = policy._chain_anchor_recency.snapshot()
    assert coverage["entry_count"] == 1
    assert coverage["capacity_evictions"] == 1
    assert policy._chain_anchor_recency.recency_clock(
        "truncated", step=2
    ) == 0
    assert policy._chain_anchor_recency.recency_clock(
        "survivor", step=2
    ) > 0


def test_historical_ghost_pace_identities_are_not_source_reconstructible():
    for policy_id in (
        "ghost-pace.v1",
        "ghost-pace.v2",
        "ghost-pace.v3",
        "ghost-pace.v4",
        "ghost-pace.v5",
        "ghost-pace.v6",
        "ghost-pace.v7",
        "ghost-pace.v8",
        "ghost-pace.v9",
        "ghost-pace.v10",
        "ghost-pace.v11",
    ):
        with pytest.raises(
            ReplayError,
            match="historical read-only and cannot be constructed",
        ):
            create_policy(policy_id)
        with pytest.raises(
            ContractError,
            match="historical read-only and cannot be reconstructed from sources",
        ):
            _assert_run_reproduces_from_sources(
                role="candidate",
                access_rows=(),
                access_manifest={},
                decision_rows=(),
                run_manifest={"policy": {"policy_id": policy_id}},
                cost_profile={},
            )

    assert create_policy("ghost-pace").policy_id == PACE_POLICY_ID
    assert create_policy("pace").policy_id == PACE_POLICY_ID
    assert create_policy("ghost-pace.v12").policy_id == PACE_POLICY_ID
    with pytest.raises(ReplayError, match="does not accept a cost profile"):
        create_policy("ghost-pace.v12", cost_profile={"forged": True})


def test_prefix_break_tracker_is_bounded_three_state_and_request_id_free():
    assert pace_prefix_break_feedback_scale(PACE_PREFIX_BREAK_TRUE) == 1.0
    assert pace_prefix_break_feedback_scale(PACE_PREFIX_BREAK_FALSE) == 0.25
    assert pace_prefix_break_feedback_scale(PACE_PREFIX_BREAK_UNKNOWN) is None
    with pytest.raises(ValueError, match="class is invalid"):
        pace_prefix_break_feedback_scale("forged")
    default_tracker = PrefixBreakOutcomeTracker()
    assert default_tracker.max_descriptors == 4096
    assert default_tracker.max_outcomes == 4096
    assert default_tracker.snapshot()["next_generation"] == 1
    assert default_tracker.snapshot()["next_outcome_sequence"] == 1
    with pytest.raises(ValueError, match="caps must be in"):
        PrefixBreakOutcomeTracker(max_descriptors=True)
    with pytest.raises(ValueError, match="caps must be in"):
        PrefixBreakOutcomeTracker(max_descriptors=4097)
    with pytest.raises(ValueError, match="caps must be in"):
        PrefixBreakOutcomeTracker(max_outcomes=4097)

    tracker = PrefixBreakOutcomeTracker(max_descriptors=4, max_outcomes=4)
    generation = tracker.start("request-a")
    closed, outcome = tracker.observe_group_result(
        "request-a",
        "token-0",
        generation=generation,
        logical_position=0,
        group_index=0,
        expected_groups=2,
        missed=True,
    )
    assert (closed, outcome) == (False, PACE_PREFIX_BREAK_UNKNOWN)
    assert tracker.snapshot()["outcome_count"] == 0
    closed, outcome = tracker.observe_group_result(
        "request-a",
        "token-0",
        generation=generation,
        logical_position=0,
        group_index=1,
        expected_groups=2,
        missed=False,
    )
    assert (closed, outcome) == (True, PACE_PREFIX_BREAK_TRUE)
    assert tracker.consume_outcome(
        "request-a", "token-0", generation=generation
    ) == (
        PACE_PREFIX_BREAK_TRUE
    )
    closed, outcome = tracker.observe_group_result(
        "request-a",
        "token-1",
        generation=generation,
        logical_position=1,
        group_index=0,
        expected_groups=1,
        missed=True,
    )
    assert (closed, outcome) == (True, PACE_PREFIX_BREAK_FALSE)
    assert tracker.consume_outcome(
        "request-a", "token-1", generation=generation
    ) == (
        PACE_PREFIX_BREAK_FALSE
    )
    assert tracker.observe_group_result(
        "request-a",
        "token-2",
        generation=generation,
        logical_position=2,
        group_index=0,
        expected_groups=1,
        missed=False,
    ) == (True, PACE_PREFIX_BREAK_UNKNOWN)
    scatter_result = tracker.consume_result(
        "request-a", "token-2", generation=generation
    )
    assert scatter_result.prefix_break_recall == PACE_PREFIX_BREAK_UNKNOWN
    assert scatter_result.access_role == PACE_ACCESS_SCATTER_HIT
    finish = tracker.finish("request-a", generation=generation)
    assert finish.commit is True
    assert finish.abort_reason is None
    assert finish.observed_results == 3

    hit_only = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    hit_generation = hit_only.start("hit")
    assert hit_only.observe_group_result(
        "hit",
        "head",
        generation=hit_generation,
        logical_position=0,
        group_index=0,
        expected_groups=1,
        missed=False,
    ) == (True, PACE_PREFIX_BREAK_UNKNOWN)
    assert hit_only.snapshot()["outcome_count"] == 1
    hit_result = hit_only.consume_result(
        "hit", "head", generation=hit_generation
    )
    assert hit_result.access_role == PACE_ACCESS_PREFIX_HIT
    assert hit_result.prefix_break_recall == PACE_PREFIX_BREAK_UNKNOWN
    assert hit_only.finish("hit", generation=hit_generation).commit is True

    out_of_order = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    out_of_order_generation = out_of_order.start("out-of-order")
    assert out_of_order.observe_group_result(
        "out-of-order",
        "body",
        generation=out_of_order_generation,
        logical_position=1,
        group_index=0,
        expected_groups=1,
        missed=True,
    ) == (True, PACE_PREFIX_BREAK_UNKNOWN)
    assert out_of_order.consume_outcome(
        "out-of-order", "body", generation=out_of_order_generation
    ) == (
        PACE_PREFIX_BREAK_UNKNOWN
    )

    incomplete = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    incomplete_generation = incomplete.start("incomplete")
    assert incomplete.observe_group_result(
        "incomplete",
        "head",
        generation=incomplete_generation,
        logical_position=0,
        group_index=0,
        expected_groups=2,
        missed=True,
    )[0] is False
    incomplete_finish = incomplete.finish(
        "incomplete", generation=incomplete_generation
    )
    assert incomplete_finish.commit is False
    assert incomplete_finish.abort_reason == "incomplete"
    assert incomplete.snapshot()["incomplete_finishes"] == 1
    assert incomplete.observe_group_result(
        "incomplete",
        "head",
        generation=incomplete_generation,
        logical_position=0,
        group_index=1,
        expected_groups=2,
        missed=True,
    ) == (False, PACE_PREFIX_BREAK_UNKNOWN)

    capped = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    capped_generations = {
        request_id: capped.start(request_id)
        for request_id in ("a", "b", "c")
    }
    assert capped.snapshot()["descriptor_count"] == 2
    assert capped.snapshot()["descriptor_evictions"] == 1
    assert capped.observe_group_result(
        "a",
        "late-token-0",
        generation=capped_generations["a"],
        logical_position=0,
        group_index=0,
        expected_groups=1,
        missed=True,
    ) == (False, PACE_PREFIX_BREAK_UNKNOWN)

    first = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    second = PrefixBreakOutcomeTracker(max_descriptors=2, max_outcomes=2)
    for current, request_id in ((first, "scenario-a"), (second, "scenario-z")):
        current_generation = current.start(request_id)
        current.observe_group_result(
            request_id,
            "same-content",
            generation=current_generation,
            logical_position=0,
            group_index=0,
            expected_groups=1,
            missed=True,
        )
    assert first.snapshot() == second.snapshot()

    different_content = PrefixBreakOutcomeTracker(
        max_descriptors=2, max_outcomes=2
    )
    different_generation = different_content.start("scenario-a")
    different_content.observe_group_result(
        "scenario-a",
        "different-content",
        generation=different_generation,
        logical_position=0,
        group_index=0,
        expected_groups=1,
        missed=True,
    )
    assert first.snapshot()["outcome_fingerprint"] != (
        different_content.snapshot()["outcome_fingerprint"]
    )


def test_ghost_pace_v12_chain_anchor_recency_is_causal_bounded_and_decayed():
    tracker = PACEChainAnchorRecencyTracker()
    keys = ("head", "one", "two", "three", "tail")
    for index, key in enumerate(keys):
        assert tracker.stage(
            1,
            key,
            token_start=index * 16,
            access_role=PACE_ACCESS_PREFIX_HIT,
        )
        assert tracker.recency_clock(key, step=index) == 0
    assert tracker.finish(1, commit_allowed=True, step=5) == 5
    assert all(tracker.recency_clock(key, step=5) == 1 for key in keys)
    snapshot = tracker.snapshot()
    assert snapshot["anchor_horizon"] == 4
    assert snapshot["value_mode"] == (
        "max_completed_self_or_upstream_finish_generation"
    )
    assert snapshot["committed_anchor_links"] == 10
    assert snapshot["prefix_hit_observations"] == 5

    assert tracker.stage(
        2,
        "unrelated",
        token_start=0,
        access_role=PACE_ACCESS_UNKNOWN,
    )
    assert tracker.finish(2, commit_allowed=True, step=6) == 1
    assert tracker.recency_clock("tail", step=6) == 1
    assert tracker.stage(
        3,
        "head",
        token_start=0,
        access_role=PACE_ACCESS_SCATTER_HIT,
    )
    assert tracker.recency_clock("tail", step=7) == 1
    assert tracker.finish(3, commit_allowed=True, step=7) == 1
    assert tracker.recency_clock("tail", step=7) == 3

    assert tracker.stage(
        4,
        "miss",
        token_start=0,
        access_role=PACE_ACCESS_UNKNOWN,
    )
    assert tracker.stage(
        4,
        "scatter",
        token_start=16,
        access_role=PACE_ACCESS_SCATTER_HIT,
    )
    assert tracker.finish(4, commit_allowed=True, step=8) == 2
    assert tracker.recency_clock("miss", step=8) == 4
    assert tracker.recency_clock("scatter", step=8) == 4

    transactional = PACEChainAnchorRecencyTracker(max_entries=2)
    assert transactional.stage(
        1,
        "rolled-back",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
    )
    assert transactional.recency_clock("rolled-back", step=1) == 0
    assert transactional.finish(1, commit_allowed=False, step=1) == 0
    assert transactional.recency_clock("rolled-back", step=1) == 0
    for index, key in enumerate(("evicted", "kept-a", "kept-b")):
        assert transactional.stage(
            2,
            key,
            token_start=index * 16,
            access_role=PACE_ACCESS_UNKNOWN,
        )
    assert transactional.finish(2, commit_allowed=True, step=2) == 3
    assert transactional.recency_clock("evicted", step=2) == 0
    assert transactional.recency_clock("kept-b", step=2) == 2
    assert transactional.snapshot()["capacity_evictions"] == 1
    assert transactional.stage(
        12,
        "not-visible",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
    )
    assert transactional.recency_clock("not-visible", step=3) == 0
    assert transactional.snapshot()["generation_clock"] == 2
    assert transactional.finish(12, commit_allowed=False, step=3) == 0
    assert transactional.snapshot()["generation_clock"] == 12
    assert transactional.finish(12, commit_allowed=False, step=4) == 0
    assert transactional.finish(10, commit_allowed=False, step=5) == 0
    transaction_snapshot = transactional.snapshot()
    assert transaction_snapshot["generation_clock"] == 12
    assert transaction_snapshot["aborted_chains"] == 2
    assert transaction_snapshot["committed_chains"] == 1
    assert transaction_snapshot["pending_chain_count"] == 0

    out_of_order = PACEChainAnchorRecencyTracker()
    assert out_of_order.stage(
        10, "started-first", token_start=0, access_role=PACE_ACCESS_UNKNOWN
    )
    assert out_of_order.stage(
        20, "finished-first", token_start=0, access_role=PACE_ACCESS_UNKNOWN
    )
    assert out_of_order.finish(20, commit_allowed=True, step=1) == 1
    assert out_of_order.finish(10, commit_allowed=True, step=2) == 1
    assert out_of_order.snapshot()["generation_clock"] == 20
    assert out_of_order.recency_clock("started-first", step=2) == 20

    proposals = build_single_victim_expert_proposals(
        (("lru", 12, 1), ("scatter", 2, 1), ("prefix", 14, 1)),
        required_size=1,
    )
    assert proposals.recency == ("lru",)
    assert proposals.chain_anchor_recency == ("scatter",)
    selector = PACEExpertSelector()
    learner = PressureAdaptiveExpertWeights()
    assert selector.choose(
        proposals,
        pressure=0.0,
        compiled=learner.compiled_weights(0.0),
    ) == "recency"
    assert selector.choose(
        proposals,
        pressure=1.0,
        compiled=learner.compiled_weights(1.0),
    ) == "chain_anchor_recency"


def test_ghost_pace_v12_two_sided_chain_loss_is_relative_and_equal_loss_is_neutral():
    ledger = PACEChainCreditLedger(max_chains=4)
    for expert in PACE_EXPERTS:
        ledger.stage_loss(
            1,
            expert=expert,
            feedback_scale=1.0,
            pressure=1.0,
            eviction_episode_generation=1,
            source="actual_ghost" if expert == "chain_anchor_recency" else "resident_shadow",
        )
    assert ledger.finish(
        1,
        commit_allowed=True,
        current_episode_generation=1,
        current_regime="high",
    ) == ()

    ledger.stage_loss(
        2,
        expert="recency",
        feedback_scale=1.0,
        pressure=1.0,
        eviction_episode_generation=1,
        source="resident_shadow",
    )
    (commit,) = ledger.finish(
        2,
        commit_allowed=True,
        current_episode_generation=1,
        current_regime="high",
    )
    assert commit.losses == (1.0, 0.0)


def test_ghost_pace_v12_terminal_close_publishes_actual_ghost_and_resident_shadow():
    def row(key, tier):
        return (
            key,
            {
                "logical_content_id": key,
                "group_index": 0,
                "expected_kv_groups": 1,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": tier,
            },
        )

    engine = PACEEvictionEngine()
    candidates = [row("lru-hot", 15), row("frequency-cold", 0)]
    assert engine.select_victims(
        candidates, 1, Tier.CPU, current_step=10, pressure=1.0
    ) == ["frequency-cold"]
    assert engine.record_eviction("frequency-cold", observation_step=10)
    assert not engine.ghosts.evicted_registry
    assert not engine.shadows.resident_registry
    assert engine.finalize_eviction_decision(
        selected=["frequency-cold"], applied=["frequency-cold"]
    ) == {"ghosts": 1, "shadows": 1}
    assert engine.ghosts.evicted_registry["frequency-cold"][
        "selected_expert"
    ] == "chain_anchor_recency"
    assert engine.shadows.resident_registry["lru-hot"]["expert"] == "recency"

    before = engine.learner.snapshot()
    assert engine.stage_access_role(
        "lru-hot",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
        observation_step=11,
        chain_generation=1,
    )
    assert engine.on_access(
        "frequency-cold",
        {
            "prefix_break_recall": PACE_PREFIX_BREAK_TRUE,
            "pace_chain_generation": 1,
        },
        current_step=11,
    )
    assert engine.finish_feedback_chain(
        1, commit_allowed=True, current_pressure=1.0
    ) == ()
    assert engine.learner.snapshot() == before

    shadow_only = PACEEvictionEngine()
    assert shadow_only.select_victims(
        candidates, 1, Tier.CPU, current_step=20, pressure=1.0
    ) == ["frequency-cold"]
    assert shadow_only.record_eviction("frequency-cold", observation_step=20)
    shadow_only.finalize_eviction_decision(
        selected=["frequency-cold"], applied=["frequency-cold"]
    )
    weights_before = shadow_only.learner.weights(1.0)
    assert shadow_only.stage_access_role(
        "lru-hot",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
        observation_step=21,
        chain_generation=2,
    )
    assert shadow_only.finish_feedback_chain(
        2, commit_allowed=True, current_pressure=1.0
    )
    assert shadow_only.learner.weights(1.0)["recency"] < weights_before[
        "recency"
    ]


def test_ghost_pace_v12_replay_closes_bilateral_feedback_transactionally():
    policy = GhostPACEPolicy()
    assert policy._chain_anchor_recency.stage(
        1,
        "lru-hot",
        token_start=0,
        access_role=PACE_ACCESS_PREFIX_HIT,
    )
    assert policy._chain_anchor_recency.finish(
        1, commit_allowed=True, step=1
    ) == 1
    candidates = (
        ResidentCandidate("lru-hot", 64, 16, (0,), 0, 1),
        ResidentCandidate("frequency-cold", 64, 16, (0,), 0, 1),
    )
    context = EvictionContext(
        decision_seq=0,
        event_seq=10,
        required_free_bytes=64,
        capacity_bytes=128,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="bilateral-window",
        candidates=candidates,
        candidate_window_truncated=False,
        pressure_snapshot=PressureSnapshot(
            cpu_pressure=1.0,
            ssd_pressure=None,
            pending_ssd_jobs=None,
            pending_ssd_read_jobs=None,
            pending_ssd_write_jobs=None,
            pending_ssd_write_bytes=None,
            max_pending_ssd_write_jobs=None,
            max_pending_ssd_write_bytes=None,
            resident_bytes=128,
            capacity_bytes=128,
            source="test_observed_pressure",
            scope="decision_pre_insert_logical_resident",
        ),
    )
    decision = policy.select_victims(context)
    assert decision.logical_content_ids == ("frequency-cold",)
    policy.on_feedback(
        ReplayFeedback(
            10,
            "evict",
            True,
            decision.logical_content_ids,
        )
    )
    assert "frequency-cold" in policy._ghosts.evicted_registry
    assert "lru-hot" in policy._shadows.resident_registry

    learner_before = policy._learner.snapshot()
    for content_id in ("lru-hot", "frequency-cold"):
        policy.on_access(
            PolicyAccessEvent(
                11,
                11,
                content_id,
                0,
                16,
                (0,),
                64,
                chain_generation=2,
            )
        )
        policy.on_feedback(
            ReplayFeedback(
                11,
                "hit",
                True,
                (content_id,),
                prefix_break_recall=PACE_PREFIX_BREAK_TRUE,
                access_role=PACE_ACCESS_PREFIX_HIT,
            )
        )
    policy.finish_chain(2, event_seq=11, commit_allowed=True)
    assert policy._learner.snapshot() == learner_before
    assert not policy._ghosts.evicted_registry
    assert not policy._shadows.resident_registry


def test_ghost_pace_v12_terminal_failures_and_multigroup_geometry_fail_closed():
    def group_row(content, group, tier=0):
        return (
            f"{content}-{group}",
            {
                "logical_content_id": content,
                "group_index": group,
                "expected_kv_groups": 2,
                "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                "pace_compiled_only": True,
                "pace_chain_anchor_recency_clock": tier,
            },
        )

    candidates = [
        group_row("a", 0, 15),
        group_row("b", 0, 0),
        group_row("a", 1, 15),
        group_row("b", 1, 0),
    ]
    exact = PACEEvictionEngine()
    selected = exact.select_victims(
        candidates, 2, Tier.CPU, current_step=1, pressure=1.0
    )
    assert selected == ["b-0", "b-1"]
    assert all(exact.record_eviction(key, observation_step=1) for key in selected)
    assert exact.finalize_eviction_decision(
        selected=selected, applied=selected[:1]
    ) == {"ghosts": 0, "shadows": 0}
    assert not exact.ghosts.evicted_registry
    assert not exact.shadows.resident_registry

    impossible = PACEEvictionEngine()
    with pytest.raises(ValueError, match="complete logical groups"):
        impossible.select_victims(
            candidates, 1, Tier.CPU, current_step=1, pressure=1.0
        )

    shadows = PACEResidentShadowTracker(max_registry=1)
    shadows.record("old", expert="recency", pressure=1.0, observation_step=1, episode_generation=1)
    shadows.record("new", expert="chain_anchor_recency", pressure=1.0, observation_step=2, episode_generation=1)
    assert "old" not in shadows.resident_registry
    assert shadows.censor("new", reason="actual_eviction")
    assert shadows.snapshot()["censored"]["overflow"] == 1
    assert shadows.snapshot()["censored"]["actual_eviction"] == 1


def test_ghost_pace_v12_causal_microtrace_uses_utility_only_under_pressure():
    def trained_policy(*, high_pressure: bool) -> GhostPACEPolicy:
        policy = GhostPACEPolicy()
        for generation, content_id, role in (
            (1, "scatter", PACE_ACCESS_SCATTER_HIT),
            (2, "prefix", PACE_ACCESS_PREFIX_HIT),
            (3, "lru", PACE_ACCESS_PREFIX_HIT),
        ):
            event_seq = generation * 4096
            policy.on_access(
                PolicyAccessEvent(
                    event_seq,
                    event_seq,
                    content_id,
                    0,
                    16,
                    (0,),
                    64,
                    chain_generation=generation,
                )
            )
            policy.on_feedback(
                ReplayFeedback(
                    event_seq,
                    "hit",
                    True,
                    (content_id,),
                    prefix_break_recall=PACE_PREFIX_BREAK_UNKNOWN,
                    access_role=role,
                )
            )
            policy.finish_chain(
                generation,
                event_seq=event_seq,
                commit_allowed=True,
            )
        for generation in range(4, 22):
            event_seq = generation * 4096
            content_id = f"pressure-{generation}"
            policy.on_access(
                PolicyAccessEvent(
                    event_seq,
                    event_seq,
                    content_id,
                    0,
                    16,
                    (0,),
                    64,
                    chain_generation=generation,
                )
            )
            policy.on_feedback(
                ReplayFeedback(
                    event_seq,
                    "miss_insert" if high_pressure else "hit",
                    True,
                    (content_id,),
                    prefix_break_recall=PACE_PREFIX_BREAK_UNKNOWN,
                    access_role=PACE_ACCESS_UNKNOWN,
                )
            )
            policy.finish_chain(
                generation,
                event_seq=event_seq,
                commit_allowed=True,
            )
        return policy

    candidates = (
        ResidentCandidate("lru", 64, 16, (0,), 0, 1),
        ResidentCandidate("scatter", 64, 16, (0,), 0, 1),
        ResidentCandidate("prefix", 64, 16, (0,), 0, 1),
    )

    def context(cpu_pressure: float) -> EvictionContext:
        return EvictionContext(
            decision_seq=0,
            event_seq=22 * 4096,
            required_free_bytes=64,
            capacity_bytes=192,
            replay_mode=PRODUCTION_BOUNDED,
            resident_set_hash="same-current-window",
            candidates=candidates,
            candidate_window_truncated=False,
            pressure_snapshot=PressureSnapshot(
                cpu_pressure=cpu_pressure,
                ssd_pressure=None,
                pending_ssd_jobs=None,
                pending_ssd_read_jobs=None,
                pending_ssd_write_jobs=None,
                pending_ssd_write_bytes=None,
                max_pending_ssd_write_jobs=None,
                max_pending_ssd_write_bytes=None,
                resident_bytes=192,
                capacity_bytes=192,
                source="test_observed_pressure",
                scope="decision_pre_insert_logical_resident",
            ),
        )

    low = trained_policy(high_pressure=False).select_victims(context(0.0))
    high = trained_policy(high_pressure=True).select_victims(context(1.0))
    assert low.logical_content_ids == ("lru",)
    assert low.reason == "ghost_pace_v12_two_expert_low_pressure_recency"
    assert high.logical_content_ids == ("scatter",)
    assert high.reason == "ghost_pace_v12_two_expert_chain_anchor_recency"


def test_pace_v6_chain_credit_is_atomic_causal_and_phase_scoped():
    episodes = PACEPressureEpisodeTracker(high_threshold=0.2)
    high_episode = episodes.observe(1.0)
    assert high_episode == 1
    assert episodes.current_regime == "high"
    assert PACEPressureEpisodeTracker.from_snapshot(
        episodes.snapshot()
    ).snapshot() == episodes.snapshot()
    invalid_episode = dict(episodes.snapshot())
    invalid_episode["high_threshold"] = True
    with pytest.raises(ValueError, match="threshold"):
        PACEPressureEpisodeTracker.from_snapshot(invalid_episode)
    forged_initial_reset = dict(episodes.snapshot())
    forged_initial_reset.update(
        pending_reset_generation=1,
        pending_reset_regime="high",
    )
    with pytest.raises(ValueError, match="counters"):
        PACEPressureEpisodeTracker.from_snapshot(forged_initial_reset)

    ledger = PACEChainCreditLedger(max_chains=4, high_threshold=0.2)
    true_blame = {
        "recency": 0.0,
        "chain_anchor_recency": 1.0,
    }
    false_blame = {
        "recency": 1.0,
        "chain_anchor_recency": 0.0,
    }
    with pytest.raises(ValueError, match="one-hot"):
        ledger.stage(
            99,
            feedback_class=PACE_PREFIX_BREAK_TRUE,
            feedback_scale=1.0,
            pressure=1.0,
            expert_blame={"recency": 0.1, "chain_anchor_recency": 0.9},
            eviction_episode_generation=high_episode,
        )
    ledger.stage(
        1,
        feedback_class=PACE_PREFIX_BREAK_TRUE,
        feedback_scale=0.8,
        pressure=1.0,
        expert_blame=true_blame,
        eviction_episode_generation=high_episode,
    )
    for _ in range(3):
        ledger.stage(
            1,
            feedback_class=PACE_PREFIX_BREAK_FALSE,
            feedback_scale=0.25,
            pressure=1.0,
            expert_blame=false_blame,
            eviction_episode_generation=high_episode,
        )
    staged = ledger.snapshot()
    assert staged["active_chain_count"] == 1
    assert staged["staged_recalls"] == 4

    commits = ledger.finish(
        1,
        commit_allowed=True,
        current_episode_generation=high_episode,
        current_regime="high",
    )
    assert [commit.feedback_class for commit in commits] == [
        PACE_PREFIX_BREAK_TRUE,
    ]
    (true_commit,) = commits
    assert true_commit.feedback_weight == pytest.approx(0.8)
    assert true_commit.update_fast is True
    assert true_commit.update_slow is True
    assert ledger.snapshot()["false_updates"] == 0
    assert ledger.snapshot()["coalesced_false_recalls"] == 2

    ledger.stage(
        2,
        feedback_class=PACE_PREFIX_BREAK_TRUE,
        feedback_scale=1.0,
        pressure=1.0,
        expert_blame=true_blame,
        eviction_episode_generation=high_episode,
    )
    low_episode = episodes.observe(0.0)
    shifted = ledger.finish(
        2,
        commit_allowed=True,
        current_episode_generation=low_episode,
        current_regime="low",
    )
    assert len(shifted) == 1
    assert shifted[0].update_fast is False
    assert shifted[0].update_slow is True

    ledger.stage(
        3,
        feedback_class=PACE_PREFIX_BREAK_UNKNOWN,
        feedback_scale=None,
        pressure=0.0,
        expert_blame=true_blame,
        eviction_episode_generation=low_episode,
    )
    assert ledger.finish(
        3,
        commit_allowed=True,
        current_episode_generation=low_episode,
        current_regime="low",
    ) == ()
    assert ledger.snapshot()["aborted_chains"] == 1


def test_ghost_pace_v12_replay_commits_causal_credit_only_at_request_finish():
    sequence = (
        ("long", "a", 0),
        ("long", "x", 16),
        ("seed-y", "y", 0),
        ("refresh-anchor", "a", 0),
        ("pressure", "z", 0),
        ("recall-y", "y", 0),
        ("observe-feedback", "probe", 0),
    )
    rows = [
        {
            "schema_version": "saver.policy-access-stream.v1",
            "event_seq": event_seq,
            "request_id": request_id,
            "arrival_offset_us": event_seq,
            "logical_content_id": content_id,
            "token_start": token_start,
            "token_count": 16,
            "expected_group_indices": [0],
            "logical_bytes": 64,
            "access_kind": "request_logical_block",
            "metadata": {},
        }
        for event_seq, (request_id, content_id, token_start) in enumerate(
            sequence
        )
    ]
    policy = GhostPACEPolicy(diagnostic=True)
    result = replay_access_stream(
        rows,
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=192,
            mode=PRODUCTION_BOUNDED,
            diagnostic=True,
        ),
    )
    assert policy._learner.update_count == 1
    assert policy._learner.fast_update_count == 1
    assert policy._learner.slow_update_count == 1
    chain = policy._chain_credit.snapshot()
    assert chain["active_chain_count"] == 0
    assert chain["committed_chains"] == 1
    assert chain["true_updates"] == 1
    final_decision = result.decision_rows[-1]
    assert final_decision["event_seq"] == len(sequence) - 1
    assert final_decision["last_applied_prefix_break_feedback"] == {
        "feedback_class": PACE_PREFIX_BREAK_TRUE,
        "feedback_scale": pytest.approx(2 ** (-1 / 64)),
    }


def test_pace_prefix_break_scale_and_physical_transaction_fail_closed():
    def commit_and_recall(key, feedback_class, step, generation):
        engine = PACEEvictionEngine()
        candidates = [
            (
                f"lru-{key}",
                {
                    "last_access_step": 0,
                    "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                    "pace_compiled_only": True,
                    "pace_chain_anchor_recency_clock": 12,
                },
            ),
            (
                key,
                {
                    "last_access_step": step - 1,
                    "pace_compiled_contract": PACE_COMPILED_STATE_CONTRACT,
                    "pace_compiled_only": True,
                    "pace_chain_anchor_recency_clock": 1,
                },
            )
        ]
        assert engine.select_victims(
            candidates,
            1,
            Tier.CPU,
            current_step=step,
            pressure=1.0,
        ) == [key]
        assert engine.record_eviction(key, observation_step=step)
        engine.finalize_eviction_decision(
            selected=[key], applied=[key]
        )
        before = engine.learner.update_count
        assert engine.on_access(
            key,
            {
                "prefix_break_recall": feedback_class,
                "pace_chain_generation": generation,
            },
            current_step=step + 1,
        )
        assert engine.learner.update_count == before
        engine.finish_feedback_chain(
            generation,
            commit_allowed=True,
            current_pressure=1.0,
        )
        return engine, before

    true_engine, before = commit_and_recall(
        "first-break", PACE_PREFIX_BREAK_TRUE, 10, 1
    )
    true_scale = true_engine.ghosts.last_feedback_scale
    assert true_engine.learner.update_count == before + 1
    false_engine, before = commit_and_recall(
        "post-break", PACE_PREFIX_BREAK_FALSE, 20, 2
    )
    false_scale = false_engine.ghosts.last_feedback_scale
    assert false_engine.learner.update_count == before
    assert false_scale == pytest.approx(0.25 * true_scale)
    unknown_engine, before = commit_and_recall(
        "unknown", PACE_PREFIX_BREAK_UNKNOWN, 30, 3
    )
    assert unknown_engine.learner.update_count == before
    assert unknown_engine.ghosts.last_feedback_scale is None
    assert "unknown" not in unknown_engine.ghosts.evicted_registry
    assert true_engine.last_applied_prefix_break_feedback()["feedback_class"] == (
        PACE_PREFIX_BREAK_TRUE
    )

    skipped = [("not-applied", {"token_count": 16, "access_count": 1})]
    assert true_engine.select_victims(
        skipped,
        1,
        Tier.CPU,
        current_step=40,
        pressure=1.0,
    ) == ["not-applied"]
    true_engine.discard_pending_proposals()
    assert true_engine.record_eviction("not-applied") is False
    assert "not-applied" not in true_engine.ghosts.evicted_registry


def test_ghost_pace_v12_diagnostic_has_complete_64_candidate_table_only():
    rows = [
        {
            "schema_version": "saver.policy-access-stream.v1",
            "event_seq": event_seq,
            "request_id": f"request-{event_seq}",
            "arrival_offset_us": event_seq,
            "logical_content_id": f"content-{event_seq:03d}",
            "token_start": 0,
            "token_count": 16,
            "expected_group_indices": [0],
            "logical_bytes": 64,
            "access_kind": "request_logical_block",
            "metadata": {},
        }
        for event_seq in range(66)
    ]
    diagnostic_policy = GhostPACEPolicy(
        diagnostic=True,
        diagnostic_event_seq=64,
    )
    diagnostic_calls = 0
    diagnostic_tiers = diagnostic_policy._candidate_anchor_recency_clock

    def counted_diagnostic_tiers(candidate, *, event_seq):
        nonlocal diagnostic_calls
        diagnostic_calls += 1
        return diagnostic_tiers(candidate, event_seq=event_seq)

    diagnostic_policy._candidate_anchor_recency_clock = counted_diagnostic_tiers
    diagnostic = replay_access_stream(
        rows,
        policy=diagnostic_policy,
        config=ReplayConfig(
            capacity_bytes=64 * 64,
            mode=PRODUCTION_BOUNDED,
            diagnostic=True,
            diagnostic_event_seq=64,
        ),
    )
    assert diagnostic.summary["policy_id"] == PACE_POLICY_ID
    assert len(diagnostic.decision_rows) == 2
    decision = diagnostic.decision_rows[0]
    table = decision["candidate_table"]
    assert len(table) == 64
    assert [row["logical_content_id"] for row in table] == (
        decision["candidate_window_ids"]
    )
    for expert in PACE_EXPERTS:
        assert sorted(
            row["expert_ranks"][expert] for row in table
        ) == list(range(1, 65))
    assert sum(row["selected"] for row in table) == 1
    assert all(
        set(row)
        == {
            "logical_content_id",
            "expert_ranks",
            "clocks",
            "proposed_by",
            "selected",
            "selected_expert",
            "responsible_expert",
        }
        for row in table
    )
    assert decision["last_applied_prefix_break_feedback"] is None
    validate_decision_trace(diagnostic.decision_rows)
    historical_v11 = copy.deepcopy(diagnostic.decision_rows)
    for historical_decision in historical_v11:
        historical_decision["policy_id"] = "ghost-pace.v11"
        historical_decision["reason"] = historical_decision["reason"].replace(
            "ghost_pace_v12_", "ghost_pace_v11_"
        ).replace(
            "chain_anchor_recency", "marginal_prefix_coverage"
        )
        historical_table = historical_decision.get("candidate_table", [])
        for historical_row in historical_table:
            for field in ("expert_ranks", "proposed_by"):
                historical_row[field]["marginal_prefix_coverage"] = historical_row[
                    field
                ].pop("chain_anchor_recency")
            historical_row.pop("clocks")
            for field in ("selected_expert", "responsible_expert"):
                if historical_row[field] == "chain_anchor_recency":
                    historical_row[field] = "marginal_prefix_coverage"
        if historical_table:
            proposal_count = sum(
                row["proposed_by"]["marginal_prefix_coverage"]
                for row in historical_table
            )
            selected_count = sum(row["selected"] for row in historical_table)
            selected_expert = historical_table[0]["selected_expert"]
            for index, historical_row in enumerate(historical_table):
                historical_row["tiers"] = {"marginal_prefix_coverage": 0}
                historical_row["expert_ranks"][
                    "marginal_prefix_coverage"
                ] = index + 1
                historical_row["proposed_by"][
                    "marginal_prefix_coverage"
                ] = index < proposal_count
                if selected_expert == "marginal_prefix_coverage":
                    historical_row["selected"] = index < selected_count
                alternative = (
                    "marginal_prefix_coverage"
                    if selected_expert == "recency"
                    else "recency"
                )
                historical_row["responsible_expert"] = (
                    selected_expert
                    if historical_row["selected"]
                    and historical_row["proposed_by"][selected_expert]
                    and not historical_row["proposed_by"][alternative]
                    else None
                )
    validate_decision_trace(historical_v11)
    historical_v10 = copy.deepcopy(historical_v11)
    for historical_decision in historical_v10:
        historical_decision["policy_id"] = "ghost-pace.v10"
        historical_decision["reason"] = historical_decision["reason"].replace(
            "ghost_pace_v11_", "ghost_pace_v10_"
        )
        for historical_row in historical_decision.get("candidate_table", []):
            for field in ("expert_ranks", "proposed_by"):
                historical_row[field]["prefix_frequency"] = historical_row[
                    field
                ].pop("marginal_prefix_coverage")
            historical_row["tiers"]["prefix_frequency"] = historical_row[
                "tiers"
            ].pop("marginal_prefix_coverage")
            for field in ("selected_expert", "responsible_expert"):
                if historical_row[field] == "marginal_prefix_coverage":
                    historical_row[field] = "prefix_frequency"
    validate_decision_trace(historical_v10)
    historical_v9 = copy.deepcopy(historical_v10)
    for historical_decision in historical_v9:
        historical_decision["policy_id"] = "ghost-pace.v9"
        historical_decision["reason"] = historical_decision["reason"].replace(
            "ghost_pace_v10_", "ghost_pace_v9_"
        )
        for historical_row in historical_decision.get("candidate_table", []):
            for field in ("expert_ranks", "proposed_by"):
                historical_row[field]["prefix_utility"] = historical_row[
                    field
                ].pop("prefix_frequency")
            historical_row["tiers"]["prefix_utility"] = historical_row[
                "tiers"
            ].pop("prefix_frequency")
            for field in ("selected_expert", "responsible_expert"):
                if historical_row[field] == "prefix_frequency":
                    historical_row[field] = "prefix_utility"
    validate_decision_trace(historical_v9)
    forged_expert = copy.deepcopy(diagnostic.decision_rows)
    forged_expert[0]["candidate_table"][1]["selected_expert"] = "chain_anchor_recency"
    with pytest.raises(ContractError, match="must be uniform"):
        validate_decision_trace(forged_expert)
    forged_responsibility = copy.deepcopy(diagnostic.decision_rows)
    forged_responsibility[0]["candidate_table"][0][
        "responsible_expert"
    ] = "recency"
    with pytest.raises(ContractError, match="responsibility"):
        validate_decision_trace(forged_responsibility)
    forged_proposal = copy.deepcopy(diagnostic.decision_rows)
    forged_proposal[0]["candidate_table"][0]["proposed_by"]["chain_anchor_recency"] = False
    forged_proposal[0]["candidate_table"][0][
        "responsible_expert"
    ] = "recency"
    with pytest.raises(ContractError, match="rank prefix"):
        validate_decision_trace(forged_proposal)
    assert "candidate_table" not in diagnostic.decision_rows[1]
    assert diagnostic_calls == 192

    ordinary_policy = GhostPACEPolicy(diagnostic=False)
    ordinary_calls = 0
    ordinary_tiers = ordinary_policy._candidate_anchor_recency_clock

    def counted_ordinary_tiers(candidate, *, event_seq):
        nonlocal ordinary_calls
        ordinary_calls += 1
        return ordinary_tiers(candidate, event_seq=event_seq)

    ordinary_policy._candidate_anchor_recency_clock = counted_ordinary_tiers
    ordinary = replay_access_stream(
        rows,
        policy=ordinary_policy,
        config=ReplayConfig(
            capacity_bytes=64 * 64,
            mode=PRODUCTION_BOUNDED,
            diagnostic=False,
        ),
    )
    assert "candidate_table" not in ordinary.decision_rows[0]
    assert "last_applied_prefix_break_feedback" not in ordinary.decision_rows[0]
    assert len(ordinary.decision_rows) == 2
    assert ordinary_calls == 0
    relabelled = [
        {**row, "request_id": f"opaque-{row['event_seq']}"} for row in rows
    ]
    relabelled_result = replay_access_stream(
        relabelled,
        policy=GhostPACEPolicy(),
        config=ReplayConfig(
            capacity_bytes=64 * 64,
            mode=PRODUCTION_BOUNDED,
        ),
    )
    assert ordinary.decision_rows[0]["selected_logical_ids"] == (
        relabelled_result.decision_rows[0]["selected_logical_ids"]
    )
    assert ordinary.decision_rows[0]["policy_state_digest"] == (
        relabelled_result.decision_rows[0]["policy_state_digest"]
    )
    with pytest.raises(ReplayError, match="target did not produce"):
        replay_access_stream(
            rows,
            policy=GhostPACEPolicy(
                diagnostic=True,
                diagnostic_event_seq=63,
            ),
            config=ReplayConfig(
                capacity_bytes=64 * 64,
                mode=PRODUCTION_BOUNDED,
                diagnostic=True,
                diagnostic_event_seq=63,
            ),
        )


def test_ghost_pace_v4_feedback_ledger_is_frozen_and_v9_rejects_it():
    with pytest.raises(ReplayError, match="frozen historical evidence"):
        create_policy("ghost-pace.v4", feedback_ledger=True)
    with pytest.raises(ReplayError, match="frozen with ghost-pace.v4"):
        create_policy("ghost-pace.v12", feedback_ledger=True)


def test_policy_history_is_bounded_resettable_and_not_double_counted():
    engine = SAVERPolicyEngine(max_key_history=2)
    engine.record_feedback("a", reused=True)
    engine.record_feedback("b", reused=True)
    engine.record_feedback("c", reused=True)
    assert list(engine._reuse_hits) == ["b", "c"]

    with_history = engine.predict_reuse(
        PolicySignals(key="c", reuse_count=1)
    )
    from_signal_only = engine.predict_reuse(
        PolicySignals(key="other", reuse_count=1)
    )
    assert with_history == from_signal_only
    engine.reset_key_history()
    assert engine.predict_reuse(PolicySignals(key="c")) == engine.predict_reuse(
        PolicySignals(key="cold")
    )


def test_policy_ghost_history_uses_decayed_feedback_strength():
    strong = SAVERPolicyEngine()
    weak = SAVERPolicyEngine()
    strong.record_feedback(
        "recall",
        reused=True,
        ghost_hit=True,
        ghost_feedback_weight=1.0,
    )
    weak.record_feedback(
        "recall",
        reused=True,
        ghost_hit=True,
        ghost_feedback_weight=0.25,
    )
    signals = PolicySignals(key="recall", reuse_count=1)
    assert strong.predict_reuse(signals) > weak.predict_reuse(signals)


def test_zero_weight_ghost_feedback_does_not_change_global_actions():
    engine = SAVERPolicyEngine()
    before = engine._action_weights.copy()
    engine.record_feedback(
        "expired",
        ghost_hit=True,
        ghost_feedback_weight=0.0,
    )
    assert engine._action_weights == before
    assert "expired" not in engine._ghost_hits

    engine.record_feedback(
        "partial",
        ghost_hit=True,
        ghost_feedback_weight=0.25,
    )
    assert engine._ghost_hits["partial"] == pytest.approx(0.25)
    assert engine._action_weights["drop"] == pytest.approx(
        before["drop"] * np.exp(-0.05 * 0.25)
    )
    assert engine._action_weights["demote_ssd"] == pytest.approx(
        before["demote_ssd"] * np.exp(0.05 * 0.5 * 0.25)
    )


def test_physical_failures_raise_known_load_cost_but_missing_cost_stays_unknown():
    engine = SAVERPolicyEngine(outcome_min_samples=4)
    known_cost = PolicySignals(
        key="known",
        token_count=256,
        recompute_cost_us=250.0,
        load_cost_us=100.0,
    )
    assert engine.decide_load(known_cost, saved_tokens=256).admit is True
    for _ in range(4):
        engine.record_action_outcome("load", success=False)
    rejected = engine.decide_load(known_cost, saved_tokens=256)
    assert rejected.admit is False
    assert rejected.reason == "load_not_cheaper_after_outcome_penalty"
    assert rejected.metadata["base_reason"] == "load_not_cheaper"
    assert rejected.metadata["explanation_code"] == (
        "load_reject_outcome_adjusted_cost"
    )
    assert rejected.metadata["raw_costs_us"]["load_cost_us"] == 100.0
    assert rejected.metadata["effective_costs_us"]["load_cost_us"] == 200.0
    assert rejected.metadata["cost_margin_us"] == -50.0
    assert rejected.metadata["outcome_penalty_applied"] is True

    missing_cost = PolicySignals(
        key="missing",
        token_count=256,
        recompute_cost_us=250.0,
        load_cost_us=None,
    )
    missing_decision = engine.decide_load(missing_cost, saved_tokens=256)
    assert missing_decision.admit is True
    assert missing_decision.reason == "external_kv_beneficial"
    assert missing_decision.metadata["explanation_code"] == (
        "load_admit_cost_unknown_fail_open"
    )
    assert missing_decision.metadata["missing_cost_fields"] == ["load_cost_us"]
    assert missing_decision.metadata["outcome_penalty_applied"] is False
    assert engine.action_outcomes()["load"] == {
        "successes": 0,
        "failures": 4,
        "resource_skips": 0,
        "samples": 4,
        "adverse_rate": 1.0,
    }


def test_store_reason_compatibility_has_stable_explanation_metadata():
    engine = SAVERPolicyEngine(
        admission=SAVERAdmissionPolicy(first_request_token_budget=16)
    )
    rejected = engine.decide_store(
        PolicySignals(
            key="frontier",
            token_start=16,
            token_count=16,
            request_seen_count=1,
        )
    )
    assert rejected.admit is False
    # This operational reason is consumed by sticky-upgrade control.
    assert rejected.reason == "first_request_probation_limit"
    assert rejected.metadata["schema"] == (
        "saver.policy-decision-explanation.v1"
    )
    assert rejected.metadata["base_reason"] == "first_request_probation_limit"
    assert rejected.metadata["explanation_code"] == (
        "store_reject_first_request_frontier"
    )
    assert 0.0 < rejected.metadata["reuse_probability"] < 1.0
    assert rejected.metadata["missing_cost_fields"] == []
    assert rejected.metadata["outcome_penalty_applied"] is False

    admitted = SAVERPolicyEngine().decide_store(
        PolicySignals(key="admitted", token_count=16, cpu_pressure=0.2)
    )
    assert admitted.admit is True
    assert admitted.reason == "cpu_hot_admit"
    assert admitted.metadata["explanation_code"] == (
        "store_admit_cpu_capacity"
    )


def test_load_explanation_sanitizes_invalid_cost_without_fabricating_zero():
    engine = SAVERPolicyEngine()
    decision = engine.decide_load(
        PolicySignals(
            key="invalid-cost",
            token_count=256,
            recompute_cost_us=250.0,
            load_cost_us=float("nan"),
        ),
        saved_tokens=256,
    )
    assert decision.admit is True
    assert decision.reason == "external_kv_beneficial"
    assert decision.metadata["raw_costs_us"]["load_cost_us"] is None
    assert decision.metadata["effective_costs_us"]["load_cost_us"] is None
    assert decision.metadata["missing_cost_fields"] == ["load_cost_us"]
    assert decision.metadata["cost_margin_us"] is None


def test_load_known_cost_rejection_keeps_base_reason_without_outcome_penalty():
    decision = SAVERPolicyEngine().decide_load(
        PolicySignals(
            key="known-cost-reject",
            token_count=256,
            recompute_cost_us=200.0,
            load_cost_us=100.0,
        ),
        saved_tokens=256,
    )
    assert decision.admit is False
    assert decision.reason == "load_not_cheaper"
    assert decision.metadata["base_reason"] == "load_not_cheaper"
    assert decision.metadata["explanation_code"] == "load_reject_not_cheaper"
    assert decision.metadata["cost_margin_us"] == 0.0
    assert decision.metadata["outcome_penalty_applied"] is False


def test_backing_uses_expected_reuse_utility_instead_of_raw_cost_sum():
    policy = SAVERAdmissionPolicy()
    base = dict(
        saved_tokens=256,
        request_seen_count=2,
        reuse_count=1,
        ssd_pressure=0.5,
        pending_ssd_jobs=0,
        pending_ssd_read_jobs=0,
        pending_ssd_write_jobs=0,
        max_pending_ssd_write_jobs=4,
        pending_ssd_write_bytes=0,
        max_pending_ssd_write_bytes=4096,
        ssd_store_cost_us=50.0,
        load_cost_us=100.0,
        recompute_cost_us=1000.0,
    )
    admitted = policy.decide_backing(
        AdmissionSignals(**base, reuse_probability=0.20)
    )
    rejected = policy.decide_backing(
        AdmissionSignals(**base, reuse_probability=0.10)
    )
    assert policy.backing_utility_us(
        AdmissionSignals(**base, reuse_probability=0.20)
    ) == 30.0
    assert admitted.admit is True
    assert admitted.reason == "backing_cost_beneficial"
    assert rejected.admit is False
    assert rejected.reason == "backing_not_cheaper"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"pending_ssd_read_jobs": 1},
            "backing_foreground_read_priority",
        ),
        (
            {
                "pending_ssd_write_jobs": 2,
                "max_pending_ssd_write_jobs": 2,
            },
            "backing_write_job_budget",
        ),
        (
            {
                "pending_ssd_write_bytes": 4096,
                "max_pending_ssd_write_bytes": 4096,
            },
            "backing_write_byte_budget",
        ),
    ],
)
def test_backing_respects_split_ssd_pressure_without_blocking_load(
    overrides,
    reason,
):
    engine = SAVERPolicyEngine()
    values = dict(
        key="pressure",
        token_count=256,
        request_seen_count=2,
        reuse_count=1,
        ssd_pressure=0.5,
        pending_ssd_jobs=1,
        pending_ssd_read_jobs=0,
        pending_ssd_write_jobs=0,
        pending_ssd_write_bytes=0,
        max_pending_ssd_write_jobs=2,
        max_pending_ssd_write_bytes=4096,
        ssd_store_cost_us=50.0,
        load_cost_us=100.0,
        recompute_cost_us=2000.0,
    )
    values.update(overrides)
    signals = PolicySignals(**values)
    backing = engine.decide_backing(signals, saved_tokens=256)
    assert backing.admit is False
    assert backing.reason == reason
    assert backing.metadata["resource_pressure"]["pending_read_jobs"] == (
        values["pending_ssd_read_jobs"]
    )
    load = engine.decide_load(signals, saved_tokens=256)
    assert load.admit is True
    assert load.reason == "external_kv_beneficial"


def test_incomplete_ssd_budget_is_not_treated_as_idle():
    base = dict(
        key="unknown-budget",
        token_count=256,
        request_seen_count=2,
        reuse_count=1,
        ssd_pressure=0.5,
        pending_ssd_jobs=0,
        pending_ssd_read_jobs=0,
        pending_ssd_write_jobs=0,
        pending_ssd_write_bytes=0,
        max_pending_ssd_write_jobs=2,
        max_pending_ssd_write_bytes=4096,
        ssd_store_cost_us=50.0,
        load_cost_us=100.0,
        recompute_cost_us=2000.0,
    )
    for overrides in (
        {"pending_ssd_read_jobs": None},
        {"pending_ssd_write_jobs": None},
        {"max_pending_ssd_write_jobs": None},
        {"pending_ssd_write_bytes": None},
        {"max_pending_ssd_write_bytes": None},
    ):
        engine = SAVERPolicyEngine()
        signals = PolicySignals(**(base | overrides))
        backing = engine.decide_backing(signals, saved_tokens=256)
        assert backing.admit is False
        assert backing.reason == "backing_no_ssd_budget"
        # A store-side budget cannot suppress a read-side recovery decision.
        assert engine.decide_load(signals, saved_tokens=256).admit is True


def test_low_sample_risk_is_conservative_then_success_confidence_recovers():
    engine = SAVERPolicyEngine(outcome_min_samples=4)
    signals = PolicySignals(
        key="confidence",
        token_count=256,
        recompute_cost_us=215.0,
        load_cost_us=100.0,
    )
    assert engine.decide_load(signals, saved_tokens=256).admit is True
    engine.record_action_outcome("load", success=True)
    low_confidence = engine.decide_load(signals, saved_tokens=256)
    assert low_confidence.admit is False
    assert low_confidence.reason == "load_not_cheaper_after_outcome_penalty"
    assert low_confidence.metadata["cost_confidence"]["load"] == 0.25
    assert low_confidence.metadata["effective_costs_us"]["load_cost_us"] == 118.75
    for _ in range(3):
        engine.record_action_outcome("load", success=True)
    recovered = engine.decide_load(signals, saved_tokens=256)
    assert recovered.admit is True
    assert recovered.metadata["cost_confidence"]["load"] == 1.0
    assert recovered.metadata["outcome_stats"]["load"][
        "decayed_adverse_rate"
    ] == 0.0


def test_reuse_history_half_life_reduces_stale_signal_influence():
    stale = PolicySignals(key="hot", reuse_count=8, recency_steps=64)
    decayed = SAVERPolicyEngine(reuse_half_life_steps=64).predict_reuse(stale)
    effectively_undecayed = SAVERPolicyEngine(
        reuse_half_life_steps=10**9
    ).predict_reuse(stale)
    assert decayed < effectively_undecayed


def test_action_risk_decay_tracks_recent_results_not_lifetime_average():
    engine = SAVERPolicyEngine(outcome_min_samples=1, outcome_decay=0.5)
    for _ in range(4):
        engine.record_action_outcome("load", success=False)
    for _ in range(8):
        engine.record_action_outcome("load", success=True)
    decision = engine.decide_load(
        PolicySignals(
            key="risk-decay",
            token_count=256,
            recompute_cost_us=300.0,
            load_cost_us=100.0,
        ),
        saved_tokens=256,
    )
    stats = decision.metadata["outcome_stats"]["load"]
    assert stats["adverse_rate"] == pytest.approx(1 / 3)
    assert stats["decayed_adverse_rate"] < 0.01
    assert decision.admit is True


def test_runner_policy_identity_and_pair_request_ids_are_explicit_and_unique(
    monkeypatch, tmp_path
):
    saver_args = SimpleNamespace(connector_mode="saver-offload", no_ghost_ftrl=False)
    lru_args = SimpleNamespace(connector_mode="saver-offload", ablation="no_ghost_ftrl")
    assert _effective_policy_mode(saver_args.connector_mode, None) == "saver"
    assert _effective_policy_mode(lru_args.connector_mode, "no_ghost_ftrl") == "lru"
    assert _effective_policy_mode("saver-offload", None, "pace") == "pace"
    assert _effective_policy_mode("saver-offload", None, "chain") == "chain"
    with pytest.raises(ValueError, match="does not accept ablation"):
        _effective_policy_mode("saver-offload", "no_admission", "pace")
    lru_config = _single_result_policy_config(lru_args)
    assert lru_config["effective_policy_mode"] == "lru"
    assert lru_config["ghost_clock_mode"] == "scheduler"
    assert lru_config["ghost_clock_ab"] is False

    local_config = _single_result_policy_config(
        SimpleNamespace(
            connector_mode="saver-offload",
            ablation=None,
            metrics_mode="diagnostic",
            saver_ghost_clock_mode="local_access",
            saver_ghost_clock_ab=True,
        )
    )
    assert local_config["ghost_clock_mode"] == "local_access"
    assert local_config["ghost_clock_ab"] is True
    local_identity = _saver_policy_identity(
        SimpleNamespace(
            _saver_policy_ablation=None,
            saver_ghost_clock_mode="local_access",
            saver_ghost_clock_ab=True,
            diagnostic=True,
            saver_policy_pair=False,
            saver_ghost_clock_pair=True,
        ),
        "saver-offload",
    )
    assert local_identity["policy_mode"] == "saver"
    assert local_identity["ghost_clock_mode"] == "local_access"
    assert local_identity["ghost_clock_ab"] is True
    assert local_identity["saver_ghost_clock_pair"] is True
    assert _require_ghost_clock_pair_one_rps(
        {
            "arrival_profile": {"id": "low_pressure"},
            "arrival_process": {"request_rate": 1.0},
        }
    ) == 1.0
    with pytest.raises(SystemExit, match="1 RPS"):
        _require_ghost_clock_pair_one_rps(
            {
                "arrival_profile": {"id": "low_pressure"},
                "arrival_process": {"request_rate": 2.0},
            }
        )
    server_command = _build_saver_server_command(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen",
        served_model_name="qwen",
        port=18910,
        max_model_len=1024,
        gpu_util=0.6,
        max_num_seqs=2,
        connector_mode="saver-offload",
        lmcache_cpu_gb=1.0,
        wsl=False,
        metrics_mode="diagnostic",
        saver_ghost_clock_mode="local_access",
        saver_ghost_clock_ab=True,
    )
    server_config = __import__("json").loads(
        server_command[server_command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    assert server_config["ghost_clock_mode"] == "local_access"
    assert server_config["ghost_clock_ab"] is True
    pace_server_command = _build_saver_server_command(
        model="Qwen/Qwen3-4B",
        model_path="/models/qwen",
        served_model_name="qwen",
        port=18911,
        max_model_len=1024,
        gpu_util=0.6,
        max_num_seqs=2,
        connector_mode="saver-offload",
        lmcache_cpu_gb=1.0,
        wsl=False,
        saver_policy_mode="pace",
    )
    pace_server_config = __import__("json").loads(
        pace_server_command[pace_server_command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    assert pace_server_config["policy_mode"] == "pace"
    pace_identity = _saver_policy_identity(
        SimpleNamespace(
            saver_policy_mode="pace",
            saver_ghost_clock_mode="scheduler",
            saver_ghost_clock_ab=False,
            diagnostic=False,
            saver_policy_pair=False,
            saver_ghost_clock_pair=False,
        ),
        "saver-offload",
    )
    assert pace_identity["policy_mode"] == "pace"
    assert pace_identity["ablation"] is None
    not_requested = _ghost_clock_ab_evidence(
        SimpleNamespace(
            saver_ghost_clock_mode="scheduler",
            saver_ghost_clock_ab=False,
        ),
        "saver-offload",
        {},
    )
    assert not_requested["requested"] is False
    assert not_requested["passed"] is True
    assert not_requested["reason"] == "not requested"

    ghost_args = SimpleNamespace(
        saver_ghost_clock_mode="local_access",
        saver_ghost_clock_ab=True,
        _trace_requests=[{"request_id": "test-request"}],
    )
    missing_attribution = _ghost_clock_ab_evidence(
        ghost_args,
        "saver-offload",
        {
            "promotion_execution_funnel": {
                "available": True,
                "valid": True,
            }
        },
    )
    assert missing_attribution["requested"] is True
    assert missing_attribution["passed"] is False
    assert "external_gpu_source_attribution is missing" in (
        missing_attribution["reason"]
    )
    assert (
        missing_attribution["attribution_totals"]["completed_logical_tokens"]
        is None
    )

    accepted_source_attribution = {
        "schema_version": "saver.external-gpu-source-attribution.v1",
        "available": True,
        "valid": True,
        "completed_logical_blocks": 1,
        "completed_logical_tokens": 16,
        "completed_physical_key_blocks": 2,
        "completed_physical_key_tokens": 32,
        "worker_cpu_to_gpu_physical_key_blocks": 2,
        "worker_cpu_to_gpu_physical_key_tokens": 32,
        "cpu_primary_logical_blocks": 1,
        "cpu_primary_logical_tokens": 16,
        "ssd_promotion_logical_blocks": 0,
        "ssd_promotion_logical_tokens": 0,
        "cpu_primary_physical_key_blocks": 2,
        "cpu_primary_physical_key_tokens": 32,
        "ssd_promotion_physical_key_blocks": 0,
        "ssd_promotion_physical_key_tokens": 0,
        "completed_request_signatures": [{"request_id": "test-request"}],
    }
    accepted_attribution = _ghost_clock_ab_evidence(
        ghost_args,
        "saver-offload",
        {
            "promotion_execution_funnel": {
                "available": True,
                "valid": True,
                "external_gpu_source_attribution": accepted_source_attribution,
            }
        },
    )
    assert accepted_attribution["passed"] is True
    assert accepted_attribution["attribution_totals"]["completed_logical_tokens"] == 16
    assert accepted_attribution["external_gpu_source_attribution"][
        "resolved_request_ids"
    ] == ["test-request"]

    missing_total_source_attribution = dict(accepted_source_attribution)
    missing_total_source_attribution.pop("worker_cpu_to_gpu_physical_key_tokens")
    missing_total = _ghost_clock_ab_evidence(
        ghost_args,
        "saver-offload",
        {
            "promotion_execution_funnel": {
                "available": True,
                "valid": True,
                "external_gpu_source_attribution": missing_total_source_attribution,
            }
        },
    )
    assert missing_total["passed"] is False
    assert "worker_cpu_to_gpu_physical_key_tokens" in missing_total["reason"]

    unclosed_source_attribution = dict(accepted_source_attribution)
    unclosed_source_attribution["worker_cpu_to_gpu_physical_key_tokens"] = 31
    unclosed = _ghost_clock_ab_evidence(
        ghost_args,
        "saver-offload",
        {
            "promotion_execution_funnel": {
                "available": True,
                "valid": True,
                "external_gpu_source_attribution": unclosed_source_attribution,
            }
        },
    )
    assert unclosed["passed"] is False
    assert "physical totals do not close worker CPU-to-GPU totals" in unclosed["reason"]

    for config in (
        dict(
            policy_mode="lru",
            metrics_mode="diagnostic",
            ghost_clock_ab=True,
        ),
        dict(
            policy_mode="saver",
            metrics_mode="summary",
            ghost_clock_ab=True,
        ),
    ):
        with pytest.raises(ValueError, match="ghost_clock_ab"):
            _validate_ghost_clock_config("local_access", **config)
    with pytest.raises(ValueError, match="local_access"):
        _validate_ghost_clock_config(
            "local_access",
            policy_mode="saver",
            metrics_mode="diagnostic",
            ghost_clock_ab=False,
        )
    with pytest.raises(ValueError, match="ghost_clock_ab"):
        _validate_ghost_clock_config(
            "scheduler",
            policy_mode="saver",
            metrics_mode="summary",
            ghost_clock_ab=True,
        )
    with pytest.raises(ValueError, match="--saver-ghost-clock-ab"):
        _build_saver_server_command(
            model="Qwen/Qwen3-4B",
            model_path="/models/qwen",
            served_model_name="qwen",
            port=18910,
            max_model_len=1024,
            gpu_util=0.6,
            max_num_seqs=2,
            connector_mode="saver-offload",
            lmcache_cpu_gb=1.0,
            wsl=False,
            metrics_mode="diagnostic",
            saver_ghost_clock_mode="local_access",
        )
    with pytest.raises(ValueError, match="ghost-clock A/B"):
        _saver_policy_identity(
            SimpleNamespace(
                _saver_policy_ablation="no_ghost_ftrl",
                saver_ghost_clock_mode="local_access",
                saver_ghost_clock_ab=True,
                diagnostic=True,
                saver_policy_pair=False,
            ),
            "saver-offload",
        )

    monkeypatch.setattr(
        competition_metrics,
        "_saver_policy_pair_contract",
        lambda _args: {"trace": {"sha256": "trace"}, "recompute_profile": None},
    )
    pair_args = SimpleNamespace(
        saver_ghost_clock_pair=True,
        saver_policy_pair=False,
        saver_ghost_clock_mode="scheduler",
        saver_ghost_clock_ab=False,
        diagnostic=True,
        _saver_policy_ablation=None,
    )
    calls = []

    def valid_connectivity(clock_args, mode, root):
        assert mode == "saver-offload"
        calls.append(clock_args.saver_ghost_clock_mode)
        identity = competition_metrics._saver_policy_identity(clock_args, mode)
        command_path = root / "saver-offload" / "point" / "command.json"
        command_path.parent.mkdir(parents=True)
        command_path.write_text(
            __import__("json").dumps({"policy_identity": identity}),
            encoding="utf-8",
        )
        point = {
            "git_commit": "clean-commit",
            "git_dirty": False,
            "policy_identity": identity,
            "trace": {"sha256": "trace"},
            "recompute_profile": None,
            "measurement_valid": True,
            "ghost_clock_ab_evidence": {"passed": True},
        }
        return {
            "passed": True,
            "performance_claim_eligible": False,
            "point": point,
        }

    monkeypatch.setattr(competition_metrics, "run_connectivity", valid_connectivity)
    pair_result = _run_saver_ghost_clock_pair_connectivity(
        pair_args, tmp_path / "pair-valid"
    )
    assert pair_result["passed"] is True
    assert calls == ["scheduler", "local_access"]
    assert pair_result["ghost_clock_pair"]["variant_differences"] == [
        "ghost_clock_mode"
    ]

    calls.clear()

    def invalid_scheduler_connectivity(clock_args, mode, root):
        calls.append(clock_args.saver_ghost_clock_mode)
        identity = competition_metrics._saver_policy_identity(clock_args, mode)
        command_path = root / "saver-offload" / "point" / "command.json"
        command_path.parent.mkdir(parents=True)
        command_path.write_text(
            __import__("json").dumps({"policy_identity": identity}),
            encoding="utf-8",
        )
        return {
            "passed": True,
            "performance_claim_eligible": False,
            "point": {
                "git_commit": "clean-commit",
                "git_dirty": False,
                "policy_identity": identity,
                "trace": {"sha256": "wrong-trace"},
                "recompute_profile": None,
                "measurement_valid": True,
                "ghost_clock_ab_evidence": {"passed": True},
            },
        }

    monkeypatch.setattr(
        competition_metrics, "run_connectivity", invalid_scheduler_connectivity
    )
    blocked_pair = _run_saver_ghost_clock_pair_connectivity(
        pair_args, tmp_path / "pair-blocked"
    )
    assert blocked_pair["passed"] is False
    assert calls == ["scheduler"]
    assert blocked_pair["clocks"]["local_access"]["status"] == "not_run"
    assert (
        blocked_pair["ghost_clock_pair"]["scheduler_gate_checks"]
        ["trace_matches_shared_contract"]
        is False
    )
    assert _saver_same_boundary_request_id(0, "primer") != _saver_same_boundary_request_id(0, "candidate")


def test_policy_pair_connectivity_requires_shared_measured_recompute_profile():
    pair = SimpleNamespace(
        phase="throughput",
        connectivity_only=True,
        saver_policy_pair=True,
        saver_ghost_clock_pair=False,
    )
    ghost_clock_pair = SimpleNamespace(
        phase="throughput",
        connectivity_only=True,
        saver_policy_pair=False,
        saver_ghost_clock_pair=True,
    )
    ordinary = SimpleNamespace(
        phase="throughput",
        connectivity_only=True,
        saver_policy_pair=False,
        saver_ghost_clock_pair=False,
    )
    assert _needs_recompute_calibration(
        pair,
        ["saver-offload"],
        profile_available=False,
    )
    assert not _needs_recompute_calibration(
        pair,
        ["saver-offload"],
        profile_available=True,
    )
    assert _needs_recompute_calibration(
        ghost_clock_pair,
        ["saver-offload"],
        profile_available=False,
    )
    assert not _needs_recompute_calibration(
        ordinary,
        ["saver-offload"],
        profile_available=False,
    )


def test_exact_trace_replay_receives_measured_recompute_profile():
    profile = {
        "saver_recompute_cost_us": 300_000.0,
        "saver_recompute_tokens": 4096,
        "saver_recompute_source": "native_no_apc_same_context_median",
    }
    args = SimpleNamespace(
        _trace_path="/tmp/trace/requests.jsonl",
        _trace_manifest={},
        _saver_recompute_profile=profile,
        served_model_name="model",
        num_prompts=480,
        max_concurrency=16,
        ttft_slo_ms=1000.0,
        e2e_slo_ms=5000.0,
    )
    command = _build_vllm_bench_command(
        args,
        mode="saver-offload",
        offered_rps=1.0,
        attempt=0,
        port=20100,
        run_dir=__import__("pathlib").Path("/tmp/run"),
        vllm_cli="vllm",
    )
    index = command.index("--kv-transfer-params-json")
    assert __import__("json").loads(command[index + 1]) == profile
    assert "--kv-transfer-params-json" not in _build_vllm_bench_command(
        args,
        mode="native",
        offered_rps=1.0,
        attempt=0,
        port=20100,
        run_dir=__import__("pathlib").Path("/tmp/native"),
        vllm_cli="vllm",
    )


def test_same_boundary_gate_rejects_candidate_with_gpu_local_tokens_before_promotion():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    try:
        manager.bind_diagnostic_candidate(request_id="candidate", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=1, require_gpu_local_absent=True)
    except ValueError as error:
        assert str(error) == "gpu_local_tokens_present"
    else:
        raise AssertionError("GPU-local candidate must fail closed")
    assert manager._diagnostic_candidates["candidate"].failed_reason == "gpu_local_tokens_present"


def test_same_boundary_binding_is_idempotent_but_conflict_closes_candidate():
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    base = dict(request_id="r", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=0, require_gpu_local_absent=True)
    assert manager.bind_diagnostic_candidate(**base) is True
    assert manager.bind_diagnostic_candidate(**base) is True
    changed = dict(base, pair_nonce="other")
    assert manager.bind_diagnostic_candidate(**changed) is False
    assert "r" in manager._promotion_bypass


@pytest.mark.parametrize("field, value", [("schema", "wrong"), ("pair_index", True), ("gpu_local_tokens", True), ("require_gpu_local_absent", False)])
def test_same_boundary_binding_rejects_malformed_identity(field, value):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._diagnostic_candidates, manager._promotion_bypass = {}, set()
    manager._saver_metrics = SimpleNamespace(record=lambda *_args, **_kwargs: None)
    values = dict(request_id="r", schema="saver.same-boundary-preload.v1", probe_nonce="p", pair_nonce="pair", pair_index=0, gpu_local_tokens=0, require_gpu_local_absent=True)
    values[field] = value
    with pytest.raises(ValueError, match="invalid"):
        manager.bind_diagnostic_candidate(**values)
