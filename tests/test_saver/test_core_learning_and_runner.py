"""Minimal checks for optional learner isolation and runner identity helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.runtime.admission import AdmissionSignals, SAVERAdmissionPolicy
from src.saver.runtime.policy_engine import PolicySignals, SAVERPolicyEngine
from src.saver.scoring.features import SAVER_DIMS
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.scoring.ghost_tracker import GhostTracker
from src.saver.storage.base import Tier
from src.runtime.saver_bench import _effective_policy_mode, _saver_same_boundary_request_id, _single_result_policy_config
from experiments.run_competition_metrics import (
    _build_vllm_bench_command,
    _needs_recompute_calibration,
)
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager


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


def test_physical_eviction_uses_scheduler_step_not_access_counter():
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
    engine.record_eviction("victim", metadata)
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
    engine.record_eviction("delayed", delayed)
    assert engine.on_access("delayed", current_step=36) is True
    assert engine.ghosts.last_feedback_weight == pytest.approx(0.5)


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


def test_runner_policy_identity_and_pair_request_ids_are_explicit_and_unique():
    saver_args = SimpleNamespace(connector_mode="saver-offload", no_ghost_ftrl=False)
    lru_args = SimpleNamespace(connector_mode="saver-offload", ablation="no_ghost_ftrl")
    assert _effective_policy_mode(saver_args.connector_mode, None) == "saver"
    assert _effective_policy_mode(lru_args.connector_mode, "no_ghost_ftrl") == "lru"
    assert _single_result_policy_config(lru_args)["effective_policy_mode"] == "lru"
    assert _saver_same_boundary_request_id(0, "primer") != _saver_same_boundary_request_id(0, "candidate")


def test_policy_pair_connectivity_requires_shared_measured_recompute_profile():
    pair = SimpleNamespace(
        phase="throughput",
        connectivity_only=True,
        saver_policy_pair=True,
    )
    ordinary = SimpleNamespace(
        phase="throughput",
        connectivity_only=True,
        saver_policy_pair=False,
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
