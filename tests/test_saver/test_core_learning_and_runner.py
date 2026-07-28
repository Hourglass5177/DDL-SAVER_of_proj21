"""Minimal checks for optional learner isolation and runner identity helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import experiments.run_competition_metrics as competition_metrics

from src.saver.engine.eviction import SAVEREvictionEngine
from src.saver.runtime.admission import AdmissionSignals, SAVERAdmissionPolicy
from src.saver.runtime.policy_engine import PolicySignals, SAVERPolicyEngine
from src.saver.scoring.features import SAVER_DIMS
from src.saver.scoring.ftrl_learner import FTRLLearner
from src.saver.scoring.ghost_tracker import GhostTracker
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
