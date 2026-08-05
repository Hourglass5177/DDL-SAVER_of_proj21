from __future__ import annotations

import pytest

from experiments.policy_replay import chain_survival_net
from experiments.policy_replay.chain_survival import (
    CHAIN_SURVIVAL_POLICY_ID,
    EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID,
    EvidenceGatedGhostChainSurvivalPolicy,
    GhostChainSurvivalPolicy,
    build_chain_survival_signal_lmcache,
)
from experiments.policy_replay.chain_survival_net import (
    build_chain_survival_net_fast,
)
from experiments.policy_replay.contracts import ContractError
from experiments.policy_replay.headroom_audit import (
    build_lmcache_headroom_audit,
)
from experiments.policy_replay.workload_quality import build_workload_quality
from experiments.workload_generation.materialize import (
    build_manifest,
    materialize_lookup_rows,
)
from experiments.workload_generation.scenarios import (
    build_policy_workload_suite,
)
from experiments.policy_replay.policies import GhostPACEPolicy, create_policy
from experiments.policy_replay.replay import (
    PRODUCTION_BOUNDED,
    EvictionContext,
    PolicyAccessEvent,
    PressureSnapshot,
    ReplayFeedback,
    ResidentCandidate,
)
from src.saver.scoring.pace_learner import PACE_POLICY_ID


def _event(
    sequence: int,
    generation: int,
    content_id: str,
    position: int = 0,
) -> PolicyAccessEvent:
    return PolicyAccessEvent(
        sequence,
        sequence,
        content_id,
        position * 16,
        16,
        (0,),
        1,
        generation,
    )


def _complete_access(
    policy: GhostChainSurvivalPolicy,
    event: PolicyAccessEvent,
    *,
    action: str = "hit",
) -> None:
    policy.on_access(event)
    policy.on_feedback(
        ReplayFeedback(
            event.event_seq,
            action,
            True,
            (event.logical_content_id,),
        )
    )


def _finish(
    policy: GhostChainSurvivalPolicy,
    generation: int,
    event_seq: int,
    *,
    commit: bool = True,
) -> None:
    policy.finish_chain(
        generation,
        event_seq=event_seq,
        commit_allowed=commit,
    )


def _candidate(content_id: str) -> ResidentCandidate:
    return ResidentCandidate(content_id, 1, 16, (0,), 0, 1)


def _context(
    content_ids: tuple[str, ...],
    *,
    pressure: float,
    required: int = 1,
) -> EvictionContext:
    return EvictionContext(
        decision_seq=0,
        event_seq=100,
        required_free_bytes=required,
        capacity_bytes=10,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="test-resident",
        candidates=tuple(_candidate(content_id) for content_id in content_ids),
        candidate_window_truncated=False,
        pressure_snapshot=PressureSnapshot(
            cpu_pressure=pressure,
            ssd_pressure=None,
            pending_ssd_jobs=None,
            pending_ssd_read_jobs=None,
            pending_ssd_write_jobs=None,
            pending_ssd_write_bytes=None,
            max_pending_ssd_write_jobs=None,
            max_pending_ssd_write_bytes=None,
            resident_bytes=int(pressure * 10),
            capacity_bytes=10,
            source="test",
            scope="test",
        ),
    )


def test_factory_has_independent_identity_and_leaves_ghost_pace_v12_unchanged():
    candidate = create_policy(CHAIN_SURVIVAL_POLICY_ID)
    evidence_gated = create_policy(EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID)
    pace_v12 = create_policy("ghost-pace.v12")

    assert isinstance(candidate, GhostChainSurvivalPolicy)
    assert candidate.policy_id == CHAIN_SURVIVAL_POLICY_ID
    assert isinstance(evidence_gated, EvidenceGatedGhostChainSurvivalPolicy)
    assert evidence_gated.policy_id == EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID
    assert isinstance(pace_v12, GhostPACEPolicy)
    assert pace_v12.policy_id == PACE_POLICY_ID


def test_chain_metadata_and_learning_commit_or_abort_transactionally():
    policy = GhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "committed-a", 0))
    _complete_access(policy, _event(1, 1, "committed-b", 1))
    _finish(policy, 1, 1)

    _complete_access(policy, _event(2, 2, "aborted-a", 0))
    _complete_access(policy, _event(3, 2, "aborted-b", 1))
    _finish(policy, 2, 3, commit=False)

    summary = policy.state_summary()
    assert summary["content_metadata"]["count"] == 2
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 1
    assert summary["pending_chain_count"] == 0


def test_successful_eviction_creates_ghost_and_recall_trains_at_finish():
    policy = GhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "reused"), action="miss_insert")
    _finish(policy, 1, 0)
    policy.on_feedback(ReplayFeedback(1, "evict", True, ("reused",)))

    _complete_access(policy, _event(2, 2, "reused"), action="miss_insert")
    before_finish = policy.state_summary()
    assert before_finish["ghost"]["count"] == 0
    assert before_finish["ghost"]["successful_recall_count"] == 1
    assert before_finish["cohort"]["heat_max"] == 0.0

    _finish(policy, 2, 2)
    after_finish = policy.state_summary()
    assert after_finish["cohort"]["count"] == 1
    assert after_finish["cohort"]["heat_max"] == 0.53125


def test_hits_train_current_cohort_by_request_fraction_and_zero_decays():
    policy = GhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "chain", 0), action="hit")
    _complete_access(
        policy, _event(1, 1, "cold-miss", 1), action="miss_insert"
    )
    _finish(policy, 1, 1)

    assert policy.state_summary()["cohort"]["heat_max"] == 0.265625

    _complete_access(
        policy, _event(2, 2, "chain", 0), action="miss_insert"
    )
    _complete_access(
        policy, _event(3, 2, "another-miss", 1), action="miss_insert"
    )
    _finish(policy, 2, 3)

    assert policy.state_summary()["cohort"]["heat_max"] == 0.138671875


def test_low_pressure_is_hard_lru():
    policy = GhostChainSurvivalPolicy()
    decision = policy.select_victims(
        _context(("lru-first", "later"), pressure=0.20)
    )

    assert decision.logical_content_ids == ("lru-first",)
    assert decision.reason == "chain_survival_low_pressure_hard_lru"


def test_evidence_gate_starts_on_lru_and_activates_after_committed_recall():
    policy = EvidenceGatedGhostChainSurvivalPolicy()
    before = policy.select_victims(
        _context(("lru-first", "later"), pressure=1.0)
    )
    assert before.logical_content_ids == ("lru-first",)
    assert before.reason == "chain_survival_insufficient_ghost_evidence_hard_lru"

    _complete_access(policy, _event(0, 1, "recalled"), action="miss_insert")
    _finish(policy, 1, 0)
    policy.on_feedback(ReplayFeedback(1, "evict", True, ("recalled",)))
    policy.on_access(_event(2, 2, "recalled"))
    policy.on_feedback(ReplayFeedback(2, "evict", True, ("other",)))
    policy.on_feedback(ReplayFeedback(2, "miss_insert", True, ("recalled",)))
    _finish(policy, 2, 2)

    summary = policy.state_summary()["takeover"]
    assert summary["active"] is True
    assert summary["evidence"] == 1.0
    after = policy.select_victims(
        _context(("lru-first", "later"), pressure=1.0)
    )
    assert after.reason == "lowest_chain_heat_then_deepest_position_then_lru"


def test_aborted_chain_does_not_publish_takeover_evidence():
    policy = EvidenceGatedGhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "recalled"), action="miss_insert")
    _finish(policy, 1, 0)
    policy.on_feedback(ReplayFeedback(1, "evict", True, ("recalled",)))
    policy.on_access(_event(2, 2, "recalled"))
    policy.on_feedback(ReplayFeedback(2, "evict", True, ("other",)))
    policy.on_feedback(ReplayFeedback(2, "miss_insert", True, ("recalled",)))
    _finish(policy, 2, 2, commit=False)

    summary = policy.state_summary()["takeover"]
    assert summary["active"] is False
    assert summary["evidence"] == 0.0


def test_high_pressure_mixed_bytes_selects_one_sufficient_victim():
    policy = GhostChainSurvivalPolicy()
    candidates = (
        ResidentCandidate("small", 1, 16, (0,), 0, 1),
        ResidentCandidate("large", 2, 16, (0,), 1, 1),
    )
    base = _context(("small", "large"), pressure=1.0, required=2)
    context = EvictionContext(
        decision_seq=base.decision_seq,
        event_seq=base.event_seq,
        required_free_bytes=base.required_free_bytes,
        capacity_bytes=base.capacity_bytes,
        replay_mode=base.replay_mode,
        resident_set_hash=base.resident_set_hash,
        candidates=candidates,
        candidate_window_truncated=base.candidate_window_truncated,
        pressure_snapshot=base.pressure_snapshot,
    )

    decision = policy.select_victims(context)

    assert decision.logical_content_ids == ("large",)


def test_selection_orders_by_heat_then_depth_then_original_lru():
    policy = GhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "x0", 0))
    _complete_access(policy, _event(1, 1, "x1", 1))
    _finish(policy, 1, 1)
    _complete_access(policy, _event(2, 2, "y0", 0))
    _complete_access(policy, _event(3, 2, "y1", 1))
    _finish(policy, 2, 3)
    policy.on_feedback(ReplayFeedback(4, "evict", True, ("x0", "y0")))
    _complete_access(policy, _event(5, 3, "x0"), action="miss_insert")
    _complete_access(policy, _event(6, 3, "y0"), action="miss_insert")
    _finish(policy, 3, 6)
    policy.on_access(_event(7, 4, "incoming"))

    low_heat = policy.select_victims(
        _context(("x0", "unknown", "x1"), pressure=1.0)
    )
    deeper = policy.select_victims(
        _context(("x0", "y0", "x1"), pressure=1.0)
    )
    lru_tie = policy.select_victims(
        _context(("x0", "y0"), pressure=1.0)
    )

    assert low_heat.logical_content_ids == ("unknown",)
    assert deeper.logical_content_ids == ("x1",)
    assert lru_tie.logical_content_ids == ("x0",)


def test_pending_chain_position_overrides_metadata_and_abort_discards_it():
    policy = GhostChainSurvivalPolicy()
    _complete_access(policy, _event(0, 1, "deep", 3), action="hit")
    policy.on_access(_event(1, 1, "incoming", 4))

    pending = policy.select_victims(
        _context(("lru-first", "deep"), pressure=1.0)
    )
    assert pending.logical_content_ids == ("deep",)

    policy.on_feedback(ReplayFeedback(1, "miss_insert", True, ("incoming",)))
    _finish(policy, 1, 1, commit=False)
    after_abort = policy.select_victims(
        _context(("lru-first", "deep"), pressure=1.0)
    )
    assert after_abort.logical_content_ids == ("lru-first",)


def test_small_lmcache_signal_uses_carry_forward_lru_and_fixed_gate():
    phases = ("learn", "shift", "recall")
    rows = []
    timestamp = 0
    for round_index in range(3):
        for phase in phases:
            timestamp += 1
            rows.append(
                {
                    "timestamp": timestamp,
                    "request_id": f"{phase}-{round_index}",
                    "chunk_size": 16,
                    "prompt_tokens": 64,
                    "chunk_hashes": [
                        f"{phase}-a",
                        f"{phase}-b",
                        f"round-{round_index}",
                        "shared-tail",
                    ],
                    "phase": phase,
                    "scenario": "multi_tenant",
                }
            )
    baseline = build_lmcache_headroom_audit(rows, capacity_blocks=5)

    report = build_chain_survival_signal_lmcache(
        rows,
        capacity_blocks=5,
        baseline_headroom=baseline,
    )

    assert report["identity"]["policy_id"] == CHAIN_SURVIVAL_POLICY_ID
    assert report["baseline"]["lru_replay_run_count"] == 0
    assert report["baseline"]["metrics"] == baseline["results"]["lru"][
        "metrics"
    ]
    assert report["claim_boundary"] == {
        "analysis_only": True,
        "summary_only": True,
        "decision_trace_emitted": False,
        "uses_synthetic_chunk_identity": True,
        "native_performance": False,
        "net_performance": False,
        "goodput": False,
        "heldout": False,
    }
    phase_gate = report["gates"]["required_phase_positive"]
    assert set(phase_gate) == set(phases)
    assert report["gates"]["signal_go"] == (
        report["gates"]["overall_continuous_prefix_gain_pass"]
        and all(phase_gate.values())
    )
    assert report["candidate"]["select_wall_elapsed_ns"]["measurement"] == (
        "wall_elapsed_not_cpu_time"
    )
    assert report["candidate"]["decision_total_wall_elapsed_ns"][
        "sample_count"
    ] == report["candidate"]["decision_count"]
    assert report["same_context_lru_control"]["selector_wall_elapsed_ns"][
        "sample_count"
    ] == report["candidate"]["decision_count"]


def test_lmcache_signal_routes_evidence_gated_policy_identity():
    rows = [
        {
            "timestamp": index,
            "request_id": f"request-{index}",
            "chunk_size": 16,
            "prompt_tokens": 32,
            "chunk_hashes": ["shared", f"tail-{index}"],
            "phase": ("learn", "shift", "recall")[index % 3],
            "scenario": "multi_tenant",
        }
        for index in range(6)
    ]
    baseline = build_lmcache_headroom_audit(rows, capacity_blocks=2)

    report = build_chain_survival_signal_lmcache(
        rows,
        capacity_blocks=2,
        baseline_headroom=baseline,
        policy_id=EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID,
    )

    assert report["identity"]["policy_id"] == (
        EVIDENCE_GATED_CHAIN_SURVIVAL_POLICY_ID
    )
    assert "takeover" in report["candidate"]["state"]


def _cost_profile(block_tokens: int = 16) -> dict:
    def action(p50: float, p95: float) -> dict:
        return {
            "unit": "physical_logical_block",
            "sample_count": 5,
            "p50_us": p50,
            "p95_us": p95,
        }

    return {
        "schema_version": "saver.policy-cost-profile.v2",
        "identity": {
            "commit": "b" * 40,
            "model": "test-model",
            "context": 4096,
            "resource": {"source": "test"},
            "block_tokens": block_tokens,
        },
        "samples_sha256": "c" * 64,
        "actions": {
            "recompute": action(1200.0, 1300.0),
            "cpu_load": action(200.0, 250.0),
            "ssd_load": action(2000.0, 2200.0),
            "ssd_store": action(3000.0, 3300.0),
        },
    }


def test_net_fast_uses_incremental_selector_cost_and_no_lru_replay(monkeypatch):
    rows = [
        {
            "timestamp": index,
            "request_id": f"request-{index}",
            "chunk_size": 16,
            "prompt_tokens": 64,
            "chunk_hashes": ["a", "b", f"round-{index}", "tail"],
            "phase": ("learn", "shift", "recall")[index % 3],
            "scenario": "multi_tenant",
        }
        for index in range(9)
    ]
    baseline = build_lmcache_headroom_audit(rows, capacity_blocks=5)
    signal = build_chain_survival_signal_lmcache(
        rows, capacity_blocks=5, baseline_headroom=baseline
    )
    signal["execution"]["repository"] = {"commit": "a" * 40, "dirty": False}
    signal["baseline"]["workload_quality_calibration_go"] = True
    signal["baseline"]["trace_sha256"] = "d" * 64
    signal["baseline"]["metrics"]["overall"][
        "continuous_prefix_hit_tokens"
    ] = 100
    signal["candidate"]["metrics"]["overall"][
        "continuous_prefix_hit_tokens"
    ] = 200
    signal["candidate"]["fallback_count"] = 0
    signal["gates"]["signal_go"] = True
    signal["candidate"]["select_wall_elapsed_ns"].update(
        total_ns=1_000_000, p95_ns=100_000
    )
    signal["candidate"]["decision_total_wall_elapsed_ns"].update(
        total_ns=2_000_000, p95_ns=200_000
    )
    signal["same_context_lru_control"]["selector_wall_elapsed_ns"].update(
        total_ns=100_000, p95_ns=10_000
    )
    signal["same_context_lru_control"][
        "comparable_decision_total_wall_elapsed_ns"
    ].update(total_ns=1_100_000, p95_ns=100_000)
    monkeypatch.setattr(
        chain_survival_net,
        "_execution_identity",
        lambda argv: {
            "repository": {"commit": "a" * 40, "dirty": False},
            "environment": {"python": "test"},
            "argv": list(argv),
        },
    )

    report = build_chain_survival_net_fast(
        signal,
        _cost_profile(),
        cost_profile_sha256="e" * 64,
    )

    comparison = report["comparison"]
    assert comparison["lru_replay_run_count"] == 0
    assert comparison["delta_continuous_prefix_hit_tokens"] == 100
    assert comparison["incremental_selector_wall_us"] == 900.0
    assert comparison["delta_logical_net_saved_us"] == 5350.0
    assert comparison["decision_total_p95_ratio"] == 2.0
    assert report["gates"]["net_fast_go"] is True
    assert report["claim_boundary"]["native_performance"] is False


def test_net_fast_rejects_mismatched_cost_block_tokens():
    rows = [
        {
            "timestamp": 0,
            "request_id": "request",
            "chunk_size": 16,
            "prompt_tokens": 16,
            "chunk_hashes": ["a"],
            "phase": "learn",
            "scenario": "multi_tenant",
        }
    ]
    baseline = build_lmcache_headroom_audit(rows, capacity_blocks=1)
    signal = build_chain_survival_signal_lmcache(
        rows, capacity_blocks=1, baseline_headroom=baseline
    )

    with pytest.raises(ContractError, match="block_tokens"):
        build_chain_survival_net_fast(
            signal,
            _cost_profile(block_tokens=32),
            cost_profile_sha256="e" * 64,
        )


def test_chain_signal_supports_model_namespaces_with_mixed_block_bytes():
    point = next(
        point
        for point in build_policy_workload_suite().points
        if point.point_id == "agent-model-switch"
    )
    rows = materialize_lookup_rows(point)
    quality = build_workload_quality(rows, build_manifest(point, rows))

    report = build_chain_survival_signal_lmcache(
        rows,
        capacity_blocks=point.resource_pool.capacity_bytes,
        baseline_headroom=quality,
    )

    assert report["input"]["observed_logical_block_bytes"] == [1, 2]
    assert report["candidate"]["decision_count"] > 0
    assert report["candidate"]["fallback_count"] == 0
