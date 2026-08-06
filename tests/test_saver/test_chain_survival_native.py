from __future__ import annotations

from experiments.policy_replay.chain_survival import (
    EvidenceGatedGhostChainSurvivalPolicy,
)
from experiments.policy_replay.replay import (
    PRODUCTION_BOUNDED,
    EvictionContext,
    PolicyAccessEvent,
    PressureSnapshot,
    ReplayFeedback,
    ResidentCandidate,
)
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from src.saver.engine.chain_survival import (
    CHAIN_SURVIVAL_CANDIDATE_WINDOW,
    ChainSurvivalCandidate,
    ChainSurvivalEvictionGroup,
    EvidenceGatedChainSurvivalEngine,
)
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus


def _group(content: str, groups: int = 1) -> ChainSurvivalEvictionGroup:
    keys = tuple(f"{content}:g{index}" for index in range(groups))
    return ChainSurvivalEvictionGroup(
        content,
        keys,
        groups,
        groups,
        tuple(range(groups)),
    )


def _activate_takeover(engine: EvidenceGatedChainSurvivalEngine) -> None:
    engine.begin_chain(1)
    engine.stage_access(1, "recalled", 0, 1)
    engine.complete_access(1, "recalled", reused=False)
    engine.finish_chain(1, commit_allowed=True)

    engine.begin_chain(2)
    engine.stage_access(2, "recalled", 0, 1)
    group = _group("recalled")
    assert engine.close_eviction_decision(2, (group,), group.physical_keys) == 1
    assert engine.complete_access(2, "recalled", reused=False) is True
    engine.finish_chain(2, commit_allowed=True)
    assert engine.state_summary()["takeover"]["active"] is True


def _native_key(content: bytes, group: int) -> bytes:
    return content + group.to_bytes(4, "big")


def _status(block_id: int) -> BlockStatus:
    status = BlockStatus(block_id)
    status.ref_cnt = 0
    return status


def _replay_event(
    generation: int, content_id: str, *, groups: int = 2
) -> PolicyAccessEvent:
    return PolicyAccessEvent(
        generation,
        generation,
        content_id,
        0,
        16,
        tuple(range(groups)),
        groups,
        generation,
    )


def _replay_context(content_ids: tuple[str, ...]) -> EvictionContext:
    return EvictionContext(
        decision_seq=0,
        event_seq=10,
        required_free_bytes=2,
        capacity_bytes=4,
        replay_mode=PRODUCTION_BOUNDED,
        resident_set_hash="native-parity",
        candidates=tuple(
            ResidentCandidate(content_id, 2, 16, (0, 1), index, 1)
            for index, content_id in enumerate(content_ids)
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
            resident_bytes=4,
            capacity_bytes=4,
            source="test",
            scope="test",
        ),
    )


def test_chain_core_commits_only_complete_ready_and_aborts_transactionally():
    engine = EvidenceGatedChainSurvivalEngine()
    engine.begin_chain(1)
    engine.stage_access(1, "ready", 0, 1)
    engine.stage_access(1, "not-ready", 1, 1)
    engine.complete_access(1, "ready", reused=True)
    assert engine.finish_chain(1, commit_allowed=True) is True

    engine.begin_chain(2)
    engine.stage_access(2, "aborted", 0, 1)
    engine.complete_access(2, "aborted", reused=True)
    assert engine.abort_chain(2) is False

    summary = engine.state_summary()
    assert summary["content_metadata"]["count"] == 1
    assert summary["cohort"]["count"] == 1
    assert summary["committed_chain_count"] == 1
    assert summary["aborted_chain_count"] == 1


def test_production_chain_stages_gpu_local_touch_without_external_lookup():
    content = b"g" * 32
    keys = [_native_key(content, group) for group in range(2)]
    production = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="chain",
    )

    production.begin_request("gpu-local")
    production.touch(keys, "gpu-local")
    production.finish_request("gpu-local")

    summary = production.eviction_engine.state_summary()
    assert summary["content_metadata"]["count"] == 1
    assert summary["committed_chain_count"] == 1
    assert summary["pending_chain_count"] == 0


def test_chain_core_requires_exact_actual_complete_group_for_ghost():
    engine = EvidenceGatedChainSurvivalEngine()
    candidate = ChainSurvivalCandidate("lru", ("lru:g0",), 1)
    low_pressure = engine.select_victims((candidate,), 1, pressure=0.2)
    no_evidence = engine.select_victims((candidate,), 1, pressure=1.0)
    assert low_pressure.lru_fallback is True
    assert low_pressure.reason == "chain_survival_low_pressure_hard_lru"
    assert no_evidence.lru_fallback is True
    assert no_evidence.reason == (
        "chain_survival_insufficient_ghost_evidence_hard_lru"
    )
    group = _group("victim", groups=2)

    assert engine.close_eviction_decision(None, (group,), group.physical_keys[:1]) == 0
    assert engine.state_summary()["ghost"]["count"] == 0
    assert engine.close_eviction_decision(None, (group,), group.physical_keys) == 1
    assert engine.state_summary()["ghost"]["count"] == 1

    incomplete = ChainSurvivalEvictionGroup(
        "partial", ("partial:g0",), 1, 2, (0,)
    )
    assert engine.close_eviction_decision(None, (incomplete,), ("partial:g0",)) == 0
    assert engine.state_summary()["ghost"]["count"] == 1


def test_chain_core_limits_ranking_to_oldest_64_and_rejects_partial_groups():
    engine = EvidenceGatedChainSurvivalEngine()
    _activate_takeover(engine)
    engine.begin_chain(3)
    for position in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW):
        content_id = f"hot-{position}"
        engine.stage_access(3, content_id, position, 1)
        engine.complete_access(3, content_id, reused=True)
    engine.finish_chain(3, commit_allowed=True)

    candidates = tuple(
        ChainSurvivalCandidate(
            f"hot-{index}",
            (f"hot-{index}:g0",),
            1,
            1,
            (0,),
        )
        for index in range(CHAIN_SURVIVAL_CANDIDATE_WINDOW)
    ) + (
        ChainSurvivalCandidate("outside-cold", ("outside-cold:g0",), 1),
    )
    decision = engine.select_victims(
        candidates, 1, pressure=1.0, generation=3
    )
    assert decision.logical_content_ids == ("hot-63",)
    assert "outside-cold" not in decision.logical_content_ids

    partial = ChainSurvivalCandidate(
        "partial", ("partial:g0",), 1, 2, (0,)
    )
    fallback = engine.select_victims((partial,), 1, pressure=1.0)
    assert fallback.lru_fallback is True
    assert fallback.reason == "chain_survival_multi_victim_hard_lru"

    full_window = engine.select_victims(
        candidates, CHAIN_SURVIVAL_CANDIDATE_WINDOW, pressure=1.0
    )
    outside_required = engine.select_victims(
        candidates, CHAIN_SURVIVAL_CANDIDATE_WINDOW + 1, pressure=1.0
    )
    assert len(full_window.logical_content_ids) == CHAIN_SURVIVAL_CANDIDATE_WINDOW
    assert len(full_window.physical_keys) == CHAIN_SURVIVAL_CANDIDATE_WINDOW
    assert "outside-cold" not in full_window.logical_content_ids
    assert outside_required.lru_fallback is True


def test_chain_core_accumulates_ranked_complete_groups_for_multi_victim():
    engine = EvidenceGatedChainSurvivalEngine()
    _activate_takeover(engine)
    candidates = (
        ChainSurvivalCandidate("lru-a", ("a:g0",), 1),
        ChainSurvivalCandidate(
            "complete-b",
            ("b:g0", "b:g1"),
            2,
            2,
            (0, 1),
        ),
        ChainSurvivalCandidate("lru-c", ("c:g0",), 1),
    )

    decision = engine.select_victims(candidates, 3, pressure=1.0)

    assert decision.lru_fallback is False
    assert decision.logical_content_ids == ("lru-a", "complete-b")
    assert decision.physical_keys == ("a:g0", "b:g0", "b:g1")

    incomplete = ChainSurvivalCandidate(
        "partial", ("partial:g0",), 1, 2, (0,)
    )
    insufficient = engine.select_victims(
        (candidates[1], incomplete), 3, pressure=1.0
    )
    assert insufficient.lru_fallback is True
    assert insufficient.logical_content_ids == ()
    assert insufficient.physical_keys == ()


def test_replay_and_production_adapters_match_victim_and_core_state():
    hot = b"h" * 32
    cold = b"c" * 32
    hot_keys = [_native_key(hot, group) for group in range(2)]
    cold_keys = [_native_key(cold, group) for group in range(2)]
    hot_id = hot.hex()
    cold_id = cold.hex()

    replay = EvidenceGatedGhostChainSurvivalPolicy()
    first = _replay_event(1, hot_id)
    replay.on_access(first)
    replay.on_feedback(ReplayFeedback(1, "miss_insert", True, (hot_id,)))
    replay.finish_chain(1, event_seq=1, commit_allowed=True)
    assert replay.select_victims(_replay_context((hot_id,))).logical_content_ids == (
        hot_id,
    )
    replay.on_access(_replay_event(2, hot_id))
    replay.on_feedback(ReplayFeedback(2, "evict", True, (hot_id,)))
    replay.on_feedback(ReplayFeedback(2, "miss_insert", True, (hot_id,)))
    replay.finish_chain(2, event_seq=2, commit_allowed=True)

    production = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="chain",
    )
    production.observe_request(hot_keys, "past", 16)
    production.touch(hot_keys, "past")
    production.finish_request("past")
    cache = SAVERAdvisoryCachePolicy(4, production)
    for block_id, key in enumerate(hot_keys):
        cache.insert(key, _status(block_id))
    production.observe_request(hot_keys, "recall", 16)
    assert cache.evict(2, set()) is not None
    production.touch(hot_keys, "recall")
    production.finish_request("recall")

    interleaved = [hot_keys[0], cold_keys[0], hot_keys[1], cold_keys[1]]
    native_selected = production.rank_eviction_candidates(
        [(key, _status(index + 10)) for index, key in enumerate(interleaved)],
        2,
    )
    replay_selected = replay.select_victims(
        _replay_context((hot_id, cold_id))
    ).logical_content_ids

    assert native_selected == cold_keys
    assert replay_selected == (cold_id,)
    assert production.eviction_engine.state_summary() == replay.state_summary()
