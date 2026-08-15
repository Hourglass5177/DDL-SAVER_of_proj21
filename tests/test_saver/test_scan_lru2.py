from __future__ import annotations

import pytest

from src.integration.vllm.offloading.policy import (
    SAVERPolicyCoordinator,
    Tier,
)
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
)

_SCAN_ROSTER = ("lru", "reuse_prefix", "scan_lru2")


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _plan(expert: str, content: bytes, epoch: int) -> Regret2Plan:
    return Regret2Plan(
        expert=expert,
        logical_content_ids=(content,),
        release_units=(1,),
        residency_epochs=(epoch,),
        fallback_sources=("cpu_primary",),
        fallback_costs=(0.2,),
    )


def _scan_coordinator(*, expected_kv_groups: int = 1) -> SAVERPolicyCoordinator:
    return SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_loss_semantics="physical_hit_cost_v3",
        regret2_third_expert_prior=4.5,
        regret2_experts=_SCAN_ROSTER,
        expected_kv_groups=expected_kv_groups,
        expected_recovery_mode="off",
    )


def test_scan_lru2_priority_uses_group_max_second_access() -> None:
    grouped = ResidentCandidateIndex()
    grouped.publish_member(
        "cpu",
        "grouped",
        0,
        "grouped-0",
        2,
        ResidentValue(access_count=1, previous_access_step=3),
    )
    grouped.publish_member(
        "cpu",
        "grouped",
        1,
        "grouped-1",
        2,
        ResidentValue(access_count=3, previous_access_step=17),
    )
    snapshot = grouped.snapshot_legal("cpu", lambda _candidate: True)
    assert snapshot[0].value.access_count == 3
    assert snapshot[0].value.previous_access_step == 17

    index = ResidentCandidateIndex()
    values = {
        "old-multi": ResidentValue(
            access_count=2,
            reuse_count=1,
            previous_access_step=1,
            token_start=0,
        ),
        "new-multi": ResidentValue(
            access_count=2,
            reuse_count=1,
            previous_access_step=20,
            token_start=16,
        ),
        "one-shot": ResidentValue(access_count=1, token_start=32),
        "reuse-tail": ResidentValue(
            access_count=2,
            reuse_count=1,
            previous_access_step=40,
            token_start=64,
        ),
    }
    for content_id, value in values.items():
        index.publish_member(
            "cpu", content_id, 0, f"{content_id}-key", 1, value
        )
    lru = index.plan("cpu", "lru", 2, lambda _candidate: True)
    reuse = index.plan("cpu", "reuse_prefix", 2, lambda _candidate: True)
    assert lru is not None and reuse is not None
    assert lru.logical_content_ids == ("old-multi", "new-multi")
    assert reuse.logical_content_ids == ("one-shot", "reuse-tail")

    scan = index.scan_lru2_plan(lru, reuse, 2)
    assert scan is not None
    assert scan.logical_content_ids == ("one-shot", "old-multi")
    assert scan.release_units == 2
    assert not hasattr(index, "_scan_lru2_heaps")
    assert "scan_lru2_queue_entries" not in index.state_summary()["tiers"][
        "cpu"
    ]


def test_real_touch_shifts_previous_access_step() -> None:
    coordinator = _scan_coordinator()
    key = _key(1)

    coordinator.touch((key,))
    state = coordinator._state(key)
    assert (state.access_count, state.previous_access_step, state.last_access_step) == (
        1,
        0,
        1,
    )

    coordinator.touch((key,))
    assert (state.access_count, state.previous_access_step, state.last_access_step) == (
        2,
        1,
        2,
    )


def test_indexed_scan_plan_is_strict_new_and_reuses_base_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _scan_coordinator()
    keys = tuple(_key(index) for index in range(1, 6))
    features = (
        (2, 1, 1, 0),
        (2, 1, 20, 16),
        (1, 0, 0, 32),
        (2, 1, 40, 64),
        (5, 5, 0, 80),
    )
    for key, (accesses, reuse, previous, token_start) in zip(keys, features):
        state = coordinator._state(key)
        state.access_count = accesses
        state.reuse_count = reuse
        state.previous_access_step = previous
        state.token_start = token_start
        coordinator.mark_cpu_resident(key, True)

    fallback_calls = 0
    original = coordinator._fallback_snapshot

    def counted_fallback(tier, physical_keys, request_id):
        nonlocal fallback_calls
        fallback_calls += 1
        return original(tier, physical_keys, request_id)

    monkeypatch.setattr(coordinator, "_fallback_snapshot", counted_fallback)
    result = coordinator.select_indexed_regret2_eviction(
        2,
        tier=Tier.CPU,
        request_id="indexed-scan",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert result[0] == keys[:2]
    assert result[1] is not None
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.has_erc_shadow(result[1])
    selected = coordinator.regret2_engine._selected[result[1]]
    scan = next(
        plan for plan in selected.erc_shadow_plans if plan.expert == "scan_lru2"
    )
    assert scan.logical_content_ids == (
        coordinator.content_id(keys[2]),
        coordinator.content_id(keys[0]),
    )
    assert coordinator.content_id(keys[4]) not in scan.logical_content_ids
    assert fallback_calls == 4
    assert coordinator._scan_lru2_plan_stats[("cpu", "cpu_indexed")] == {
        "opportunities": 1,
        "available": 1,
        "strict_new": 1,
        "selected": 0,
    }


def test_gpu_64_window_keeps_complete_groups_exact_and_partitioned() -> None:
    coordinator = _scan_coordinator(expected_kv_groups=2)
    keys = tuple(
        _key(content, group)
        for content in range(32)
        for group in range(2)
    )
    for content in range(32):
        for group in range(2):
            key = _key(content, group)
            coordinator._state(key).token_start = content * 16
    for group in range(2):
        coordinator.mark_cpu_resident(_key(0, group), True)

    result = coordinator.select_regret2_eviction(
        keys,
        6,
        tier=Tier.GPU,
        request_id="gpu-window",
        preserve_last_copy=True,
    )

    assert result is not None and result[1] is not None
    assert len(result[0]) == 6
    selected_groups = coordinator._complete_regret2_groups(result[0])
    assert len(selected_groups) == 3
    assert all(group.release_units == 2 for group in selected_groups)
    assert sum(key in {_key(0, 0), _key(0, 1)} for key in result[0]) == 2

    assert coordinator.regret2_engine is not None
    selected = coordinator.regret2_engine._selected[result[1]]
    scan = next(
        plan
        for plan in selected.erc_shadow_plans
        if plan.expert == "scan_lru2"
    )
    assert scan.total_release_units == 6
    assert scan.release_units == (2, 2, 2)
    assert coordinator.content_id(_key(0, 0)) in scan.logical_content_ids


def test_scan_shadow_preserves_live_base_and_updates_only_third_pairs() -> None:
    two = Regret2Engine(loss_semantics="physical_hit_cost_v3")
    three = Regret2Engine(
        loss_semantics="physical_hit_cost_v3",
        experts=_SCAN_ROSTER,
    )
    base = (
        _plan("lru", b"lru", 1),
        _plan("reuse_prefix", b"reuse", 2),
    )
    shadow = (*base, _plan("scan_lru2", b"scan", 3))

    two_decision = two.select("gpu", "two-action", base)
    three_decision = three.select(
        "gpu",
        "three-action",
        base,
        erc_shadow_plans=shadow,
    )
    assert two_decision is not None and three_decision is not None
    assert three_decision.expert == two_decision.expert == "lru"
    for engine, request_id, decision in (
        (two, "two-action", two_decision),
        (three, "three-action", three_decision),
    ):
        assert engine.close_applied(
            decision.token,
            decision.plan.logical_content_ids,
            decision.plan.release_units,
        )
        engine.finish_request(request_id, commit_allowed=True)

    two_summary = two.state_summary()
    three_summary = three.state_summary()
    assert three_summary["tiers"]["gpu"]["scores"][:2] == two_summary[
        "tiers"
    ]["gpu"]["scores"]
    assert three_summary["tiers"]["gpu"]["selections"][:2] == two_summary[
        "tiers"
    ]["gpu"]["selections"]
    assert three_summary["candidate_refs"] == two_summary["candidate_refs"]
    assert three_summary["feedback_delay"] == two_summary["feedback_delay"]

    assert three.observe_access(
        "scan-feedback",
        b"scan",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    assert three.finish_request(
        "scan-feedback", commit_allowed=True
    ).feedback_updates == 0
    tier = three.state_summary()["tiers"]["gpu"]
    assert tier["scores"] == (0.0, 0.0, 0.0)
    assert tier["paired_advantage_updates"] == {
        "base_v2_reuse_over_lru": 0,
        "third_active_over_lru": 1,
        "third_active_over_reuse": 1,
    }


def test_scan_third_uses_conservative_takeover_budget() -> None:
    engine = Regret2Engine(experts=_SCAN_ROSTER)
    plans = (
        _plan("lru", b"lru", 1),
        _plan("reuse_prefix", b"reuse", 2),
        _plan("scan_lru2", b"scan", 3),
    )

    before = engine.select("gpu", "before", plans)
    assert before is not None and before.expert == "lru"
    assert engine.discard(before.token)

    engine._paired_advantages["gpu"]["third_active_over_lru"] = 1.1
    after = engine.select("gpu", "after", plans)
    assert after is not None and after.expert == "scan_lru2"
