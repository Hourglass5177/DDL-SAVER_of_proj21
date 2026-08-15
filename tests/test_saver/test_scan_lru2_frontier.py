from __future__ import annotations

from collections.abc import Iterable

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

_FRONTIER_ROSTER = ("lru", "reuse_prefix", "scan_lru2_frontier")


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


def _frontier_coordinator(
    *, expected_kv_groups: int = 1
) -> SAVERPolicyCoordinator:
    return SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_loss_semantics="physical_hit_cost_v3",
        regret2_third_expert_prior=4.5,
        regret2_experts=_FRONTIER_ROSTER,
        expected_kv_groups=expected_kv_groups,
        expected_recovery_mode="off",
    )


def test_frontier_priority_uses_group_max_second_access() -> None:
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
    plans = index.plans("cpu", 2, lambda _candidate: True)
    assert plans is not None
    lru, reuse = plans

    scan = index.scan_lru2_frontier_plan(
        "cpu", lru, reuse, 2, lambda _candidate: True, 64
    )

    assert scan is not None
    assert scan.logical_content_ids == ("one-shot", "old-multi")
    assert scan.release_units == 2
    assert not hasattr(index, "_scan_lru2_frontier_heaps")
    assert "scan_lru2_frontier_queue_entries" not in index.state_summary()[
        "tiers"
    ]["cpu"]


@pytest.mark.parametrize("tier", ("cpu", "ssd"))
def test_frontier_reads_at_most_64_heads_per_heap_and_keeps_base_plan(
    tier: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = ResidentCandidateIndex()
    for ordinal in range(130):
        index.publish_member(
            tier,
            ordinal,
            0,
            f"{tier}-{ordinal}",
            1,
            ResidentValue(access_count=2, previous_access_step=ordinal),
        )

    legal = lambda candidate: candidate.logical_content_id >= 64
    plans = index.plans(tier, 1, legal)
    assert plans is not None
    lru, reuse = plans
    counts = {"lru": 0, "reuse": 0}
    queues = (
        ("lru", index._lru_heaps[tier]),
        ("reuse", index._value_heaps[tier]),
    )
    for name, queue in queues:
        ordered = queue.iter_ordered

        def counted(
            ordered=ordered, name=name
        ) -> Iterable[tuple[object, int, object]]:
            for item in ordered():
                counts[name] += 1
                yield item

        monkeypatch.setattr(queue, "iter_ordered", counted)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("frontier must not snapshot the resident table")

    monkeypatch.setattr(index, "snapshot_legal", unexpected)
    scan = index.scan_lru2_frontier_plan(
        tier, lru, reuse, 1, legal, 64
    )

    assert counts == {"lru": 64, "reuse": 64}
    assert scan is not None
    assert scan.logical_content_ids == (64,)


def test_real_touch_shifts_previous_access_step() -> None:
    coordinator = _frontier_coordinator()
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


@pytest.mark.parametrize("tier", (Tier.CPU, Tier.SSD))
def test_indexed_frontier_is_strict_new_and_probes_only_selected_members(
    tier: Tier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _frontier_coordinator()
    keys = tuple(_key(index) for index in range(1, 7))
    features = (
        (2, 5, 10, 0),
        (2, 5, 20, 16),
        (2, 0, 30, 160),
        (2, 0, 40, 144),
        (1, 0, 0, 0),
        (2, 4, 50, 32),
    )
    for key, (accesses, reuse, previous, token_start) in zip(keys, features):
        state = coordinator._state(key)
        state.access_count = accesses
        state.reuse_count = reuse
        state.previous_access_step = previous
        state.token_start = token_start
        if tier is Tier.CPU:
            coordinator.mark_cpu_resident(key, True)
        else:
            coordinator.observe_ssd_resident(key)

    fallback_calls = 0
    original = coordinator._fallback_snapshot

    def counted_fallback(tier_name, physical_keys, request_id):
        nonlocal fallback_calls
        fallback_calls += 1
        return original(tier_name, physical_keys, request_id)

    monkeypatch.setattr(coordinator, "_fallback_snapshot", counted_fallback)
    result = coordinator.select_indexed_regret2_eviction(
        2,
        tier=tier,
        request_id=f"indexed-frontier-{tier.name.lower()}",
        legal=lambda _candidate: True,
    )

    assert result is not None and result[1] is not None
    assert result[0] == keys[:2]
    assert coordinator.regret2_engine is not None
    selected = coordinator.regret2_engine._selected[result[1]]
    scan = next(
        plan
        for plan in selected.erc_shadow_plans
        if plan.expert == "scan_lru2_frontier"
    )
    assert scan.logical_content_ids == (
        coordinator.content_id(keys[4]),
        coordinator.content_id(keys[0]),
    )
    assert fallback_calls == 5
    tier_name = tier.name.lower()
    assert coordinator._scan_lru2_frontier_plan_stats[
        (tier_name, f"{tier_name}_indexed")
    ] == {
        "opportunities": 1,
        "available": 1,
        "strict_new": 1,
        "selected": 0,
    }
    summary = coordinator.native_run_telemetry_summary()
    assert summary["scan_lru2_frontier_plans"][
        f"{tier_name}:{tier_name}_indexed"
    ]["strict_new"] == 1


def test_gpu_frontier_uses_full_window_exact_groups_and_last_copy_partition() -> None:
    coordinator = _frontier_coordinator(expected_kv_groups=2)
    keys = tuple(
        _key(content, group)
        for content in range(32)
        for group in range(2)
    )
    for content in range(32):
        for group in range(2):
            state = coordinator._state(_key(content, group))
            state.access_count = 1 if content in {10, 11} else 2
            state.previous_access_step = 100 + content
            state.token_start = content * 16
    for group in range(2):
        coordinator.mark_cpu_resident(_key(0, group), True)

    result = coordinator.select_regret2_eviction(
        keys,
        6,
        tier=Tier.GPU,
        request_id="gpu-frontier",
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
    plans = {plan.expert: plan for plan in selected.erc_shadow_plans}
    scan = plans["scan_lru2_frontier"]
    base_union = set(plans["lru"].logical_content_ids) | set(
        plans["reuse_prefix"].logical_content_ids
    )
    assert scan.total_release_units == 6
    assert scan.release_units == (2, 2, 2)
    assert set(scan.logical_content_ids) == {
        coordinator.content_id(_key(0, 0)),
        coordinator.content_id(_key(10, 0)),
        coordinator.content_id(_key(11, 0)),
    }
    assert set(scan.logical_content_ids) - base_union
    assert coordinator._scan_lru2_frontier_plan_stats[
        ("gpu", "gpu_native")
    ]["strict_new"] == 1


def test_frontier_shadow_preserves_live_base_and_updates_only_third_pairs() -> None:
    two = Regret2Engine(loss_semantics="physical_hit_cost_v3")
    three = Regret2Engine(
        loss_semantics="physical_hit_cost_v3",
        experts=_FRONTIER_ROSTER,
    )
    base = (
        _plan("lru", b"lru", 1),
        _plan("reuse_prefix", b"reuse", 2),
    )
    shadow = (*base, _plan("scan_lru2_frontier", b"frontier", 3))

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
        "frontier-feedback",
        b"frontier",
        source="gpu_primary",
        cost=0.0,
        epoch=3,
        access_tier="gpu",
    ) == 1
    assert three.finish_request(
        "frontier-feedback", commit_allowed=True
    ).feedback_updates == 0
    tier = three.state_summary()["tiers"]["gpu"]
    assert tier["scores"] == (0.0, 0.0, 0.0)
    assert tier["paired_advantage_updates"] == {
        "base_v2_reuse_over_lru": 0,
        "third_active_over_lru": 1,
        "third_active_over_reuse": 1,
    }
