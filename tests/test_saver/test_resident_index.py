from __future__ import annotations

import pytest

from src.integration.vllm.offloading.policy import (
    SAVERPolicyCoordinator,
    Tier,
)
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentCandidatePlan,
    ResidentValue,
)


def _offload_key(content: int, group: int) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _publish_group(
    index: ResidentCandidateIndex,
    content: str,
    reuse_count: int,
) -> None:
    for group_index in range(2):
        index.publish_member(
            "cpu",
            content,
            group_index,
            f"{content}-{group_index}",
            2,
            ResidentValue(reuse_count=reuse_count),
        )


def _plan_signature(
    plan: ResidentCandidatePlan,
) -> tuple[tuple[object, tuple[object, ...], ResidentValue, int], ...]:
    return tuple(
        (
            candidate.logical_content_id,
            candidate.physical_keys,
            candidate.value,
            candidate.residency_epoch,
        )
        for candidate in plan.candidates
    )


def test_coordinator_touch_refreshes_and_publishes_group_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="regret2",
    )
    keys = (_offload_key(1, 0), _offload_key(1, 1))
    for group_index, key in enumerate(keys):
        coordinator.mark_cpu_resident(key, True)
        state = coordinator._states[key]
        state.reuse_count = group_index + 2
        state.finished_owners = group_index + 1
        state.token_start = (group_index + 1) * 16
        state.last_access_step = group_index + 4

    index = coordinator.resident_candidates
    content = coordinator.content_id(keys[0])
    event_before = index.event_sequence
    epoch_before = index.residency_epoch("cpu", content)
    publish_calls: list[bytes] = []
    publish_priority = index._publish_priority

    def record_publish(tier, logical_content_id, group) -> None:
        publish_calls.append(logical_content_id)
        publish_priority(tier, logical_content_id, group)

    monkeypatch.setattr(index, "_publish_priority", record_publish)

    coordinator.touch_resident(Tier.CPU, keys)

    assert index.event_sequence == event_before + 1
    assert publish_calls == [content]
    plan = index.plan("cpu", "lru", 2, lambda _candidate: True)
    assert plan is not None
    assert len(plan.candidates) == 1
    candidate = plan.candidates[0]
    assert candidate.event_sequence == event_before + 1
    assert candidate.lru_event == event_before + 1
    assert candidate.residency_epoch == epoch_before
    assert candidate.value == ResidentValue(
        reuse_count=5,
        request_seen_count=3,
        token_start=32,
        last_access_step=5,
    )
    assert index.state_summary()["tiers"]["cpu"] == {
        "member_groups": 1,
        "complete_groups": 1,
        "lru_queue_entries": 1,
        "value_queue_entries": 1,
    }


def test_batch_touch_aggregates_multiple_groups_in_first_content_order() -> None:
    index = ResidentCandidateIndex()
    _publish_group(index, "alpha", 0)
    _publish_group(index, "beta", 0)
    event_before = index.event_sequence
    epochs_before = {
        content: index.residency_epoch("cpu", content)
        for content in ("alpha", "beta")
    }

    index.refresh_and_touch(
        "cpu",
        (
            ("beta", 1, ResidentValue(4, 1, 16, 10)),
            ("alpha", 0, ResidentValue(1, 2, 32, 20)),
            ("beta", 0, ResidentValue(3, 5, 48, 8)),
            ("alpha", 1, ResidentValue(2, 4, 64, 12)),
        ),
    )

    assert index.event_sequence == event_before + 2
    lru = index.plan("cpu", "lru", 4, lambda _candidate: True)
    value = index.plan("cpu", "reuse_prefix", 4, lambda _candidate: True)
    assert lru is not None
    assert value is not None
    assert lru.logical_content_ids == ("beta", "alpha")
    assert value.logical_content_ids == ("alpha", "beta")
    candidates = {
        candidate.logical_content_id: candidate for candidate in lru.candidates
    }
    assert candidates["beta"].value == ResidentValue(7, 6, 48, 10)
    assert candidates["alpha"].value == ResidentValue(3, 6, 64, 20)
    assert candidates["beta"].physical_keys == ("beta-0", "beta-1")
    assert candidates["alpha"].physical_keys == ("alpha-0", "alpha-1")
    assert candidates["beta"].residency_epoch == epochs_before["beta"]
    assert candidates["alpha"].residency_epoch == epochs_before["alpha"]
    assert candidates["beta"].lru_event == event_before + 1
    assert candidates["alpha"].lru_event == event_before + 2


def test_batch_touch_updates_incomplete_group_without_publishing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = ResidentCandidateIndex()
    index.publish_member(
        "cpu",
        "partial",
        0,
        "partial-0",
        2,
        ResidentValue(reuse_count=1),
    )
    event_before = index.event_sequence
    publish_calls: list[str] = []
    publish_priority = index._publish_priority

    def record_publish(tier, logical_content_id, group) -> None:
        publish_calls.append(logical_content_id)
        publish_priority(tier, logical_content_id, group)

    monkeypatch.setattr(index, "_publish_priority", record_publish)

    index.refresh_and_touch(
        "cpu",
        (
            ("partial", 0, ResidentValue(reuse_count=2)),
            ("partial", 0, ResidentValue(reuse_count=7)),
        ),
    )

    group = index._groups["cpu"]["partial"]
    assert index.event_sequence == event_before + 1
    assert group.version == event_before + 1
    assert group.lru_event == 0
    assert group.values[0] == ResidentValue(reuse_count=7)
    assert publish_calls == []
    assert index.plan("cpu", "lru", 1, lambda _candidate: True) is None
    assert index.plan("cpu", "reuse_prefix", 1, lambda _candidate: True) is None
    assert index.state_summary()["tiers"]["cpu"] == {
        "member_groups": 1,
        "complete_groups": 0,
        "lru_queue_entries": 0,
        "value_queue_entries": 0,
    }


def test_batch_touch_plans_match_sequential_refresh_then_touch() -> None:
    batched = ResidentCandidateIndex()
    sequential = ResidentCandidateIndex()
    for index in (batched, sequential):
        for content, reuse_count in (
            ("a", 5),
            ("b", 4),
            ("c", 3),
            ("d", 1),
        ):
            _publish_group(index, content, reuse_count)
    updates: tuple[tuple[str, int, ResidentValue], ...] = (
        ("c", 1, ResidentValue(2, 1, 48, 9)),
        ("b", 0, ResidentValue(0, 1, 16, 7)),
        ("c", 0, ResidentValue(2, 1, 32, 8)),
        ("b", 1, ResidentValue(1, 1, 64, 10)),
    )
    event_before = batched.event_sequence

    batched.refresh_and_touch("cpu", updates)
    for content, group_index, value in updates:
        sequential.refresh_member("cpu", content, group_index, value)
    touched_contents = dict.fromkeys(content for content, _index, _value in updates)
    for content in touched_contents:
        sequential.touch("cpu", content)

    assert batched.event_sequence == event_before + 2
    assert sequential.event_sequence == event_before + len(updates) + 2
    for expert, expected_contents in (
        ("lru", ("a", "d", "c")),
        ("reuse_prefix", ("b", "d", "c")),
    ):
        batched_plan = batched.plan(
            "cpu", expert, 6, lambda _candidate: True
        )
        sequential_plan = sequential.plan(
            "cpu", expert, 6, lambda _candidate: True
        )
        assert batched_plan is not None
        assert sequential_plan is not None
        assert batched_plan.logical_content_ids == expected_contents
        assert _plan_signature(batched_plan) == _plan_signature(
            sequential_plan
        )
