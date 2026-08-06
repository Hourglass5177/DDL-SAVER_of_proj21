"""Focused CPU-only Fast for the production chain TierJoint store path."""

from __future__ import annotations

import pytest

from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
)
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from src.saver.engine.tier_joint import TIER_JOINT_CHAIN_SURVIVAL_IDENTITY


CAPACITY = 455


def _key(index: int) -> bytes:
    return int(index).to_bytes(16, "big") + (0).to_bytes(4, "big")


class _Metrics:
    def __init__(self, mode: str = "summary") -> None:
        self.mode = mode
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def _full_manager(
    *, policy_mode: str = "lru", metrics_mode: str = "summary"
) -> tuple[
    SAVERPrimaryTierOffloadingManager,
    list[bytes],
    list[bytes],
    list[bytes],
    list[bytes],
]:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode=policy_mode,
        metrics_mode="summary",
    )
    policy = SAVERAdvisoryCachePolicy(CAPACITY, coordinator)
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._hash_block_size = 16
    manager._policy_mode = policy_mode
    manager._admission_enabled = False
    manager._coordinator = coordinator
    manager._policy = policy
    manager._metrics = _Metrics(metrics_mode)
    manager._num_blocks = CAPACITY
    manager._num_allocated_blocks = CAPACITY
    manager._free_list = []
    manager.counts = None
    manager.events = None
    manager.medium = CPULoadStoreSpec.medium()
    manager._recent_store_blocks = 0
    manager._backing_burst_ewma = 0.0
    manager._backing_group_defer_signature = None
    manager._tier_joint_plan_seq = 0

    high_value_a = [_key(index) for index in range(25)]
    low_value_victims = [_key(index) for index in range(25, 45)]
    pinned = [_key(index) for index in range(45, CAPACITY)]
    incoming = [_key(index) for index in range(CAPACITY, CAPACITY + 25)]

    # Give A two completed accesses before inserting it at the oldest LRU
    # positions.  The other eligible residents have no request evidence.
    for generation in range(2):
        req_id = f"a-history-{generation}"
        coordinator.observe_request(high_value_a, req_id, 16)
        coordinator.touch(high_value_a, req_id)
        coordinator.finish_request(req_id)

    for block_id, key in enumerate(
        [*high_value_a, *low_value_victims, *pinned]
    ):
        status = BlockStatus(block_id)
        # Physical entry 64 is deliberately lower-value and evictable, but it
        # sits immediately beyond TierJoint's oldest-64 resident scan window.
        status.ref_cnt = 0 if block_id < 45 or block_id == 64 else 1
        policy.insert(key, status)
    return manager, high_value_a, low_value_victims, pinned, incoming


def _continuous_hits(
    manager: SAVERPrimaryTierOffloadingManager,
    keys: list[bytes],
    req_id: str,
) -> int:
    context = ReqContext(req_id)
    hits = 0
    for key in keys:
        if manager.lookup(key, context) is not True:
            break
        hits += 1
    return hits


def test_tier_joint_full_455_drops_suffix_and_preserves_more_of_next_a():
    baseline, baseline_a, _baseline_cold, _pinned, baseline_incoming = (
        _full_manager()
    )
    baseline_result = baseline.prepare_store(
        baseline_incoming,
        ReqContext("baseline-incoming"),
    )
    assert baseline_result is not None
    assert len(baseline_result.keys_to_store) == 25
    assert baseline_result.evicted_keys == baseline_a
    assert not any(
        event.startswith("tier_joint_store_plan")
        for event, _fields in baseline._metrics.events
    )
    baseline.complete_store(
        baseline_result.keys_to_store,
        ReqContext("baseline-incoming"),
    )

    joint, joint_a, joint_cold, _pinned, joint_incoming = _full_manager(
        policy_mode="chain",
        metrics_mode="diagnostic",
    )
    closed: list[tuple[tuple[bytes, ...], tuple[bytes, ...]]] = []
    original_close = joint._coordinator.record_eviction_decision_closed

    def record_close(*, decision_id, selected, applied):
        closed.append((tuple(selected), tuple(applied)))
        return original_close(
            decision_id=decision_id,
            selected=selected,
            applied=applied,
        )

    joint._coordinator.record_eviction_decision_closed = record_close
    joint_result = joint.prepare_store(
        joint_incoming,
        ReqContext("joint-incoming"),
    )
    assert joint_result is not None

    # The offered 25-block suffix is cut only at a logical-group boundary.
    assert joint_result.keys_to_store == joint_incoming[:20]
    assert len(joint_incoming) - len(joint_result.keys_to_store) == 5
    assert joint_result.evicted_keys == joint_cold
    assert joint_result.evicted_keys != baseline_result.evicted_keys
    assert _key(64) not in joint_result.evicted_keys
    assert joint._policy.get(_key(64)) is not None
    assert all(
        joint._policy.get(key) is not None for key in joint_result.keys_to_store
    )
    assert joint._policy._pending_tier_joint_plan is None
    assert closed == [(tuple(joint_cold), tuple(joint_cold))]

    plan_event = next(
        fields
        for event, fields in joint._metrics.events
        if event == "tier_joint_store_plan"
    )
    closed_event = next(
        fields
        for event, fields in joint._metrics.events
        if event == "tier_joint_store_plan_closed"
    )
    assert plan_event["candidate_identity"] == TIER_JOINT_CHAIN_SURVIVAL_IDENTITY
    assert plan_event["plan_id"] == "tier-joint-00000001"
    assert plan_event["request_id"] == "joint-incoming"
    assert plan_event["fallback"] is False
    assert plan_event["incoming_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_incoming
    ]
    assert plan_event["baseline_accepted_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_incoming
    ]
    assert plan_event["baseline_victim_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_a
    ]
    assert plan_event["accepted_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_incoming[:20]
    ]
    assert plan_event["rejected_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_incoming[20:]
    ]
    assert plan_event["candidate_victim_key_ids"] == [
        f"{key[:-4].hex()}:g0" for key in joint_cold
    ]
    assert plan_event["candidate_window_entries"] == 64
    assert plan_event["candidate_window_truncated"] is True
    assert plan_event["admitted_group_count"] == 20
    assert plan_event["dropped_group_count"] == 5
    assert all(group["complete"] for group in plan_event["incoming_groups"])
    assert [
        group["token_start"] for group in plan_event["incoming_groups"]
    ] == list(range(0, 25 * 16, 16))
    assert closed_event["plan_id"] == plan_event["plan_id"]
    assert closed_event["selected_key_ids"] == plan_event[
        "candidate_victim_key_ids"
    ]
    assert closed_event["applied_key_ids"] == plan_event[
        "candidate_victim_key_ids"
    ]
    assert closed_event["success"] is True

    staged_summary = joint._coordinator.eviction_engine.state_summary()
    assert staged_summary["ghost"]["actual_evicted_physical_blocks"] == 20
    assert staged_summary["takeover"]["fast_evicted_physical_blocks"] == 0.0
    assert staged_summary["takeover"]["slow_evicted_physical_blocks"] == 0.0
    joint.complete_store(
        joint_result.keys_to_store,
        ReqContext("joint-incoming"),
    )
    joint.on_request_finished(ReqContext("joint-incoming"))
    committed_summary = joint._coordinator.eviction_engine.state_summary()
    assert committed_summary["ghost"]["actual_evicted_physical_blocks"] == 20
    assert committed_summary["takeover"]["fast_evicted_physical_blocks"] == 10.0
    assert committed_summary["takeover"]["slow_evicted_physical_blocks"] == 2.5
    baseline_next_a = _continuous_hits(baseline, baseline_a, "baseline-next-a")
    joint_next_a = _continuous_hits(joint, joint_a, "joint-next-a")
    assert baseline_next_a == 0
    assert joint_next_a == 25
    assert joint_next_a > baseline_next_a


def test_tier_joint_chain_keeps_multigroup_store_cutoff_complete():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="chain",
        metrics_mode="summary",
    )
    policy = SAVERAdvisoryCachePolicy(4, coordinator)
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._hash_block_size = 16
    manager._policy_mode = "chain"
    manager._admission_enabled = False
    manager._coordinator = coordinator
    manager._policy = policy
    manager._metrics = _Metrics("diagnostic")
    manager._num_blocks = 4
    manager._num_allocated_blocks = 4
    manager._free_list = []
    manager.counts = None
    manager.events = None
    manager.medium = CPULoadStoreSpec.medium()
    manager._recent_store_blocks = 0
    manager._backing_burst_ewma = 0.0
    manager._backing_group_defer_signature = None
    manager._tier_joint_plan_seq = 0

    def group(content: int) -> list[bytes]:
        return [
            int(content).to_bytes(16, "big") + index.to_bytes(4, "big")
            for index in range(2)
        ]

    high, cold = group(1), group(2)
    incoming_head, incoming_tail = group(3), group(4)
    high_then_cold = [high[0], cold[0], high[1], cold[1]]
    incoming = [
        incoming_head[0],
        incoming_tail[0],
        incoming_head[1],
        incoming_tail[1],
    ]
    for generation in range(2):
        request_id = f"multigroup-history-{generation}"
        coordinator.observe_request(high, request_id, 16)
        coordinator.touch(high, request_id)
        coordinator.finish_request(request_id)
    for block_id, key in enumerate(high_then_cold):
        status = BlockStatus(block_id)
        status.ref_cnt = 0
        policy.insert(key, status)

    result = manager.prepare_store(incoming, ReqContext("multigroup-incoming"))
    assert result is not None
    assert result.keys_to_store == incoming_head
    assert result.evicted_keys == cold
    plan_event = next(
        fields
        for event, fields in manager._metrics.events
        if event == "tier_joint_store_plan"
    )
    closed_event = next(
        fields
        for event, fields in manager._metrics.events
        if event == "tier_joint_store_plan_closed"
    )
    assert plan_event["accepted_group_count"] == 1
    assert plan_event["rejected_group_count"] == 1
    assert [group["complete"] for group in plan_event["incoming_groups"]] == [
        True,
        True,
    ]
    assert closed_event["selected_blocks"] == 2
    assert closed_event["applied_blocks"] == 2
    assert closed_event["success"] is True


def test_tier_joint_chain_closure_exception_aborts_pending_evidence():
    manager, _high, _cold, _pinned, incoming = _full_manager(
        policy_mode="chain",
        metrics_mode="diagnostic",
    )

    def fail_before_chain_closure(**_fields):
        raise RuntimeError("synthetic closure failure")

    manager._coordinator.record_eviction_decision_closed = (
        fail_before_chain_closure
    )
    with pytest.raises(RuntimeError, match="synthetic closure failure"):
        manager.prepare_store(incoming, ReqContext("abort-incoming"))

    aborted = manager._coordinator.eviction_engine.state_summary()
    assert aborted["ghost"]["actual_evicted_physical_blocks"] == 0
    assert aborted["takeover"]["fast_evicted_physical_blocks"] == 0.0
    assert aborted["takeover"]["slow_evicted_physical_blocks"] == 0.0
    assert aborted["aborted_chain_count"] == 1
    manager.on_request_finished(ReqContext("abort-incoming"))
    after_finish = manager._coordinator.eviction_engine.state_summary()
    assert after_finish["takeover"]["fast_evicted_physical_blocks"] == 0.0
    assert after_finish["takeover"]["slow_evicted_physical_blocks"] == 0.0
