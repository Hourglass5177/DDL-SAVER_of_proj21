"""Focused production-shaped tests for deferred backing and promotion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager

from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
)
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)


CAPACITY = 4


def _key(index: int) -> bytes:
    return int(index).to_bytes(16, "big") + (0).to_bytes(4, "big")


class _Metrics:
    mode = "summary"

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def _manager(policy_mode: str = "chain") -> SAVERPrimaryTierOffloadingManager:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode=policy_mode,
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="adaptive",
    )
    policy = SAVERAdvisoryCachePolicy(CAPACITY, coordinator)
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._hash_block_size = 16
    manager._policy_mode = policy_mode
    manager._admission_enabled = False
    manager._coordinator = coordinator
    manager._policy = policy
    manager._metrics = _Metrics()
    manager._num_blocks = CAPACITY
    manager._num_allocated_blocks = CAPACITY
    manager._free_list = []
    manager.counts = None
    manager.events = None
    manager.medium = CPULoadStoreSpec.medium()
    manager._recent_store_blocks = 0
    manager._backing_burst_ewma = 0.0
    manager._backing_group_defer_signature = None
    manager._ssd_demotion_recency_callback = None
    return manager


def _insert(
    manager: SAVERPrimaryTierOffloadingManager,
    keys: list[bytes],
) -> None:
    for block_id, key in enumerate(keys):
        status = BlockStatus(block_id)
        status.ref_cnt = 0
        manager._policy.insert(key, status)


def _promotion_exchange_events(
    manager: SAVERPrimaryTierOffloadingManager,
) -> list[dict[str, object]]:
    return [
        fields
        for event, fields in manager._metrics.events
        if event == "promotion_exchange_shadow"
    ]


def _promotion_eviction_events(
    manager: SAVERPrimaryTierOffloadingManager,
) -> list[dict[str, object]]:
    return [
        fields
        for event, fields in manager._metrics.events
        if event == "promotion_backing_aware_eviction"
    ]


def _demotion_recency_events(
    manager: SAVERPrimaryTierOffloadingManager,
) -> list[dict[str, object]]:
    return [
        fields
        for event, fields in manager._metrics.events
        if event == "ssd_demotion_recency_committed"
    ]


def test_deferred_store_burst_uses_actual_output_and_target_is_read_only() -> None:
    manager = _manager()
    manager._num_allocated_blocks = 0
    keys = [_key(index) for index in range(CAPACITY)]

    result = manager.prepare_store(keys, ReqContext("new-store"))

    assert result is not None
    assert result.keys_to_store == keys
    assert manager._recent_store_blocks == CAPACITY
    assert manager._backing_burst_ewma == CAPACITY * 0.5
    assert manager.backing_reserve_target(0.25) == 1
    assert manager.backing_reserve_target(0.25) == 1
    assert manager._backing_burst_ewma == CAPACITY * 0.5

    duplicate = manager.prepare_store(keys, ReqContext("duplicate-store"))
    assert duplicate is not None
    assert duplicate.keys_to_store == []
    assert manager._recent_store_blocks == CAPACITY
    assert manager._backing_burst_ewma == CAPACITY * 0.5


@pytest.mark.parametrize("operation", ("store", "promotion"))
def test_interleaved_cpu_eviction_closes_earlier_request_generation(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    manager = _manager()
    manager._coordinator.backing_mode = "eager"
    resident, incoming = _key(60), _key(61)
    _insert(manager, [resident])
    engine = manager._coordinator.eviction_engine
    assert engine is not None
    closed_generations: list[int | None] = []
    close_eviction = engine.close_eviction_decision

    def capture_close(generation, *args, **kwargs):
        closed_generations.append(generation)
        return close_eviction(generation, *args, **kwargs)

    monkeypatch.setattr(engine, "close_eviction_decision", capture_close)

    def interleaved_prepare(self, keys, req_context):
        self._coordinator.begin_request("later")
        victims = self._policy.evict(1, set())
        assert victims is not None
        return SimpleNamespace(
            keys_to_store=list(keys),
            evicted_keys=[key for key, _block in victims],
        )

    monkeypatch.setattr(
        CPUPrimaryTierOffloadingManager,
        "prepare_store",
        interleaved_prepare,
    )
    if operation == "store":
        result = manager.prepare_store([incoming], ReqContext("earlier"))
    else:
        manager._coordinator.begin_request("earlier")
        result = manager.reserve_promotion([incoming], ReqContext("earlier"))

    earlier_generation = manager._coordinator._chain_generations["earlier"]
    later_generation = manager._coordinator._chain_generations["later"]
    assert result is not None
    assert closed_generations == [earlier_generation]
    assert closed_generations != [later_generation]
    assert manager._policy._pending_eviction_generation is None


def test_failed_promotion_reserve_exposes_exact_source_slot_offer() -> None:
    manager = _manager(policy_mode="lru")
    touches: list[list[bytes]] = []
    manager.bind_ssd_demotion_recency_callback(
        lambda keys, _context: touches.append(list(keys)) or len(keys)
    )
    residents = [_key(index) for index in range(CAPACITY)]
    _insert(manager, residents)
    manager._coordinator.request_urgent_backing(residents)
    manager._coordinator.mark_ssd_result(residents[0], success=True)

    result = manager.reserve_promotion(
        [_key(70), _key(71)], ReqContext("promotion-owner")
    )

    assert result is None
    offer = manager.pop_promotion_source_slot_offer()
    assert offer is not None
    assert offer.victim_keys == tuple(residents[:2])
    assert offer.exchange_keys == (residents[1],)
    assert offer.initial_safe_blocks == 1
    assert manager.pop_promotion_source_slot_offer() is None
    assert _promotion_exchange_events(manager) == []
    assert touches == []
    assert _demotion_recency_events(manager) == []


def test_promotion_reserve_uses_global_ssd_backed_victims() -> None:
    manager = _manager(policy_mode="lru")
    touches: list[tuple[list[bytes], str]] = []

    def touch(keys, context):
        touches.append((list(keys), context.req_id))
        return len(keys)

    manager.bind_ssd_demotion_recency_callback(touch)
    unsafe = [_key(80), _key(81)]
    backed = [_key(82), _key(83)]
    _insert(manager, [*unsafe, *backed])
    manager._coordinator.request_urgent_backing(unsafe)
    for key in backed:
        manager._coordinator.mark_ssd_result(key, success=True)

    result = manager.reserve_promotion(
        [_key(84), _key(85)], ReqContext("promotion-action")
    )

    assert result is not None
    assert result.evicted_keys == backed
    assert result.keys_to_store == [_key(84), _key(85)]
    assert _promotion_eviction_events(manager) == [
        {
            "request_id": "promotion-action",
            "required_evictions": 2,
            "initial_safe_blocks": 0,
            "selected_ssd_backed_blocks": 2,
            "success": True,
        }
    ]
    assert _promotion_exchange_events(manager) == []
    assert touches == [(backed, "promotion-action")]
    assert _demotion_recency_events(manager) == [
        {
            "success": True,
            "request_id": "promotion-action",
            "blocks": 2,
            "candidate_identity": (
                "actual-cpu-demotion-committed-ssd-recency.v1"
            ),
        }
    ]


def test_source_slot_commit_excludes_rewritten_exchange_keys() -> None:
    manager = _manager(policy_mode="lru")
    residents = [_key(index) for index in range(CAPACITY)]
    _insert(manager, residents)
    manager._coordinator.request_urgent_backing(residents)
    manager._coordinator.mark_ssd_result(residents[0], success=True)

    assert manager.reserve_promotion(
        [_key(90), _key(91)], ReqContext("source-slot-offer")
    ) is None
    offer = manager.pop_promotion_source_slot_offer()
    assert offer is not None
    assert offer.exchange_keys == (residents[1],)

    manager._coordinator.mark_ssd_result(residents[1], success=True)
    touches: list[list[bytes]] = []
    manager.bind_ssd_demotion_recency_callback(
        lambda keys, _context: touches.append(list(keys)) or len(keys)
    )
    result = manager.reserve_promotion_exact(
        [_key(90), _key(91)],
        ReqContext("source-slot-commit"),
        offer,
    )

    assert result is not None
    assert result.evicted_keys == residents[:2]
    assert touches == [[residents[0]]]
    assert _demotion_recency_events(manager)[-1]["blocks"] == 1


def test_successful_promotion_reserve_clears_stale_shadow_without_event() -> None:
    manager = _manager(policy_mode="lru")
    residents = [_key(index) for index in range(CAPACITY)]
    _insert(manager, residents)
    manager._coordinator.request_urgent_backing(residents)
    assert manager._policy.evict(1, set()) is None
    released = manager._policy.get(residents[-1])
    assert released is not None
    manager._policy.remove(residents[-1])
    manager._free_block(released)

    result = manager.reserve_promotion([_key(71)], ReqContext("promotion-owner"))

    assert result is not None
    assert result.keys_to_store == [_key(71)]
    assert _promotion_exchange_events(manager) == []
    assert _promotion_eviction_events(manager) == []
