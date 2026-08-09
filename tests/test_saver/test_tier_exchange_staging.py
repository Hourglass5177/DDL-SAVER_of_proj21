"""Focused production-shaped tests for second-touch CPU/SSD exchange."""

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
from src.saver.engine.tier_exchange import (
    TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY,
    TierExchangeIncomingGroup,
    TierExchangeResidentGroup,
    plan_tier_exchange_store,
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
    return manager


def _observe(
    manager: SAVERPrimaryTierOffloadingManager,
    key: bytes,
    count: int,
    label: str,
) -> None:
    for index in range(count):
        request_id = f"{label}-{index}"
        manager._coordinator.observe_request([key], request_id, 16)
        manager._coordinator.decide_store_prefix([key], req_id=request_id)
        manager._coordinator.touch([key], request_id)
        manager._coordinator.finish_request(request_id)


def _insert(
    manager: SAVERPrimaryTierOffloadingManager,
    keys: list[bytes],
) -> None:
    for block_id, key in enumerate(keys):
        status = BlockStatus(block_id)
        status.ref_cnt = 0
        manager._policy.insert(key, status)


def _exchange_events(
    manager: SAVERPrimaryTierOffloadingManager,
) -> list[dict[str, object]]:
    return [
        fields
        for event, fields in manager._metrics.events
        if event == "tier_exchange_store"
    ]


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


def test_exchange_core_moves_only_complete_kv_groups() -> None:
    probation = (_key(100), _key(100)[:-4] + (1).to_bytes(4, "big"))
    incoming = (_key(101), _key(101)[:-4] + (1).to_bytes(4, "big"))
    plan = plan_tier_exchange_store(
        incoming=(
            TierExchangeIncomingGroup(
                keys=incoming,
                new_keys=incoming,
                protected=True,
            ),
        ),
        residents_lru=(
            TierExchangeResidentGroup(
                keys=probation,
                protected=False,
                ssd_backed=False,
            ),
        ),
        free_blocks=0,
        expected_group_size=2,
    )
    assert plan.accepted_keys == incoming
    assert plan.victim_keys == probation
    assert plan.drop_resident_group_count == 1
    assert plan.required_victims == 2


def test_second_touch_exchange_stages_then_consumes_backed_victim() -> None:
    manager = _manager()
    probation, backed, unbacked_a, unbacked_b = [_key(index) for index in range(4)]
    hot_a, hot_b, hot_pending = [_key(index) for index in range(10, 13)]

    _observe(manager, probation, 1, "probation")
    for label, key in (
        ("backed", backed),
        ("unbacked-a", unbacked_a),
        ("unbacked-b", unbacked_b),
    ):
        _observe(manager, key, 2, label)
    _insert(manager, [probation, backed, unbacked_a, unbacked_b])
    manager._coordinator.mark_ssd_result(backed, success=True)

    _observe(manager, hot_a, 1, "hot-a-history")
    _observe(manager, hot_b, 1, "hot-b-history")
    first = manager.prepare_store([hot_a, hot_b], ReqContext("hot-pair"))
    assert first is not None
    assert first.keys_to_store == [hot_a, hot_b]
    assert first.evicted_keys == [probation, backed]
    chain_state = manager._coordinator.eviction_engine.state_summary()
    assert chain_state["ghost"]["actual_evicted_physical_blocks"] == 2
    first_event = _exchange_events(manager)[-1]
    assert first_event == {
        "candidate_identity": TIERED_SECOND_TOUCH_EXCHANGE_IDENTITY,
        "request_id": "hot-pair",
        "success": True,
        "keep_cpu_groups": 2,
        "drop_incoming_groups": 0,
        "drop_resident_groups": 1,
        "demote_pending_groups": 0,
        "demote_applied_groups": 1,
        "stored_groups": 2,
    }
    manager.complete_store(first.keys_to_store, ReqContext("hot-pair"))
    manager.on_request_finished(ReqContext("hot-pair"))

    _observe(manager, hot_pending, 1, "hot-pending-history")
    pending = manager.prepare_store(
        [hot_pending], ReqContext("hot-pending-first")
    )
    assert pending is not None
    assert pending.keys_to_store == []
    assert pending.evicted_keys == []
    assert manager._coordinator.should_persist(unbacked_a)
    assert manager._coordinator.should_schedule_backing(unbacked_a)
    assert unbacked_a in manager._coordinator.urgent_backing_keys()
    pending_event = _exchange_events(manager)[-1]
    assert pending_event["drop_incoming_groups"] == 1
    assert pending_event["demote_pending_groups"] == 1
    assert pending_event["demote_applied_groups"] == 0
    manager.on_request_finished(ReqContext("hot-pending-first"))

    manager._coordinator.mark_ssd_result(unbacked_a, success=True)
    applied = manager.prepare_store(
        [hot_pending], ReqContext("hot-pending-second")
    )
    assert applied is not None
    assert applied.keys_to_store == [hot_pending]
    assert applied.evicted_keys == [unbacked_a]
    applied_event = _exchange_events(manager)[-1]
    assert applied_event["drop_incoming_groups"] == 0
    assert applied_event["demote_pending_groups"] == 0
    assert applied_event["demote_applied_groups"] == 1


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


def test_failed_promotion_reserve_records_exchange_shadow() -> None:
    manager = _manager(policy_mode="lru")
    residents = [_key(index) for index in range(CAPACITY)]
    _insert(manager, residents)
    manager._coordinator.request_urgent_backing(residents)
    manager._coordinator.mark_ssd_result(residents[0], success=True)

    result = manager.reserve_promotion(
        [_key(70), _key(71)], ReqContext("promotion-owner")
    )

    assert result is None
    assert _promotion_exchange_events(manager) == [
        {
            "request_id": "promotion-owner",
            "failure_class": "backing_shortage",
            "required_evictions": 2,
            "eligible_eviction_blocks": CAPACITY,
            "safe_candidate_blocks": 1,
            "unsafe_shortfall_blocks": 1,
            "global_safe_eligible_blocks": 1,
            "ssd_backed_safe_candidate_blocks": 1,
            "global_ssd_backed_safe_eligible_blocks": 1,
            "droppable_safe_candidate_blocks": 0,
            "global_droppable_safe_eligible_blocks": 0,
            "retry_exhausted_safe_candidate_blocks": 0,
            "global_retry_exhausted_safe_eligible_blocks": 0,
            "exchangeable_complete_blocks": 1,
            "global_exchangeable_complete_blocks": CAPACITY - 1,
            "success": True,
        }
    ]


def test_promotion_reserve_uses_global_ssd_backed_victims() -> None:
    manager = _manager(policy_mode="lru")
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


def test_first_touch_drops_when_full_and_nonchain_path_is_unchanged() -> None:
    chain = _manager()
    residents = [_key(index) for index in range(20, 24)]
    for index, key in enumerate(residents):
        _observe(chain, key, 2, f"chain-resident-{index}")
    _insert(chain, residents)
    cold = _key(30)
    dropped = chain.prepare_store([cold], ReqContext("chain-cold"))
    assert dropped is not None
    assert dropped.keys_to_store == []
    assert dropped.evicted_keys == []
    assert chain._policy.get(cold) is None
    assert _exchange_events(chain)[-1]["drop_incoming_groups"] == 1

    lru = _manager(policy_mode="lru")
    lru_residents = [_key(index) for index in range(40, 44)]
    for index, key in enumerate(lru_residents):
        _observe(lru, key, 1, f"lru-resident-{index}")
    _insert(lru, lru_residents)
    lru_cold = _key(50)
    stored = lru.prepare_store([lru_cold], ReqContext("lru-cold"))
    assert stored is not None
    assert stored.keys_to_store == [lru_cold]
    assert stored.evicted_keys == [lru_residents[0]]
    assert not _exchange_events(lru)
