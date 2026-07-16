from types import SimpleNamespace

import numpy as np
import pytest

from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
    SAVERTieringOffloadingManager,
)
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERPolicyCoordinator,
)
from src.saver.runtime.policy_engine import SAVERDecision, SAVERPolicyEngine
from src.saver.storage.base import Tier
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager


def _key(value: int) -> bytes:
    return bytes([value]) * 16 + (0).to_bytes(4, "big")


def test_advisory_policy_never_evicts_referenced_or_protected_blocks():
    policy = SAVERAdvisoryCachePolicy(cache_capacity=4)
    keys = [_key(i) for i in range(4)]
    blocks = [BlockStatus(i) for i in range(4)]
    for block in blocks:
        block.ref_cnt = 0
    blocks[0].ref_cnt = 1
    for key, block in zip(keys, blocks):
        policy.insert(key, block)
    policy.observe_request(keys, 16)

    victims = policy.evict(1, protected={keys[1]})

    assert victims is not None
    assert victims[0][0] not in {keys[0], keys[1]}


def test_advisory_policy_returns_none_without_partial_eviction():
    policy = SAVERAdvisoryCachePolicy(cache_capacity=2)
    keys = [_key(1), _key(2)]
    for index, key in enumerate(keys):
        block = BlockStatus(index)
        block.ref_cnt = 1
        policy.insert(key, block)

    assert policy.evict(1, protected=set()) is None
    assert all(policy.get(key) is not None for key in keys)


def test_coordinator_tracks_position_sharing_completion_and_unavailable_signals():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    keys = [_key(1), _key(2), _key(3)]

    coordinator.observe_request(keys, "r1")
    coordinator.observe_request([keys[1]], "r2")
    active = coordinator.snapshot(keys[1], ref_count=2)

    assert active.token_start == 16
    assert active.dependent_count == 1
    assert active.active_request_count == 2
    assert active.shared_prefix_degree == 1
    assert active.ref_count == 2
    assert active.recompute_cost_us is None
    assert active.load_cost_us is None
    assert not active.is_complete

    coordinator.finish_request("r1")
    assert not coordinator.snapshot(keys[1]).is_complete
    coordinator.finish_request("r2")
    assert coordinator.snapshot(keys[1]).is_complete


def test_coordinator_exposes_split_ssd_pressure_and_latency_signals():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    key = _key(5)

    coordinator.update_ssd_stats(
        {
            "used_bytes": 25,
            "capacity_bytes": 100,
            "pending_jobs": 3,
            "pending_read_jobs": 1,
            "pending_write_jobs": 2,
            "pending_write_bytes": 4096,
        }
    )
    coordinator.record_ssd_latency("store", 100.0)
    coordinator.record_ssd_latency("store", 200.0)
    coordinator.record_ssd_latency("load", 300.0)

    signals = coordinator.snapshot(key)
    assert signals.ssd_pressure == 0.25
    assert signals.pending_ssd_jobs == 3
    assert signals.pending_ssd_read_jobs == 1
    assert signals.pending_ssd_write_jobs == 2
    assert signals.pending_ssd_write_bytes == 4096
    assert signals.ssd_store_cost_us == 120.0
    assert signals.load_cost_us == 300.0


def test_request_position_and_dependencies_continue_across_store_batches():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    keys = [_key(11), _key(12), _key(13), _key(14)]

    coordinator.observe_request(keys[:2], "r1")
    coordinator.observe_request(keys[2:], "r1")

    assert [coordinator.snapshot(key).token_start for key in keys] == [
        0,
        16,
        32,
        48,
    ]
    assert [coordinator.snapshot(key).dependent_count for key in keys] == [
        3,
        2,
        1,
        0,
    ]


def test_request_finish_samples_nonzero_complete_feature():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    key = _key(19)
    coordinator.observe_request([key], "r1")

    coordinator.finish_request("r1")

    complete = coordinator.feature_summary()["is_complete"]
    assert complete["available"] == 1
    assert complete["nonzero"] == 1


def test_lookup_miss_does_not_train_but_ready_block_does():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    key = _key(4)

    coordinator.observe_lookup(key, "r1")
    assert coordinator.snapshot(key).access_count == 0
    coordinator.record_ready(key, "r1")
    coordinator.record_ready(key, "r1")

    assert coordinator.snapshot(key).access_count == 1


def test_request_touch_feedback_is_deduplicated_until_request_finishes():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    key = _key(10)

    coordinator.touch([key], "r1")
    coordinator.touch([key], "r1")
    assert coordinator.snapshot(key).access_count == 1

    coordinator.finish_request("r1")
    coordinator.touch([key], "r2")
    assert coordinator.snapshot(key).access_count == 2
    assert coordinator.snapshot(key).reuse_count == 1


def test_primary_touch_only_trains_ready_resident_blocks(monkeypatch):
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    ready_key = _key(15)
    inflight_key = _key(16)
    missing_key = _key(17)
    ready = BlockStatus(0)
    inflight = BlockStatus(1)
    ready.ref_cnt = 0
    inflight.ref_cnt = -1
    blocks = {ready_key: ready, inflight_key: inflight}
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._policy = SimpleNamespace(get=blocks.get)
    manager._coordinator = coordinator
    monkeypatch.setattr(
        CPUPrimaryTierOffloadingManager,
        "touch",
        lambda *_args, **_kwargs: None,
    )

    manager.touch(
        [ready_key, inflight_key, missing_key],
        ReqContext("r1"),
    )

    assert coordinator.snapshot(ready_key).access_count == 1
    assert inflight_key not in coordinator._states
    assert missing_key not in coordinator._states


class _LookupMetrics:
    def __init__(self):
        self.events = []

    def record(self, event, **fields):
        self.events.append((event, fields))


class _LookupCoordinator:
    def __init__(self):
        self.active_count = 1

    def observe_lookup(self, *_args):
        pass

    def advance_step(self):
        pass

    def active_request_count(self):
        return self.active_count


def _lookup_manager(primary, *, timeout_ns=30_000_000_000):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager._coordinator = _LookupCoordinator()
    manager._saver_metrics = _LookupMetrics()
    manager._saver_hash_block_size = 16
    manager._promotion_stall_timeout_ns = timeout_ns
    manager._promotion_owner = None
    manager._promotion_started_ns = 0
    manager._promotion_last_progress_ns = 0
    manager._promotion_max_ready = 0
    manager._promotion_ready_this_step = 0
    manager._promotion_pending_this_step = False
    manager._promotion_pins = {}
    manager._promotion_pin_contexts = {}
    manager._promotion_contender_count = 0
    manager._promotion_backoff_until_ns = 0
    manager._promotion_bypass = set()
    manager._contention_reported = set()
    manager._transfer_jobs = {}
    manager.secondary_tiers = []
    manager._backing_mode = "eager"
    return manager


def test_tiering_serializes_promotions_and_fails_open_for_contenders(monkeypatch):
    parent_calls = []
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda _self, _key, context: parent_calls.append(context.req_id) or None,
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "_maybe_process_finished_jobs",
        lambda _self: None,
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "on_request_finished",
        lambda _self, _context: None,
    )
    primary = SimpleNamespace(lookup=lambda *_args: False)
    manager = _lookup_manager(primary)

    assert manager.lookup(_key(21), ReqContext("owner")) is None
    assert manager._promotion_owner == "owner"
    assert manager.lookup(_key(22), ReqContext("contender")) is False
    assert manager._promotion_owner is None
    assert "owner" in manager._promotion_bypass
    assert parent_calls == ["owner"]
    assert [event for event, _ in manager._saver_metrics.events].count(
        "promotion_contention_fallback"
    ) == 1

    manager.on_request_finished(ReqContext("owner"))
    assert manager._promotion_owner is None
    assert manager.lookup(_key(22), ReqContext("contender")) is None
    assert manager._promotion_owner == "contender"


def test_tiering_promotion_stall_falls_back_to_recomputation(monkeypatch):
    parent_calls = []
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda _self, _key, context: parent_calls.append(context.req_id) or None,
    )
    ticks = iter((10, 20))
    monkeypatch.setattr(
        "src.integration.vllm.offloading.manager.time.monotonic_ns",
        lambda: next(ticks),
    )
    manager = _lookup_manager(SimpleNamespace(), timeout_ns=5)

    assert manager.lookup(_key(23), ReqContext("stalled")) is None
    assert manager.lookup(_key(23), ReqContext("stalled")) is False
    assert "stalled" in manager._promotion_bypass
    assert parent_calls == ["stalled", "stalled"]
    assert any(
        event == "promotion_stall_fallback"
        for event, _ in manager._saver_metrics.events
    )
    assert manager._promotion_owner is None


def test_tiering_preemption_releases_completed_assembly_pins(monkeypatch):
    parent_results = iter((None, True))
    pinned = []
    unpinned = []
    primary = SimpleNamespace(
        lookup=lambda *_args: False,
        prepare_read=lambda keys, _context: pinned.extend(keys),
        complete_read=lambda keys, _context: unpinned.extend(keys),
    )
    manager = _lookup_manager(primary)
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda *_args, **_kwargs: next(parent_results),
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "_maybe_process_finished_jobs",
        lambda _self: None,
    )

    owner_key = _key(30)
    assert manager.lookup(owner_key, ReqContext("owner")) is None
    assert manager.lookup(owner_key, ReqContext("owner")) is True
    assert pinned == [owner_key]

    assert manager.lookup(_key(31), ReqContext("contender")) is False
    assert manager._promotion_owner is None
    assert "owner" in manager._promotion_bypass
    assert unpinned == [owner_key]
    assert any(
        event == "promotion_owner_preempted"
        for event, _ in manager._saver_metrics.events
    )


def test_tiering_backs_off_new_ssd_promotions_after_contention(monkeypatch):
    parent_calls = []
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda _self, _key, context: parent_calls.append(context.req_id) or None,
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "_maybe_process_finished_jobs",
        lambda _self: None,
    )
    primary = SimpleNamespace(lookup=lambda *_args: False)
    manager = _lookup_manager(primary, timeout_ns=1_000)

    manager._promotion_owner = "owner"
    manager._promotion_started_ns = 100
    manager._promotion_contender_count = 2
    manager._release_promotion_owner("gpu_load_prepared", now_ns=200)

    assert manager._promotion_backoff_until_ns == 400
    monkeypatch.setattr(
        "src.integration.vllm.offloading.manager.time.monotonic_ns",
        lambda: 250,
    )
    assert manager.lookup(_key(27), ReqContext("deferred")) is False
    assert "deferred" in manager._promotion_bypass
    assert parent_calls == []
    assert any(
        event == "promotion_backpressure_fallback"
        for event, _ in manager._saver_metrics.events
    )


def test_tiering_preserves_cpu_hits_but_skips_ssd_promotion_under_concurrency(
    monkeypatch,
):
    parent_calls = []
    ready_key = _key(28)
    primary = SimpleNamespace(
        lookup=lambda key, _context: key == ready_key,
    )
    manager = _lookup_manager(primary)
    manager._coordinator.active_count = 2
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda _self, _key, context: parent_calls.append(context.req_id) or None,
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "_maybe_process_finished_jobs",
        lambda _self: None,
    )

    assert manager.lookup(ready_key, ReqContext("cpu-hit")) is True
    assert manager.lookup(_key(29), ReqContext("ssd-miss")) is False
    assert parent_calls == []
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_backpressure_fallback"
    ]
    assert fallback[-1]["reason"] == "concurrent_requests"
    assert fallback[-1]["active_requests"] == 2


def test_tiering_pins_promoted_prefix_until_gpu_load_is_prepared(monkeypatch):
    results = iter((None, True))
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda *_args, **_kwargs: next(results),
    )
    monkeypatch.setattr(
        TieringOffloadingManager,
        "on_schedule_end",
        lambda *_args, **_kwargs: None,
    )
    pinned = []
    unpinned = []
    primary = SimpleNamespace(
        prepare_read=lambda keys, _context: pinned.extend(keys),
        complete_read=lambda keys, _context: unpinned.extend(keys),
    )
    manager = _lookup_manager(primary)
    monkeypatch.setattr(
        TieringOffloadingManager,
        "prepare_load",
        lambda *_args, **_kwargs: "load-spec",
    )

    assert manager.lookup(_key(24), ReqContext("owner")) is None
    manager.on_schedule_end()
    assert manager._promotion_owner == "owner"

    assert manager.lookup(_key(24), ReqContext("owner")) is True
    manager.on_schedule_end()

    assert manager._promotion_owner == "owner"
    assert pinned == [_key(24)]
    assert unpinned == []
    assert manager.prepare_load([_key(24)], ReqContext("owner")) == "load-spec"
    assert manager._promotion_owner is None
    assert unpinned == [_key(24)]
    release = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_owner_released"
    ]
    assert release[-1]["reason"] == "gpu_load_prepared"


def test_tiering_releases_promotion_pins_when_gpu_load_prepare_fails(monkeypatch):
    results = iter((None, True))
    monkeypatch.setattr(
        TieringOffloadingManager,
        "lookup",
        lambda *_args, **_kwargs: next(results),
    )
    pinned = []
    unpinned = []
    primary = SimpleNamespace(
        prepare_read=lambda keys, _context: pinned.extend(keys),
        complete_read=lambda keys, _context: unpinned.extend(keys),
    )
    manager = _lookup_manager(primary)
    monkeypatch.setattr(
        TieringOffloadingManager,
        "prepare_load",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    assert manager.lookup(_key(26), ReqContext("owner")) is None
    assert manager.lookup(_key(26), ReqContext("owner")) is True

    with pytest.raises(RuntimeError, match="boom"):
        manager.prepare_load([_key(26)], ReqContext("owner"))

    assert manager._promotion_owner is None
    assert pinned == [_key(26)]
    assert unpinned == [_key(26)]
    release = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_owner_released"
    ]
    assert release[-1]["reason"] == "gpu_load_prepare_failed"


def test_deferred_backing_blocks_eviction_until_ssd_is_resident():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        metrics=metrics,
    )
    policy = SAVERAdvisoryCachePolicy(cache_capacity=1, coordinator=coordinator)
    key = _key(25)
    block = BlockStatus(0)
    block.ref_cnt = 0
    coordinator.observe_request([key], "r1")
    assert coordinator.decide_store(key).backing_tier == Tier.SSD
    policy.insert(key, block)

    assert policy.evict(1, protected=set()) is None
    assert coordinator.urgent_backing_keys() == (key,)
    assert policy.get(key) is block

    coordinator.mark_ssd_pending(key)
    coordinator.mark_ssd_result(key, success=True)
    victims = policy.evict(1, protected=set())
    assert victims == [(key, block)]


def test_deferred_backing_failure_limit_fails_open_to_recomputation():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        backing_retry_limit=2,
        metrics=metrics,
    )
    policy = SAVERAdvisoryCachePolicy(cache_capacity=1, coordinator=coordinator)
    key = _key(26)
    block = BlockStatus(0)
    block.ref_cnt = 0
    coordinator.observe_request([key], "r1")
    coordinator.decide_store(key)
    policy.insert(key, block)

    coordinator.mark_ssd_skipped(key, reason="queue_full")
    coordinator.mark_ssd_skipped(key, reason="queue_full")

    assert policy.evict(1, protected=set()) == [(key, block)]
    assert any(event == "backing_failopen_drop" for event, _ in metrics.events)


def test_deferred_backing_reserve_counts_only_cpu_resident_blocks():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
    )
    resident = _key(27)
    inflight = _key(28)
    evicted = _key(29)
    for key in (resident, inflight, evicted):
        coordinator.mark_cpu_resident(key, True)
    coordinator.mark_ssd_result(resident, success=True)
    coordinator.mark_ssd_pending(inflight)
    coordinator.mark_ssd_result(evicted, success=True)
    coordinator.mark_cpu_resident(evicted, False)

    assert coordinator.backing_reserve_counts() == (1, 1)


def test_primary_backing_reserve_covers_latest_store_batch():
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._num_blocks = 100
    manager._recent_store_blocks = 3
    assert manager.backing_reserve_target(0.05) == 5

    manager._recent_store_blocks = 12
    assert manager.backing_reserve_target(0.05) == 12


def test_eviction_ghost_hit_updates_the_scoring_weights():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    policy = SAVERAdvisoryCachePolicy(cache_capacity=1, coordinator=coordinator)
    key = _key(5)
    block = BlockStatus(0)
    block.ref_cnt = 0
    policy.insert(key, block)
    coordinator.observe_request([key], "r1")
    before = coordinator.eviction_engine.ftrl.get_weights(0).copy()

    assert policy.evict(1, protected=set()) is not None
    coordinator.observe_lookup(key, "r2")
    coordinator.record_ready(key, "r2")
    after = coordinator.eviction_engine.ftrl.get_weights(0)

    assert not np.array_equal(before, after)
    assert sum(coordinator.eviction_engine.ghosts.get_ghost_counts().values()) > 0
    assert coordinator.snapshot(key).reuse_count == 1


def test_eviction_recency_uses_scheduler_step_clock():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    key = _key(7)
    block = BlockStatus(0)
    block.ref_cnt = 0
    coordinator.observe_request([key], "r1")
    coordinator.record_ready(key, "r1")
    coordinator.finish_request("r1")
    coordinator.advance_step()
    coordinator.advance_step()

    assert coordinator.rank_eviction_candidates([(key, block)], 1) == [key]
    assert coordinator._eviction_meta[key]["_saver_dim_scores"]["recency"] > 0
    assert coordinator._eviction_meta[key]["_saver_dim_scores"]["complete"] > 0


def test_shared_dimension_uses_logical_request_sharing_not_cpu_refcount():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    shared = _key(8)
    private = _key(9)
    shared_block = BlockStatus(0)
    private_block = BlockStatus(1)
    shared_block.ref_cnt = private_block.ref_cnt = 0
    coordinator.observe_request([shared, private], "r1")
    coordinator.observe_request([shared], "r2")

    coordinator.rank_eviction_candidates(
        [(shared, shared_block), (private, private_block)],
        2,
    )

    shared_score = coordinator._eviction_meta[shared]["_saver_dim_scores"]["shared"]
    private_score = coordinator._eviction_meta[private]["_saver_dim_scores"]["shared"]
    assert shared_score < private_score


class _InvalidStoreEngine(SAVERPolicyEngine):
    def decide_store(self, signals):
        return SAVERDecision("load", False, None, -1.0, "invalid")


def test_invalid_store_decision_falls_back_without_losing_ssd_backing():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        engine=_InvalidStoreEngine(),
    )

    decision = coordinator.decide_store(_key(6))

    assert decision.admit
    assert decision.target_tier == Tier.CPU
    assert decision.backing_tier == Tier.SSD
    assert decision.reason == "safe_fallback"


def test_ssd_admission_is_normalized_to_cpu_store_with_ssd_backing():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.update_cpu_pressure(0.9)
    coordinator.update_ssd_stats(
        {
            "capacity_bytes": 1024,
            "used_bytes": 0,
            "reserved_bytes": 0,
            "pending_jobs": 0,
        }
    )

    decision = coordinator.decide_store(_key(18))

    assert decision.admit
    assert decision.target_tier == Tier.CPU
    assert decision.backing_tier == Tier.SSD
