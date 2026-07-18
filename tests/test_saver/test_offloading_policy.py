from collections import OrderedDict, defaultdict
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
from vllm.v1.kv_offload.base import PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager


def _key(value: int) -> bytes:
    return bytes([value]) * 16 + (0).to_bytes(4, "big")


def _group_key(value: int, group: int) -> bytes:
    return bytes([value]) * 16 + group.to_bytes(4, "big")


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


def test_measured_recompute_profile_is_scaled_and_compared_with_load_cost():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    key = _key(6)
    coordinator.record_ssd_latency("load", 200.0, blocks=1)
    coordinator.observe_recompute_profile(
        "cheap",
        {
            "saver_recompute_cost_us": 1_000.0,
            "saver_recompute_tokens": 100,
            "saver_recompute_source": "measured-cold-ttft",
        },
    )
    coordinator.observe_recompute_profile(
        "expensive",
        {
            "saver_recompute_cost_us": 5_000.0,
            "saver_recompute_tokens": 100,
            "saver_recompute_source": "measured-cold-ttft",
        },
    )

    assert coordinator.estimate_recompute_cost_us("cheap", 16) == pytest.approx(160)
    assert coordinator.estimate_load_cost_us(2) == pytest.approx(400)
    assert not coordinator.decide_load(
        key, saved_tokens=16, req_id="cheap"
    ).admit
    assert coordinator.decide_load(
        key, saved_tokens=16, req_id="expensive"
    ).admit


def test_invalid_recompute_profile_stays_unavailable():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    coordinator.observe_recompute_profile(
        "invalid",
        {
            "saver_recompute_cost_us": float("nan"),
            "saver_recompute_tokens": 0,
        },
    )

    assert coordinator.estimate_recompute_cost_us("invalid", 16) is None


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


def test_request_positions_are_logical_across_kv_groups():
    coordinator = SAVERPolicyCoordinator(block_tokens=16)
    first = [_group_key(41, 0), _group_key(41, 1)]
    second = [_group_key(42, 0), _group_key(42, 1)]

    coordinator.observe_request([*first, *second], "r1")

    assert [coordinator.snapshot(key).token_start for key in first] == [0, 0]
    assert [coordinator.snapshot(key).token_start for key in second] == [16, 16]
    coordinator.finish_request("r1")
    assert [coordinator.snapshot(key).dependent_count for key in first] == [1, 1]


def test_adaptive_store_is_group_atomic_and_sticky_upgrades_are_bounded():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        store_admission_mode="adaptive",
        store_probation_tokens=16,
        metrics=metrics,
    )
    coordinator.update_ssd_stats(
        {"capacity_bytes": 1024, "used_bytes": 0, "pending_jobs": 0}
    )
    first = [_group_key(43, 0), _group_key(43, 1)]
    tail = [_group_key(44, 0), _group_key(44, 1)]

    coordinator.observe_request([*first, *tail], "r1")
    initial = coordinator.decide_store_prefix([*first, *tail], req_id="r1")
    assert all(initial[key].admit for key in first)
    assert all(initial[key].backing_tier is None for key in first)
    assert all(not initial[key].admit for key in tail)
    coordinator.touch(first, "r1")
    coordinator.finish_request("r1")

    coordinator.observe_request([*first, *tail], "r2")
    repeated = coordinator.decide_store_prefix([*first, *tail], req_id="r2")
    coordinator.touch(first, "r2")
    coordinator.upgrade_backing_for_reuse(first, "r2")

    assert all(repeated[key].admit for key in [*first, *tail])
    assert all(
        coordinator.decide_store(key).backing_tier == Tier.SSD for key in first
    )
    assert all(
        coordinator.decide_store(key).backing_tier is None for key in tail
    )
    accepted_backing = [
        fields
        for event, fields in metrics.events
        if event == "backing_admission" and fields["accepted"]
    ]
    assert accepted_backing[-1]["physical_blocks"] == 2
    assert accepted_backing[-1]["request_id"] == "r2"
    records = list(coordinator._store_decisions.values())
    assert max(record.upgrade_count for record in records) <= 2
    sticky_upgrades = [
        fields for event, fields in metrics.events if event == "sticky_store_upgrade"
    ]
    assert sticky_upgrades
    assert all(fields["request_id"] == "r2" for fields in sticky_upgrades)
    first_request_decisions = [
        fields
        for event, fields in metrics.events
        if event == "policy_decision" and fields.get("request_id") == "r1"
    ]
    assert len(first_request_decisions) == 2
    batched = next(fields for fields in first_request_decisions if fields.get("batched"))
    assert batched["reason"] == "first_request_probation_limit"
    assert batched["decision_count"] == 1
    assert batched["physical_blocks"] == 2


def test_adaptive_prefix_budget_does_not_bypass_a_custom_store_engine():
    class _CustomEngine:
        def __init__(self):
            self.calls = 0

        def decide_store(self, _signals):
            self.calls += 1
            return SAVERDecision("store", True, Tier.CPU, 1.0, "custom")

    engine = _CustomEngine()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        store_admission_mode="adaptive",
        store_probation_tokens=16,
        engine=engine,
    )
    keys = [_key(90), _key(91)]
    coordinator.observe_request(keys, "custom-r1")

    decisions = coordinator.decide_store_prefix(keys, req_id="custom-r1")

    assert engine.calls == 2
    assert all(decisions[key].admit for key in keys)


def test_policy_telemetry_only_attributes_synchronous_request_events():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(block_tokens=16, metrics=metrics)
    key = _key(45)

    coordinator.observe_request([key], "trace-r1")
    coordinator.decide_store_prefix([key], req_id="trace-r1")
    coordinator.touch([key], "trace-r1")
    coordinator.decide_load(key, saved_tokens=16, req_id="trace-r1")
    coordinator.mark_ssd_skipped(key, reason="queue_full")
    coordinator.mark_load_result([key], success=True)
    coordinator.record_eviction(key)

    synchronous = [
        fields
        for event, fields in metrics.events
        if event == "policy_decision"
        or (event == "policy_feedback" and fields["feedback"] == "access")
    ]
    assert synchronous
    assert all(fields["request_id"] == "trace-r1" for fields in synchronous)

    aggregate_only = [
        fields
        for event, fields in metrics.events
        if event == "policy_feedback"
        and fields["feedback"] in {"ssd_store_skipped", "load_result", "eviction"}
    ]
    assert aggregate_only
    assert all("request_id" not in fields for fields in aggregate_only)


def test_policy_fallbacks_keep_the_synchronous_request_id(monkeypatch):
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(block_tokens=16, metrics=metrics)
    key = _key(46)

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(coordinator.engine, "decide_store", fail)
    coordinator.decide_store_prefix([key], req_id="trace-r1")
    monkeypatch.setattr(coordinator.engine, "decide_load", fail)
    coordinator.decide_load(key, saved_tokens=16, req_id="trace-r2")

    fallbacks = [
        fields for event, fields in metrics.events if event == "policy_fallback"
    ]
    assert [fields["request_id"] for fields in fallbacks] == ["trace-r1", "trace-r2"]


def test_adaptive_backing_rejects_prefix_when_store_and_load_cost_more():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        store_admission_mode="adaptive",
        metrics=metrics,
    )
    key = _key(45)
    coordinator.update_ssd_stats(
        {"capacity_bytes": 1024, "used_bytes": 0, "pending_jobs": 0}
    )
    coordinator.record_ssd_latency("store", 200)
    coordinator.record_ssd_latency("load", 200)
    coordinator.observe_request([key], "r1")
    assert coordinator.decide_store_prefix([key], req_id="r1")[key].admit
    coordinator.finish_request("r1")
    coordinator.observe_recompute_profile(
        "r2",
        {"saver_recompute_cost_us": 250, "saver_recompute_tokens": 16},
    )
    coordinator.observe_request([key], "r2")

    decision = coordinator.decide_store_prefix([key], req_id="r2")[key]

    assert decision.admit
    assert decision.backing_tier is None
    backing = [fields for event, fields in metrics.events if event == "backing_admission"]
    assert backing[-1]["reason"] == "backing_not_cheaper"


def test_load_cost_uses_physical_kv_group_block_count():
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    key = _key(46)
    coordinator.record_ssd_latency("load", 100)
    coordinator.observe_recompute_profile(
        "r1",
        {"saver_recompute_cost_us": 300, "saver_recompute_tokens": 16},
    )

    assert coordinator.decide_load(
        key, saved_tokens=16, req_id="r1", physical_blocks=1
    ).admit
    assert not coordinator.decide_load(
        key, saved_tokens=16, req_id="r1", physical_blocks=2
    ).admit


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
    def observe_lookup(self, *_args):
        pass

    def observe_recompute_profile(self, *_args):
        pass

    def advance_step(self):
        pass

    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1.0, "accepted")

    def estimate_recompute_cost_us(self, *_args):
        return None

    def estimate_load_cost_us(self, *_args):
        return None

    def emit_feature_summary(self):
        pass


class _PrefixPrimary:
    def __init__(self, capacity=8, ready=()):
        self.capacity_blocks = capacity
        self.state = {key: True for key in ready}
        self.prepare_write_calls = []
        self.pin_counts = defaultdict(int)
        self.fail_reservation = False
        self.fail_gpu_prepare = False

    def lookup(self, key, _context):
        return self.state.get(key, False)

    def prepare_read(self, keys, _context):
        for key in keys:
            assert self.state.get(key) is True
            self.pin_counts[key] += 1
        return CPULoadStoreSpec(list(range(len(keys))))

    def complete_read(self, keys, _context):
        for key in keys:
            assert self.pin_counts[key] > 0
            self.pin_counts[key] -= 1

    complete_load = complete_read

    def prepare_write(self, keys, _context):
        key_list = list(keys)
        self.prepare_write_calls.append(key_list)
        if self.fail_reservation:
            return None
        for key in key_list:
            self.state[key] = None
        return PrepareStoreOutput(
            keys_to_store=key_list,
            store_spec=CPULoadStoreSpec(list(range(100, 100 + len(key_list)))),
            evicted_keys=[],
        )

    def complete_write(self, keys, _context, success=True):
        for key in keys:
            if success:
                self.state[key] = True
            else:
                self.state.pop(key, None)

    def prepare_load(self, keys, context):
        if self.fail_gpu_prepare:
            raise RuntimeError("boom")
        return self.prepare_read(keys, context)

    def on_request_finished(self, _context):
        pass

    def shutdown(self):
        pass


class _PrefixTier:
    tier_type = "fake-ssd"

    def __init__(self, resident=(), max_pending=2):
        self.resident = set(resident)
        self.max_pending = max_pending
        self.jobs = []
        self.finished = []

    def lookup(self, key, _context):
        return key in self.resident

    def submit_load(self, metadata):
        self.jobs.append(metadata)

    def get_finished_jobs(self):
        jobs, self.finished = self.finished, []
        return jobs

    def finish(self, index=0, success=True):
        self.finished.append(JobResult(self.jobs[index].job_id, success))

    def stats(self):
        return {
            "pending_read_jobs": len(self.jobs) - len(self.finished),
            "max_pending_read_jobs": self.max_pending,
        }

    def on_schedule_end(self):
        pass

    def on_request_finished(self, _context):
        pass

    def shutdown(self):
        pass


def _lookup_manager(
    primary,
    tier=None,
    *,
    timeout_ns=30_000_000_000,
    max_owners=2,
    reserve_ratio=1.0,
):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager._coordinator = _LookupCoordinator()
    manager._saver_metrics = _LookupMetrics()
    manager._saver_hash_block_size = 16
    manager._promotion_stall_timeout_ns = timeout_ns
    manager._promotion_max_owners = max_owners
    manager._promotion_reserve_ratio = reserve_ratio
    manager._promotion_plans = {}
    manager._promotion_scans = {}
    manager._promotion_queue = OrderedDict()
    manager._promotion_wait_started_ns = {}
    manager._promotion_bypass = set()
    manager._transfer_jobs = {}
    manager.secondary_tiers = [tier] if tier is not None else []
    manager._job_id_counter = 0
    manager._pending_load_submissions = {}
    manager._processed_jobs_this_step = False
    manager._request_level_tiers = defaultdict(set)
    manager.events = None
    manager._backing_mode = "eager"
    return manager


def test_tiering_reserves_complete_prefix_once_and_pins_until_gpu_prepare():
    ready, cold_a, cold_b = _key(21), _key(22), _key(23)
    context = ReqContext("r1")
    primary = _PrefixPrimary(capacity=4, ready=[ready])
    tier = _PrefixTier([cold_a, cold_b])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(ready, context) is True
    assert manager.lookup(cold_a, context) is None
    assert manager.lookup(cold_b, context) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[cold_a, cold_b]]
    assert tier.jobs[0].keys == [cold_a, cold_b]
    assert primary.pin_counts[ready] == 1
    assert set(manager._promotion_plans) == {"r1"}
    reserved = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_plan_reserved"
    ]
    assert reserved[-1]["request_id"] == "r1"
    assert reserved[-1]["cpu_capacity_blocks"] == 4
    assert reserved[-1]["queue_wait_us"] >= 0.0

    tier.finish()
    manager._processed_jobs_this_step = False
    assert manager.lookup(cold_a, context) is True
    assert primary.pin_counts[cold_a] == 1
    assert primary.pin_counts[cold_b] == 1

    manager.prepare_load([ready, cold_a, cold_b], context)
    assert manager._promotion_plans == {}
    assert all(primary.pin_counts[key] == 1 for key in (ready, cold_a, cold_b))
    manager.complete_load([ready, cold_a, cold_b], context)
    assert all(primary.pin_counts[key] == 0 for key in (ready, cold_a, cold_b))


def test_tiering_rejects_prefix_larger_than_cpu_reservation_without_partial_write():
    keys = [_key(24), _key(25), _key(26)]
    context = ReqContext("too-large")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier(keys)
    manager = _lookup_manager(primary, tier)

    assert all(manager.lookup(key, context) is None for key in keys)
    manager.on_schedule_end()

    assert "too-large" in manager._promotion_bypass
    assert primary.prepare_write_calls == []
    assert tier.jobs == []


def test_tiering_allows_bounded_multi_owner_when_combined_prefix_fits():
    keys = [_key(27), _key(28), _key(29)]
    primary = _PrefixPrimary(capacity=3)
    tier = _PrefixTier(keys, max_pending=3)
    manager = _lookup_manager(primary, tier, max_owners=2)

    for index, key in enumerate(keys):
        assert manager.lookup(key, ReqContext(f"r{index}")) is None
    manager.on_schedule_end()

    assert set(manager._promotion_plans) == {"r0", "r1"}
    assert [job.req_context.req_id for job in tier.jobs] == ["r0", "r1"]
    assert "r2" in manager._promotion_queue
    waits = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_reservation_wait"
    ]
    assert waits[-1]["request_id"] == "r2"
    assert waits[-1]["reason"] == "owner_limit"
    assert waits[-1]["owner_limit"] == 2


def test_tiering_rolls_back_ready_pins_when_atomic_allocation_waits():
    ready, cold = _key(30), _key(31)
    context = ReqContext("retry")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(ready, context) is True
    assert manager.lookup(cold, context) is None
    manager.on_schedule_end()

    assert primary.pin_counts[ready] == 0
    assert manager._promotion_plans == {}
    assert "retry" in manager._promotion_queue
    assert tier.jobs == []


def test_tiering_wait_timeout_fails_open_to_recomputation(monkeypatch):
    cold = _key(32)
    primary = _PrefixPrimary(capacity=1)
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier, timeout_ns=5)
    ticks = iter((10, 10, 12, 20, 20, 20))
    monkeypatch.setattr(
        "src.integration.vllm.offloading.manager.time.monotonic_ns",
        lambda: next(ticks),
    )

    assert manager.lookup(cold, ReqContext("stalled")) is None
    manager.on_schedule_end()
    manager._processed_jobs_this_step = False
    assert manager.lookup(cold, ReqContext("stalled")) is None
    manager.on_schedule_end()
    assert "stalled" in manager._promotion_bypass


def test_tiering_releases_assembly_pins_when_gpu_prepare_fails():
    ready, cold = _key(33), _key(34)
    context = ReqContext("gpu-fail")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier)
    manager.lookup(ready, context)
    manager.lookup(cold, context)
    manager.on_schedule_end()
    tier.finish()
    manager._processed_jobs_this_step = False
    manager.lookup(cold, context)
    primary.fail_gpu_prepare = True

    with pytest.raises(RuntimeError, match="boom"):
        manager.prepare_load([ready, cold], context)

    assert manager._promotion_plans == {}
    assert primary.pin_counts[ready] == 0
    assert primary.pin_counts[cold] == 0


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


@pytest.mark.parametrize(
    ("stats", "active_requests", "has_promotion", "expected_reason"),
    [
        ({"pending_read_jobs": 1, "pending_write_jobs": 0}, 0, False,
         "foreground_read_priority"),
        ({"pending_read_jobs": 0, "pending_write_jobs": 1}, 0, False,
         "write_job_budget"),
        ({"pending_read_jobs": 0, "pending_write_jobs": 0}, 1, False,
         "foreground_request_budget"),
        ({"pending_read_jobs": 0, "pending_write_jobs": 0}, 0, True,
         "foreground_read_priority"),
    ],
)
def test_deferred_backing_yields_to_foreground_and_inflight_budgets(
    stats,
    active_requests,
    has_promotion,
    expected_reason,
):
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
    )
    if active_requests:
        coordinator.observe_request([_key(47)], "active")
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._backing_mode = "deferred"
    manager.secondary_tiers = [SimpleNamespace(stats=lambda: stats)]
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary._num_blocks = 2
    primary._get_num_free_blocks = lambda: 0
    primary._recent_store_blocks = 1
    manager.primary_tier = primary
    manager._coordinator = coordinator
    manager._saver_metrics = metrics
    manager._promotion_plans = {"p": object()} if has_promotion else {}
    manager._backing_max_active_requests = 0
    manager._backing_max_inflight_jobs = 1
    manager._backing_defer_reason = None
    manager._backing_high_watermark = 0.8
    manager._backing_low_watermark = 0.7
    manager._backing_pressure_active = False
    manager._backing_reserve_ratio = 0.05

    manager._submit_deferred_backing()

    deferred = [fields for event, fields in metrics.events
                if event == "ssd_backing_deferred"]
    assert deferred[-1]["reason"] == expected_reason


def test_eviction_ghost_hit_updates_the_scoring_weights():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(block_tokens=16, metrics=metrics)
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
    ghost_feedback = [
        fields
        for event, fields in metrics.events
        if event == "policy_feedback" and fields["feedback"] == "ghost_hit"
    ]
    weight_updates = [
        fields for event, fields in metrics.events if event == "policy_weight_update"
    ]
    assert ghost_feedback[-1]["request_id"] == "r2"
    assert weight_updates[-1]["request_id"] == "r2"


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
