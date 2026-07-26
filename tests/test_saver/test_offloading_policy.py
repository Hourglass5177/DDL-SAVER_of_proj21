from collections import OrderedDict, defaultdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.integration.vllm.offloading.manager import (
    _PromotionScan,
    _PromotionJobToken,
    _PromotionWaitState,
    SAVERPrimaryTierOffloadingManager,
    SAVERTieringOffloadingManager,
)
from src.integration.vllm.offloading.metrics import OffloadMetrics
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
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)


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


def test_rejected_sticky_tail_skips_full_policy_evaluation_until_budget_expands(
    monkeypatch,
):
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        store_admission_mode="adaptive",
        store_probation_tokens=16,
    )
    keys = [_key(71), _key(72), _key(73), _key(74)]
    coordinator.observe_request(keys, "r1")
    coordinator.decide_store_prefix(keys, req_id="r1")
    coordinator.finish_request("r1")

    calls = []
    original = coordinator._evaluate_store

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(coordinator, "_evaluate_store", counted)
    coordinator.observe_request(keys, "r2")
    decisions = coordinator.decide_store_prefix(keys, req_id="r2")

    assert calls == [keys[1]]
    assert decisions[keys[1]].admit is True
    assert decisions[keys[2]].admit is False
    assert decisions[keys[3]].admit is False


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

    def flush(self):
        pass


class _LookupCoordinator:
    def __init__(
        self,
        *,
        recompute_cost_us=100_000_000.0,
        load_cost_us=100_000.0,
    ):
        self.recompute_cost_us = recompute_cost_us
        self.load_cost_us = load_cost_us

    def observe_lookup(self, *_args):
        pass

    def observe_recompute_profile(self, *_args):
        pass

    def advance_step(self):
        pass

    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1.0, "accepted")

    def estimate_recompute_cost_us(self, *_args):
        return self.recompute_cost_us

    def estimate_load_cost_us(self, _blocks):
        return self.load_cost_us

    def emit_feature_summary(self):
        pass


class _PrefixPrimary:
    def __init__(self, capacity=8, ready=()):
        self.capacity_blocks = capacity
        self.state = {key: True for key in ready}
        self.prepare_write_calls = []
        self.prepare_read_calls = []
        self.pin_counts = defaultdict(int)
        self.lookup_calls = 0
        self.fail_reservation = False
        self.fail_prepare_read_call = None
        self.fail_gpu_prepare = False

    def lookup(self, key, _context):
        self.lookup_calls += 1
        return self.state.get(key, False)

    def prepare_read(self, keys, _context):
        key_list = list(keys)
        self.prepare_read_calls.append(key_list)
        if self.fail_prepare_read_call == len(self.prepare_read_calls):
            raise RuntimeError("ready pin unavailable")
        for key in key_list:
            assert self.state.get(key) is True
            self.pin_counts[key] += 1
        return CPULoadStoreSpec(list(range(len(key_list))))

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
        self.canceled_jobs = []

    def lookup(self, key, _context):
        return key in self.resident

    def submit_load(self, metadata):
        self.jobs.append(metadata)

    def get_finished_jobs(self):
        jobs, self.finished = self.finished, []
        return jobs

    def finish(self, index=0, success=True):
        self.finished.append(JobResult(self.jobs[index].job_id, success))

    def cancel_load(self, job_id):
        self.canceled_jobs.append(job_id)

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


class _DiagnosticPrefixTier(_PrefixTier):
    def __init__(
        self,
        resident=(),
        max_pending=2,
        submit_error=None,
        receipt_keys=None,
    ):
        super().__init__(resident, max_pending)
        self.receipts = []
        self.outstanding_receipts = []
        self.released_receipts = []
        self.submit_error = submit_error
        self.receipt_keys = receipt_keys

    def acquire_diagnostic_resident_receipt(
        self,
        keys,
        *,
        request_id,
        probe_nonce,
        pair_nonce,
        pair_index,
    ):
        receipt = SimpleNamespace(
            receipt_id=f"receipt-{len(self.receipts) + 1}",
            generation_digest="generation-digest",
            keys=tuple(keys if self.receipt_keys is None else self.receipt_keys),
            request_id=request_id,
            probe_nonce=probe_nonce,
            pair_nonce=pair_nonce,
            pair_index=pair_index,
        )
        self.receipts.append(receipt)
        self.outstanding_receipts.append(receipt)
        return receipt

    def release_diagnostic_resident_receipt(self, receipt, *, reason):
        if receipt in self.outstanding_receipts:
            self.outstanding_receipts.remove(receipt)
        self.released_receipts.append((receipt, reason))
        return True

    def submit_load_with_diagnostic_receipt(self, metadata, receipt):
        assert receipt is self.receipts[-1]
        self.outstanding_receipts.remove(receipt)
        if self.submit_error is not None:
            raise self.submit_error("pre-enqueue failure")
        self.jobs.append(metadata)
        return SimpleNamespace(
            lease_transferred=True,
            executor_enqueued=True,
        )


def _lookup_manager(
    primary,
    tier=None,
    *,
    timeout_ns=30_000_000_000,
    queue_timeout_ns=1_000_000_000,
    queue_safety_factor=2.0,
    max_waiters=64,
    max_owners=2,
    reserve_ratio=1.0,
):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager._coordinator = _LookupCoordinator()
    manager._saver_metrics = _LookupMetrics()
    manager._saver_hash_block_size = 16
    manager._promotion_stall_timeout_ns = timeout_ns
    manager._promotion_queue_hard_timeout_ns = queue_timeout_ns
    manager._promotion_queue_safety_factor = queue_safety_factor
    manager._promotion_max_waiters = max_waiters
    manager._promotion_max_owners = max_owners
    manager._promotion_reserve_ratio = reserve_ratio
    manager._promotion_partial_enabled = True
    manager._promotion_plans = {}
    manager._promotion_scans = {}
    manager._promotion_queue = OrderedDict()
    manager._promotion_ready_fallbacks = {}
    manager._promotion_bypass = set()
    manager._promotion_cutoff_keys = {}
    manager._promotion_reserved_refs = {}
    manager._promotion_job_tokens = {}
    manager._promotion_key_jobs = {}
    manager._gpu_load_secondary_keys = {}
    manager._gpu_load_secondary_positions = {}
    manager._diagnostic_candidates = {}
    manager._transfer_jobs = {}
    manager.secondary_tiers = [tier] if tier is not None else []
    manager._job_id_counter = 0
    manager._pending_load_submissions = {}
    manager._processed_jobs_this_step = False
    manager._request_level_tiers = defaultdict(set)
    manager.events = None
    manager._backing_mode = "eager"
    return manager


def test_same_boundary_diagnostic_gate_attests_and_submits_ssd_only_prefix():
    keys = [_key(17), _key(18)]
    context = ReqContext("candidate")
    primary = _PrefixPrimary(capacity=2)
    tier = _DiagnosticPrefixTier(keys)
    manager = _lookup_manager(primary, tier)
    manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=3,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert all(manager.lookup(key, context) is None for key in keys)
    manager.on_schedule_end()

    assert len(tier.receipts) == 1
    assert tier.receipts[0].keys == tuple(keys)
    assert len(tier.jobs) == 1
    assert manager._promotion_plans["candidate"].diagnostic_receipts == {}
    assert manager._diagnostic_candidates["candidate"].preload_gate_passed is True
    events = [event for event, _fields in manager._saver_metrics.events]
    assert events.index("diagnostic_adapter_attested") < events.index(
        "diagnostic_preload_gate_passed"
    )
    passed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_passed"
    )
    assert passed["gpu_local_tokens"] == 0
    assert passed["receipt_id"] == "receipt-1"
    assert passed["receipt_covered_blocks"] == 2
    assert passed["receipt_covered_key_ids"] == [
        f"{bytes([17]).hex() * 16}:g0",
        f"{bytes([18]).hex() * 16}:g0",
    ]
    assert passed["logical_positions"] == [0, 1]
    assert passed["key_position_pairs"] == [
        {"key_id": f"{bytes([17]).hex() * 16}:g0", "logical_position": 0},
        {"key_id": f"{bytes([18]).hex() * 16}:g0", "logical_position": 1},
    ]
    assert passed["residency_classification"] == {
        "prefix": {
            "blocks": 2,
            "key_ids": [
                f"{bytes([17]).hex() * 16}:g0",
                f"{bytes([18]).hex() * 16}:g0",
            ],
        },
        "primary_ready": {"blocks": 0, "key_ids": []},
        "pending": {"blocks": 0, "key_ids": []},
        "shared_flight": {"blocks": 0, "key_ids": [], "job_ids": []},
        "secondary_lookup_ready": [
            {
                "tier_index": 0,
                "tier_type": "fake-ssd",
                "blocks": 2,
                "key_ids": [
                    f"{bytes([17]).hex() * 16}:g0",
                    f"{bytes([18]).hex() * 16}:g0",
                ],
            }
        ],
        "absent": {"blocks": 0, "key_ids": []},
        "scan_terminated": False,
        "terminal_key_ids": [],
        "fully_ssd_only": True,
    }
    # Once the receipt-backed gate has passed and the SSD→CPU flight has
    # completed, the ordinary public lookup/load path may expose the prefix.
    tier.finish()
    manager._processed_jobs_this_step = False
    assert all(manager.lookup(key, context) is True for key in keys)
    manager.prepare_load(keys, context)
    manager.complete_load(keys, context)
    assert all(primary.pin_counts[key] == 0 for key in keys)


def test_same_boundary_gate_reports_complete_residency_partition_on_failure():
    ready, pending, shared, resident, absent = [_key(value) for value in range(40, 45)]
    context = ReqContext("candidate-residency-partition")
    primary = _PrefixPrimary(capacity=5, ready=[ready])
    primary.state[pending] = None
    tier = _DiagnosticPrefixTier([shared, resident, absent])
    manager = _lookup_manager(primary, tier)
    manager._promotion_key_jobs[shared] = 41
    manager._promotion_job_tokens[41] = _PromotionJobToken(
        req_id="other-request",
        keys=(shared,),
        tier=tier,
    )
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=4,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )
    assert [manager.lookup(key, context) for key in (ready, pending, shared, resident, absent)] == [
        None,
        None,
        None,
        None,
        None,
    ]
    tier.resident.remove(absent)

    manager.on_schedule_end()

    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_failed"
    ]
    assert len(failed) == 1
    assert failed[0]["failure_code"] == "not_ssd_only_same_boundary"
    assert failed[0]["residency_classification"] == {
        "prefix": {
            "blocks": 5,
            "key_ids": [f"{bytes([value]).hex() * 16}:g0" for value in range(40, 45)],
        },
        "primary_ready": {
            "blocks": 1,
            "key_ids": [f"{bytes([40]).hex() * 16}:g0"],
        },
        "pending": {
            "blocks": 1,
            "key_ids": [f"{bytes([41]).hex() * 16}:g0"],
        },
        "shared_flight": {
            "blocks": 1,
            "key_ids": [f"{bytes([42]).hex() * 16}:g0"],
            "job_ids": [41],
        },
        "secondary_lookup_ready": [
            {
                "tier_index": 0,
                "tier_type": "fake-ssd",
                "blocks": 1,
                "key_ids": [f"{bytes([43]).hex() * 16}:g0"],
            }
        ],
        "absent": {
            "blocks": 1,
            "key_ids": [f"{bytes([44]).hex() * 16}:g0"],
        },
        "scan_terminated": False,
        "terminal_key_ids": [],
        "fully_ssd_only": False,
    }
    assert tier.receipts == []
    assert tier.jobs == []
    assert context.req_id in manager._promotion_bypass


def test_same_boundary_gate_rejects_terminated_scan_before_receipt():
    ssd, missing = _key(47), _key(48)
    context = ReqContext("candidate-terminated-scan")
    primary = _PrefixPrimary(capacity=2)
    tier = _DiagnosticPrefixTier([ssd])
    manager = _lookup_manager(primary, tier)
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=7,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert manager.lookup(ssd, context) is None
    assert manager.lookup(missing, context) is None
    scan = manager._promotion_scans[context.req_id]
    assert scan.keys == [ssd]
    assert scan.terminated is True
    assert scan.terminal_key == missing

    manager.on_schedule_end()

    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_failed"
    ]
    assert len(failed) == 1
    classification = failed[0]["residency_classification"]
    assert classification["prefix"] == {
        "blocks": 1,
        "key_ids": [f"{bytes([47]).hex() * 16}:g0"],
    }
    assert classification["secondary_lookup_ready"][0]["key_ids"] == [
        f"{bytes([47]).hex() * 16}:g0"
    ]
    assert classification["scan_terminated"] is True
    assert classification["terminal_key_ids"] == [
        f"{bytes([48]).hex() * 16}:g0"
    ]
    assert classification["fully_ssd_only"] is False
    assert tier.receipts == []
    assert tier.jobs == []


def test_same_boundary_gate_records_initial_completely_missing_key():
    missing = _key(49)
    context = ReqContext("candidate-initially-missing")
    manager = _lookup_manager(_PrefixPrimary(capacity=1))
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=8,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert manager.lookup(missing, context) is None
    scan = manager._promotion_scans[context.req_id]
    assert scan.keys == []
    assert scan.terminated is True
    assert scan.terminal_key == missing

    manager.on_schedule_end()

    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_failed"
    ]
    assert len(failed) == 1
    classification = failed[0]["residency_classification"]
    assert classification["prefix"] == {"blocks": 0, "key_ids": []}
    assert classification["secondary_lookup_ready"] == []
    assert classification["scan_terminated"] is True
    assert classification["terminal_key_ids"] == [
        f"{bytes([49]).hex() * 16}:g0"
    ]
    assert classification["fully_ssd_only"] is False


def test_same_boundary_gate_requires_receipt_coverage_before_passing():
    first, second = _key(50), _key(51)
    context = ReqContext("candidate-receipt-coverage")
    primary = _PrefixPrimary(capacity=2)
    tier = _DiagnosticPrefixTier(
        [first, second],
        receipt_keys=[first],
    )
    manager = _lookup_manager(primary, tier)
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=9,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert manager.lookup(first, context) is None
    assert manager.lookup(second, context) is None
    manager.on_schedule_end()

    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_failed"
    ]
    assert [fields["failure_code"] for fields in failed] == [
        "receipt_coverage_mismatch"
    ]
    assert not [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_passed"
    ]
    assert primary.state == {}
    assert tier.outstanding_receipts == []
    assert tier.released_receipts[-1][1] == "receipt_coverage_mismatch"
    assert tier.jobs == []


def test_same_boundary_cpu_ready_defers_real_scheduler_path_until_gate_failure():
    key = _key(52)
    context = ReqContext("candidate-cpu-ready-deferred")
    primary = _PrefixPrimary(capacity=1, ready=[key])
    tier = _DiagnosticPrefixTier()
    manager = _lookup_manager(primary, tier)
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=11,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )
    # Use vLLM's public scheduler implementation for the lookup phase.  Its
    # None result is the only supported way to defer allocation/load until the
    # manager's on_schedule_end gate has reached a terminal outcome.
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = manager

    assert scheduler._maximal_prefix_lookup([key], context) is None
    assert primary.prepare_read_calls == []
    # update_state_after_alloc deliberately returns before touching scheduler
    # state for zero external tokens; this is the real vLLM boundary invoked
    # after the lookup result above.
    scheduler.update_state_after_alloc(None, None, 0)
    assert primary.prepare_read_calls == []
    with pytest.raises(RuntimeError, match="before preload gate"):
        manager.prepare_load([key], context)
    assert primary.prepare_read_calls == []

    manager.on_schedule_end()

    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_preload_gate_failed"
    ]
    assert [fields["failure_code"] for fields in failed] == [
        "not_ssd_only_same_boundary"
    ]
    assert manager._diagnostic_candidates[context.req_id].preload_gate_passed is False
    assert manager._diagnostic_candidates[context.req_id].failed_reason == (
        "not_ssd_only_same_boundary"
    )
    assert scheduler._maximal_prefix_lookup([key], context) == 0
    assert primary.prepare_read_calls == []
    assert primary.prepare_write_calls == []
    assert tier.receipts == []
    assert tier.jobs == []
    assert manager._promotion_plans == {}
    assert manager._transfer_jobs == {}
    external = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "external_lookup"
    ]
    assert not [fields for fields in external if fields["ready"] is True]
    rejected = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_gpu_load_rejected"
    ]
    assert [fields["failure_code"] for fields in rejected] == [
        "preload_gate_not_terminal"
    ]


def test_same_boundary_pre_gate_bypass_cannot_export_cpu_ready_fallback():
    key = _key(53)
    context = ReqContext("candidate-pre-gate-bypass")
    primary = _PrefixPrimary(capacity=1, ready=[key])
    manager = _lookup_manager(primary)
    assert manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=12,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert manager.lookup(key, context) is None
    manager._mark_promotion_bypass(context.req_id, "waiter_limit")

    assert context.req_id not in manager._promotion_ready_fallbacks
    assert manager.lookup(key, context) is False
    assert primary.prepare_read_calls == []


def test_same_boundary_terminal_binding_replay_preserves_first_failure():
    ready = _key(45)
    context = ReqContext("candidate-terminal-replay")
    primary = _PrefixPrimary(capacity=1, ready=[ready])
    tier = _DiagnosticPrefixTier()
    manager = _lookup_manager(primary, tier)
    binding = {
        "request_id": context.req_id,
        "schema": "saver.same-boundary-preload.v1",
        "probe_nonce": "probe",
        "pair_nonce": "pair",
        "pair_index": 5,
        "gpu_local_tokens": 0,
        "require_gpu_local_absent": True,
    }

    assert manager.bind_diagnostic_candidate(**binding)
    assert manager.lookup(ready, context) is None
    manager.on_schedule_end()

    assert manager._diagnostic_candidates[context.req_id].failed_reason == (
        "not_ssd_only_same_boundary"
    )
    assert manager.bind_diagnostic_candidate(**binding) is False
    assert manager.bind_diagnostic_candidate(
        **(binding | {"pair_nonce": "other"})
    ) is False
    assert manager._diagnostic_candidates[context.req_id].failed_reason == (
        "not_ssd_only_same_boundary"
    )
    adapter_events = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_adapter_attested"
    ]
    assert len(adapter_events) == 1
    conflicts = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_candidate_binding_conflict"
    ]
    assert len(conflicts) == 1
    assert conflicts[0]["failure_code"] == "binding_conflict"
    assert conflicts[0]["root_failure_code"] == "not_ssd_only_same_boundary"
    assert conflicts[0]["existing_identity"]["pair_nonce"] == "pair"
    assert conflicts[0]["incoming_identity"]["pair_nonce"] == "other"
    assert tier.receipts == []
    assert tier.jobs == []


def test_same_boundary_binding_identity_drift_fails_closed_without_reattest():
    manager = _lookup_manager(_PrefixPrimary(capacity=1))
    binding = {
        "request_id": "candidate-binding-conflict",
        "schema": "saver.same-boundary-preload.v1",
        "probe_nonce": "probe",
        "pair_nonce": "pair",
        "pair_index": 10,
        "gpu_local_tokens": 0,
        "require_gpu_local_absent": True,
    }

    assert manager.bind_diagnostic_candidate(**binding)
    assert manager.bind_diagnostic_candidate(
        **(binding | {"gpu_local_tokens": 16})
    ) is False

    assert manager._diagnostic_candidates[binding["request_id"]].failed_reason == (
        "binding_conflict"
    )
    assert binding["request_id"] in manager._promotion_bypass
    adapter_events = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_adapter_attested"
    ]
    assert len(adapter_events) == 1
    conflicts = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "diagnostic_candidate_binding_conflict"
    ]
    assert len(conflicts) == 1
    assert conflicts[0]["root_failure_code"] == "binding_conflict"
    assert conflicts[0]["existing_identity"]["gpu_local_tokens"] == 0
    assert conflicts[0]["incoming_identity"]["gpu_local_tokens"] == 16


def test_same_boundary_diagnostic_gate_rejects_local_gpu_tokens():
    key = _key(19)
    primary = _PrefixPrimary(capacity=1)
    tier = _DiagnosticPrefixTier([key])
    manager = _lookup_manager(primary, tier)

    with pytest.raises(ValueError, match="gpu_local_tokens_present"):
        manager.bind_diagnostic_candidate(
            request_id="candidate-local",
            schema="saver.same-boundary-preload.v1",
            probe_nonce="probe",
            pair_nonce="pair",
            pair_index=4,
            gpu_local_tokens=16,
            require_gpu_local_absent=True,
        )
    manager.reject_diagnostic_candidate(
        request_id="candidate-local",
        reason="adapter_ValueError",
    )

    assert manager.lookup(key, ReqContext("candidate-local")) is False
    assert tier.receipts == []
    assert "candidate-local" in manager._promotion_bypass


@pytest.mark.parametrize("error_type", [MemoryError, ValueError])
def test_same_boundary_submit_exception_releases_all_manager_ownership(
    error_type,
):
    key = _key(20)
    context = ReqContext("candidate-submit-failure")
    primary = _PrefixPrimary(capacity=1)
    tier = _DiagnosticPrefixTier([key], submit_error=error_type)
    manager = _lookup_manager(primary, tier)
    manager.bind_diagnostic_candidate(
        request_id=context.req_id,
        schema="saver.same-boundary-preload.v1",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=6,
        gpu_local_tokens=0,
        require_gpu_local_absent=True,
    )

    assert manager.lookup(key, context) is None
    manager.on_schedule_end()

    assert key not in primary.state
    assert manager._promotion_plans == {}
    assert manager._transfer_jobs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._promotion_reserved_refs == {}
    assert tier.outstanding_receipts == []
    assert tier.jobs == []
    assert context.req_id in manager._promotion_bypass
    failed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_submit_failed"
    ]
    assert failed[-1]["error"] == error_type.__name__


def test_promotion_scan_deduplication_has_linear_equality_work():
    class CountingKey:
        comparisons = 0

        def __init__(self, value):
            self.value = value

        def __hash__(self):
            return self.value

        def __eq__(self, other):
            type(self).comparisons += 1
            return isinstance(other, CountingKey) and self.value == other.value

    scan = _PromotionScan(ReqContext("linear"))
    count = 2048
    for value in range(count):
        SAVERTieringOffloadingManager._append_scan_key(scan, CountingKey(value))
    for value in range(count):
        SAVERTieringOffloadingManager._append_scan_key(scan, CountingKey(value))

    assert len(scan.keys) == count
    assert CountingKey.comparisons <= count * 2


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
    prepared = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_gpu_load_prepared"
    ]
    assert prepared == [
        {
            "success": True,
            "request_id": "r1",
            "blocks": 2,
            "tokens": 32,
        }
    ]
    assert manager._promotion_plans == {}
    assert all(primary.pin_counts[key] == 1 for key in (ready, cold_a, cold_b))
    manager.complete_load([ready, cold_a, cold_b], context)
    completed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_gpu_load_completed"
    ]
    assert completed == [
        {
            "success": True,
            "request_id": "r1",
            "blocks": 2,
            "tokens": 32,
            "completed_key_ids": [
                f"{bytes([22]).hex() * 16}:g0",
                f"{bytes([23]).hex() * 16}:g0",
            ],
            "completed_logical_positions": [1, 2],
            "key_position_pairs": [
                {
                    "key_id": f"{bytes([22]).hex() * 16}:g0",
                    "logical_position": 1,
                },
                {
                    "key_id": f"{bytes([23]).hex() * 16}:g0",
                    "logical_position": 2,
                },
            ],
        }
    ]
    assert all(primary.pin_counts[key] == 0 for key in (ready, cold_a, cold_b))


def test_tiering_restores_largest_complete_prefix_with_recompute_tail():
    keys = [_key(24), _key(25), _key(26)]
    context = ReqContext("too-large")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier(keys)
    manager = _lookup_manager(primary, tier)

    assert all(manager.lookup(key, context) is None for key in keys)
    manager.on_schedule_end()

    assert "too-large" not in manager._promotion_bypass
    assert primary.prepare_write_calls == [keys[:2]]
    assert tier.jobs[0].keys == keys[:2]
    assert manager.lookup(keys[2], context) is False
    truncated = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_prefix_truncated"
    ]
    assert truncated[-1]["selected_blocks"] == 2
    assert truncated[-1]["recompute_tail_blocks"] == 1
    assert truncated[-1]["evidence_contract"] == "saver.partial-prefix.v1"
    assert truncated[-1]["position_source"] == "vllm_prefix_lookup_order"
    assert truncated[-1]["selected_logical_positions"] == [0, 1]
    assert truncated[-1]["first_recomputed_block_position"] == 2
    assert truncated[-1]["requested_logical_blocks"] == 3
    assert truncated[-1]["selected_logical_blocks"] == 2

    tier.finish()
    manager._processed_jobs_this_step = False
    assert manager.lookup(keys[0], context) is True
    manager.prepare_load(keys[:2], context)
    manager.complete_load(keys[:2], context)
    completed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_gpu_load_completed"
    ]
    assert completed[-1]["completed_logical_positions"] == [0, 1]


def test_tiering_never_bridges_a_terminal_prefix_hole():
    first, second, hole, after_hole = (
        _key(24),
        _key(25),
        _key(26),
        _key(27),
    )
    context = ReqContext("hole")
    primary = _PrefixPrimary(capacity=4)
    tier = _PrefixTier([first, second, after_hole])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(first, context) is None
    assert manager.lookup(second, context) is None
    assert manager.lookup(hole, context) is False
    assert manager.lookup(after_hole, context) is False
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[first, second]]
    assert tier.jobs[0].keys == [first, second]


def test_tiering_rejects_mixed_secondary_tiers_without_partial_cpu_publish():
    first, second = _key(28), _key(29)
    context = ReqContext("multi-tier")
    primary = _PrefixPrimary(capacity=2)
    tier_a = _PrefixTier([first])
    tier_b = _PrefixTier([second])
    manager = _lookup_manager(primary, tier_a)
    manager.secondary_tiers = [tier_a, tier_b]

    assert manager.lookup(first, context) is None
    assert manager.lookup(second, context) is None
    manager.on_schedule_end()

    assert primary.state == {}
    assert tier_a.jobs == []
    assert tier_b.jobs == []
    assert "multi-tier" in manager._promotion_bypass


def test_tiering_ignores_pending_tail_outside_selected_prefix():
    first, second, pending_tail = _key(30), _key(31), _key(32)
    context = ReqContext("pending-tail")
    primary = _PrefixPrimary(capacity=2)
    primary.state[pending_tail] = None
    tier = _PrefixTier([first, second])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(first, context) is None
    assert manager.lookup(second, context) is None
    assert manager.lookup(pending_tail, context) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[first, second]]
    assert tier.jobs[0].keys == [first, second]
    assert manager.lookup(pending_tail, context) is False


def test_tiering_disables_partial_prefix_without_simple_geometry_capability():
    keys = [_key(33), _key(34), _key(35)]
    context = ReqContext("complex-geometry")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier(keys)
    manager = _lookup_manager(primary, tier)
    manager._promotion_partial_enabled = False

    assert all(manager.lookup(key, context) is None for key in keys)
    manager.on_schedule_end()

    assert primary.prepare_write_calls == []
    assert tier.jobs == []
    assert "complex-geometry" in manager._promotion_bypass


def test_tiering_drops_late_promotion_completion_after_owner_release():
    keys = [_key(24), _key(25)]
    context = ReqContext("late-owner")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier(keys)
    manager = _lookup_manager(primary, tier)

    assert all(manager.lookup(key, context) is None for key in keys)
    manager.on_schedule_end()
    assert all(primary.state[key] is None for key in keys)

    manager._release_promotion_plan("late-owner", "request_finished")
    tier.finish()
    manager._process_finished_jobs()

    assert all(key not in primary.state for key in keys)
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    dropped = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_late_completion_dropped"
    ]
    assert dropped[-1]["reason"] == "request_finished"
    assert dropped[-1]["job_success"] is True


def test_released_promotion_owner_does_not_consume_the_owner_limit():
    first, second = _key(36), _key(37)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([first, second], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=1)

    assert manager.lookup(first, ReqContext("released")) is None
    manager.on_schedule_end()
    manager._release_promotion_plan("released", "request_finished")

    assert "released" not in manager._promotion_plans
    assert manager._active_promotion_owners() == 0
    assert manager.lookup(second, ReqContext("replacement")) is None
    manager.on_schedule_end()

    assert "released" not in manager._promotion_plans
    assert not manager._promotion_plans["replacement"].ownership_released
    assert manager._active_promotion_owners() == 1
    assert [job.req_context.req_id for job in tier.jobs] == [
        "released",
        "replacement",
    ]


def test_single_promotion_job_completion_refreshes_plan_progress(monkeypatch):
    key = _key(38)
    context = ReqContext("single-progress")
    primary = _PrefixPrimary(capacity=1)
    tier = _PrefixTier([key])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(key, context) is None
    manager.on_schedule_end()
    plan = manager._promotion_plans[context.req_id]
    refreshed_ns = plan.last_progress_ns + 123
    tier.finish()
    monkeypatch.setattr(
        "src.integration.vllm.offloading.manager.time.monotonic_ns",
        lambda: refreshed_ns,
    )

    manager._process_finished_jobs()

    assert plan.last_progress_ns == refreshed_ns
    assert plan.pending_keys == set()
    assert plan.job_ids == set()
    completed = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_job_completed"
    ]
    assert completed[-1]["request_id"] == context.req_id


@pytest.mark.parametrize(
    "producer_outcome",
    ["success", "producer_canceled", "load_failed"],
)
def test_same_step_requests_share_one_prefix_promotion_producer(producer_outcome):
    key = _key(43)
    producer = ReqContext("shared-producer")
    consumer = ReqContext("shared-consumer")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([key], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=2)

    assert manager.lookup(key, producer) is None
    assert manager.lookup(key, consumer) is None
    manager.on_schedule_end()

    assert len(tier.jobs) == 1
    assert primary.prepare_write_calls == [[key]]

    if producer_outcome == "producer_canceled":
        manager.on_request_finished(producer)
        assert tier.canceled_jobs == []
        tier.finish(success=True)
        manager._processed_jobs_this_step = False
        assert manager.lookup(key, consumer) is True
        manager.prepare_load([key], consumer)
        manager.complete_load([key], consumer)
        manager.on_request_finished(consumer)
    elif producer_outcome == "load_failed":
        tier.finish(success=False)
        manager._processed_jobs_this_step = False
        assert manager.lookup(key, producer) is False
        assert manager.lookup(key, consumer) is False
        manager.on_request_finished(producer)
        manager.on_request_finished(consumer)
    else:
        tier.finish(success=True)
        manager._processed_jobs_this_step = False
        assert manager.lookup(key, producer) is True
        assert manager.lookup(key, consumer) is True
        for context in (producer, consumer):
            manager.prepare_load([key], context)
            manager.complete_load([key], context)
            manager.on_request_finished(context)

    mismatch = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback"
        and fields.get("reason") == "reservation_contract_mismatch"
    ]
    assert mismatch == []
    assert len(tier.jobs) == 1
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._transfer_jobs == {}
    assert all(count == 0 for count in primary.pin_counts.values())


def test_request_finished_snapshot_exposes_live_shared_flight_then_final_zero():
    key = _key(44)
    producer = ReqContext("snapshot-producer")
    consumer = ReqContext("snapshot-consumer")
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([key], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=2)

    assert manager.lookup(key, producer) is None
    assert manager.lookup(key, consumer) is None
    manager.on_schedule_end()
    manager.on_request_finished(producer)

    snapshots = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_state_snapshot"
    ]
    assert snapshots[-1]["trigger"] == "request_finished"
    assert snapshots[-1]["request_id"] == producer.req_id
    assert snapshots[-1]["key_flights"] == 1
    assert snapshots[-1]["job_tokens"] == 1
    assert snapshots[-1]["staging_blocks"] == 1

    tier.finish()
    manager._processed_jobs_this_step = False
    assert manager.lookup(key, consumer) is True
    manager.prepare_load([key], consumer)
    manager.complete_load([key], consumer)
    manager.on_request_finished(consumer)

    final = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_state_snapshot"
        and fields["trigger"] == "request_finished"
    ][-1]
    for field in (
        "active_plans",
        "key_flights",
        "job_tokens",
        "deferred_requests",
        "reserved_refs",
        "staging_blocks",
    ):
        assert final[field] == 0


def test_same_step_reservation_reclassifies_a_ready_key_evicted_by_prior_owner():
    first_key, evicted_ready, second_cold = _key(80), _key(81), _key(82)

    class EvictingPrimary(_PrefixPrimary):
        def prepare_write(self, keys, context):
            if not self.prepare_write_calls:
                self.state.pop(evicted_ready, None)
            return super().prepare_write(keys, context)

    primary = EvictingPrimary(capacity=3, ready=[evicted_ready])
    tier = _PrefixTier([first_key, evicted_ready, second_cold], max_pending=3)
    manager = _lookup_manager(primary, tier, max_owners=2)
    first = ReqContext("reserve-first")
    second = ReqContext("reserve-second")

    assert manager.lookup(first_key, first) is None
    assert manager.lookup(evicted_ready, second) is True
    assert manager.lookup(second_cold, second) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[first_key], [evicted_ready, second_cold]]
    assert [job.keys for job in tier.jobs] == [
        [first_key],
        [evicted_ready, second_cold],
    ]
    assert manager._promotion_plans[second.req_id].secondary_keys == {
        evicted_ready,
        second_cold,
    }
    assert second.req_id not in manager._promotion_bypass


@pytest.mark.parametrize("completion_order", [(0, 1), (1, 0)])
def test_partially_overlapping_prefix_waits_for_every_shared_flight(
    completion_order,
):
    key_a, key_b, key_c = _key(65), _key(66), _key(67)
    first = ReqContext("overlap-first")
    second = ReqContext("overlap-second")
    primary = _PrefixPrimary(capacity=3)
    tier = _PrefixTier([key_a, key_b, key_c], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=2)

    assert manager.lookup(key_a, first) is None
    assert manager.lookup(key_b, first) is None
    assert manager.lookup(key_b, second) is None
    assert manager.lookup(key_c, second) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[key_a, key_b], [key_c]]
    assert [job.keys for job in tier.jobs] == [[key_a, key_b], [key_c]]

    tier.finish(index=completion_order[0], success=True)
    manager._process_finished_jobs()
    assert manager.lookup(key_b, second) is None
    assert manager.lookup(key_c, second) is None

    tier.finish(index=completion_order[1], success=True)
    manager._process_finished_jobs()
    assert manager.lookup(key_a, first) is True
    assert manager.lookup(key_b, first) is True
    assert manager.lookup(key_b, second) is True
    assert manager.lookup(key_c, second) is True

    manager.prepare_load([key_a, key_b], first)
    manager.complete_load([key_a, key_b], first)
    manager.on_request_finished(first)
    manager.prepare_load([key_b, key_c], second)
    manager.complete_load([key_b, key_c], second)
    manager.on_request_finished(second)

    assert len(tier.jobs) == 2
    assert manager._promotion_key_jobs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._transfer_jobs == {}
    assert manager._promotion_reserved_refs == {}
    assert all(count == 0 for count in primary.pin_counts.values())


def test_partial_overlap_fresh_flight_failure_only_fails_its_consumer():
    key_a, key_b, key_c = _key(68), _key(69), _key(70)
    first = ReqContext("overlap-success")
    second = ReqContext("overlap-failure")
    primary = _PrefixPrimary(capacity=3)
    tier = _PrefixTier([key_a, key_b, key_c], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=2)

    for key in (key_a, key_b):
        assert manager.lookup(key, first) is None
    for key in (key_b, key_c):
        assert manager.lookup(key, second) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[key_a, key_b], [key_c]]
    assert [job.keys for job in tier.jobs] == [[key_a, key_b], [key_c]]

    tier.finish(index=0, success=True)
    manager._process_finished_jobs()
    assert manager.lookup(key_b, second) is None
    assert manager.lookup(key_c, second) is None

    tier.finish(index=1, success=False)
    manager._process_finished_jobs()
    assert manager.lookup(key_a, first) is True
    assert manager.lookup(key_b, first) is True
    assert manager.lookup(key_b, second) is False
    assert manager.lookup(key_c, second) is False

    manager.prepare_load([key_a, key_b], first)
    manager.complete_load([key_a, key_b], first)
    manager.on_request_finished(first)
    manager.on_request_finished(second)

    mismatch = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback"
        and fields.get("reason") == "reservation_contract_mismatch"
    ]
    assert mismatch == []
    assert len(tier.jobs) == 2
    assert manager._promotion_key_jobs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._transfer_jobs == {}
    assert manager._promotion_reserved_refs == {}
    assert all(count == 0 for count in primary.pin_counts.values())


def test_promotion_submit_exception_rolls_back_every_reservation():
    class RaisingTier(_PrefixTier):
        def submit_load(self, metadata):
            raise RuntimeError("submit failed")

    key = _key(39)
    context = ReqContext("submit-error")
    primary = _PrefixPrimary(capacity=1)
    tier = RaisingTier([key])
    manager = _lookup_manager(primary, tier)

    assert manager.lookup(key, context) is None
    manager.on_schedule_end()

    assert context.req_id in manager._promotion_bypass
    assert context.req_id not in manager._promotion_plans
    assert context.req_id not in manager._promotion_queue
    assert context.req_id not in manager._promotion_scans
    assert manager._transfer_jobs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._promotion_reserved_refs == {}
    assert key not in primary.state
    assert primary.pin_counts[key] == 0
    reserved = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_plan_reserved" and fields["request_id"] == context.req_id
    ]
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == context.req_id
    ]
    assert len(reserved) == 1
    assert len(fallback) == 1
    assert fallback[0]["reason"] == "ssd_load_submit_failed"
    assert fallback[0]["fallback_stage"] == "during_io"
    assert fallback[0]["queue_terminal_reason"] is None
    event_names = [event for event, _fields in manager._saver_metrics.events]
    assert event_names.index("promotion_plan_reserved") < event_names.index(
        "promotion_fallback"
    )


def test_shared_flight_loss_keeps_the_single_reserved_queue_terminal():
    class VanishingTokenDict(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.get_calls = 0

        def get(self, key, default=None):
            self.get_calls += 1
            if self.get_calls >= 2:
                return default
            return super().get(key, default)

    key = _key(152)
    context = ReqContext("shared-flight-lost")
    primary = _PrefixPrimary(capacity=1)
    primary.state[key] = None
    tier = _PrefixTier([key])
    manager = _lookup_manager(primary, tier)
    job_id = 991
    manager._promotion_key_jobs[key] = job_id
    manager._promotion_job_tokens = VanishingTokenDict(
        {
            job_id: _PromotionJobToken(
                req_id="producer",
                keys=(key,),
                tier=tier,
                consumers={"producer"},
            )
        }
    )

    assert manager.lookup(key, context) is None
    manager.on_schedule_end()

    reserved = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_plan_reserved" and fields["request_id"] == context.req_id
    ]
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == context.req_id
    ]
    assert len(reserved) == 1
    assert len(fallback) == 1
    assert fallback[0]["reason"] == "shared_flight_lost"
    assert fallback[0]["fallback_stage"] == "during_io"
    assert fallback[0]["queue_terminal_reason"] is None
    assert context.req_id not in manager._promotion_queue
    assert context.req_id not in manager._promotion_plans


def test_stale_ready_only_scan_is_removed_from_the_wait_queue():
    key = _key(40)
    context = ReqContext("stale-ready")
    primary = _PrefixPrimary(capacity=1, ready=[key])
    tier = _PrefixTier()
    manager = _lookup_manager(primary, tier)
    scan = manager._queue_scan(context)
    manager._append_scan_key(scan, key)
    scan.ready_keys.add(key)

    manager.on_schedule_end()

    assert context.req_id not in manager._promotion_queue
    assert context.req_id not in manager._promotion_scans


def test_tiering_shutdown_clears_all_promotion_state_and_reservations():
    active_key, queued_key = _key(41), _key(42)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([active_key, queued_key])
    manager = _lookup_manager(primary, tier, max_owners=1)

    assert manager.lookup(active_key, ReqContext("active")) is None
    manager.on_schedule_end()
    assert manager.lookup(queued_key, ReqContext("queued")) is None
    manager._promotion_bypass.add("stale-bypass")
    manager._promotion_cutoff_keys["stale-cutoff"] = {queued_key}

    manager.shutdown()

    assert manager._promotion_plans == {}
    assert manager._promotion_scans == {}
    assert manager._promotion_queue == OrderedDict()
    assert manager._promotion_ready_fallbacks == {}
    assert manager._promotion_bypass == set()
    assert manager._promotion_cutoff_keys == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._promotion_reserved_refs == {}
    assert manager._transfer_jobs == {}
    assert all(value is not None for value in primary.state.values())
    assert all(count == 0 for count in primary.pin_counts.values())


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


def test_tiering_queue_hard_timeout_fails_open_to_recomputation(monkeypatch):
    cold = _key(32)
    primary = _PrefixPrimary(capacity=1)
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier, queue_timeout_ns=5)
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
    fallbacks = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback"
    ]
    assert fallbacks[-1]["reason"] == "resource_wait_budget_exhausted"


def test_resource_wait_without_cost_or_cpu_allocation_fails_open_immediately():
    cold = _key(130)
    primary = _PrefixPrimary(capacity=1)
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier)
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=None,
        load_cost_us=100.0,
    )
    context = ReqContext("cost-unavailable")

    assert manager.lookup(cold, context) is None
    manager.on_schedule_end()

    assert context.req_id in manager._promotion_bypass
    assert context.req_id not in manager._promotion_queue
    assert manager._promotion_plans == {}
    assert primary.pin_counts[cold] == 0
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback"
    ][-1]
    assert fallback["reason"] == "resource_wait_cost_unavailable"
    assert fallback["queue_terminal_reason"] == "resource_wait_cost_unavailable"
    assert fallback["fallback_stage"] == "before_io"


def test_before_io_fallback_preserves_only_contiguous_ready_cpu_prefix():
    ready_a, ready_b, cold, tail = (_key(value) for value in range(147, 151))
    context = ReqContext("ready-prefix-fallback")
    primary = _PrefixPrimary(capacity=3, ready=[ready_a, ready_b])
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier)
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=None,
        load_cost_us=100.0,
    )

    assert manager.lookup(ready_a, context) is True
    assert manager.lookup(ready_b, context) is True
    assert manager.lookup(cold, context) is None
    assert manager.lookup(tail, context) is False
    manager.on_schedule_end()

    fallback_prefix = manager._promotion_ready_fallbacks[context.req_id]
    assert fallback_prefix.keys == (ready_a, ready_b)
    assert manager.lookup(ready_a, context) is True
    assert manager.lookup(ready_b, context) is True
    assert manager.lookup(cold, context) is False
    assert manager.lookup(tail, context) is False
    assert primary.pin_counts[ready_a] == 1
    assert primary.pin_counts[ready_b] == 1
    assert primary.state[ready_a] is True
    assert primary.state[ready_b] is True
    assert manager._promotion_plans == {}
    fallback_lookup = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "external_lookup" and fields.get("fallback_cpu_ready")
    ][-1]
    assert fallback_lookup["ready"] is False
    assert fallback_lookup["blocks"] == 0
    assert fallback_lookup["tokens"] == 0

    # Simulate a forced eviction despite the temporary pin. The observed miss
    # latches the whole fallback closed rather than exposing a stale CPU hit.
    primary.state.pop(ready_b)
    assert manager.lookup(ready_b, context) is False
    assert manager.lookup(ready_a, context) is False
    assert manager._promotion_ready_fallbacks[context.req_id].invalidated
    assert primary.pin_counts[ready_a] == 1
    assert primary.pin_counts[ready_b] == 1

    manager.on_request_finished(context)
    assert context.req_id not in manager._promotion_ready_fallbacks
    assert primary.pin_counts[ready_a] == 0
    assert primary.pin_counts[ready_b] == 0


def _trigger_before_io_ready_fallback(primary, tier, context, keys):
    manager = _lookup_manager(primary, tier)
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=None,
        load_cost_us=100.0,
    )
    for key in keys:
        manager.lookup(key, context)
    manager.on_schedule_end()
    return manager


def test_ready_prefix_fallback_lookup_is_linear_after_one_atomic_pin():
    ready_keys = [_key(value) for value in range(1, 65)]
    cold = _key(65)
    context = ReqContext("ready-prefix-linear")
    primary = _PrefixPrimary(capacity=65, ready=ready_keys)
    primary.fail_reservation = True
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([cold]),
        context,
        [*ready_keys, cold],
    )

    fallback = manager._promotion_ready_fallbacks[context.req_id]
    assert fallback.keys == tuple(ready_keys)
    assert primary.prepare_read_calls[-1] == ready_keys
    assert all(primary.pin_counts[key] == 1 for key in ready_keys)

    prepare_calls = len(primary.prepare_read_calls)
    primary.lookup_calls = 0
    assert all(manager.lookup(key, context) is True for key in ready_keys)
    assert primary.lookup_calls == len(ready_keys)
    assert len(primary.prepare_read_calls) == prepare_calls

    manager.on_request_finished(context)
    assert all(primary.pin_counts[key] == 0 for key in ready_keys)


def test_ready_prefix_fallback_keeps_multi_kv_groups_whole():
    complete_g0, complete_g1 = _group_key(71, 0), _group_key(71, 1)
    partial_g0, partial_g1 = _group_key(72, 0), _group_key(72, 1)
    context = ReqContext("ready-prefix-multi-kv")
    primary = _PrefixPrimary(
        capacity=4,
        ready=[complete_g0, complete_g1, partial_g0],
    )
    primary.fail_reservation = True
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([partial_g1]),
        context,
        [complete_g0, complete_g1, partial_g0, partial_g1],
    )

    fallback = manager._promotion_ready_fallbacks[context.req_id]
    assert fallback.keys == (complete_g0, complete_g1)
    assert manager.lookup(complete_g0, context) is True
    assert manager.lookup(complete_g1, context) is True
    assert manager.lookup(partial_g0, context) is False
    assert primary.pin_counts[complete_g0] == 1
    assert primary.pin_counts[complete_g1] == 1
    assert primary.pin_counts[partial_g0] == 0

    manager.on_request_finished(context)
    assert primary.pin_counts[complete_g0] == 0
    assert primary.pin_counts[complete_g1] == 0


def test_ready_prefix_fallback_drops_whole_prefix_when_atomic_pin_fails():
    ready, cold = _key(73), _key(74)
    context = ReqContext("ready-prefix-pin-failed")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    primary.fail_reservation = True
    # The first pin is the ordinary reservation attempt; make the fallback's
    # single atomic pin acquisition fail instead.
    primary.fail_prepare_read_call = 2
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([cold]),
        context,
        [ready, cold],
    )

    assert context.req_id not in manager._promotion_ready_fallbacks
    assert primary.pin_counts[ready] == 0
    assert manager.lookup(ready, context) is False


def test_ready_prefix_fallback_releases_pins_after_gpu_prepare():
    ready, cold = _key(75), _key(76)
    context = ReqContext("ready-prefix-gpu-prepare")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    primary.fail_reservation = True
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([cold]),
        context,
        [ready, cold],
    )

    assert primary.pin_counts[ready] == 1
    manager.prepare_load([ready], context)
    assert context.req_id not in manager._promotion_ready_fallbacks
    # The regular GPU-load reference remains until complete_load; only the
    # temporary fallback pin was released by prepare_load.
    assert primary.pin_counts[ready] == 1
    manager.complete_load([ready], context)
    assert primary.pin_counts[ready] == 0


def test_ready_prefix_fallback_releases_pins_when_gpu_prepare_raises():
    ready, cold = _key(77), _key(78)
    context = ReqContext("ready-prefix-gpu-failed")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    primary.fail_reservation = True
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([cold]),
        context,
        [ready, cold],
    )

    primary.fail_gpu_prepare = True
    with pytest.raises(RuntimeError, match="boom"):
        manager.prepare_load([ready], context)

    assert context.req_id not in manager._promotion_ready_fallbacks
    assert primary.pin_counts[ready] == 0


def test_ready_prefix_fallback_shutdown_releases_temporary_pins():
    ready, cold = _key(79), _key(80)
    context = ReqContext("ready-prefix-shutdown")
    primary = _PrefixPrimary(capacity=2, ready=[ready])
    primary.fail_reservation = True
    manager = _trigger_before_io_ready_fallback(
        primary,
        _PrefixTier([cold]),
        context,
        [ready, cold],
    )

    assert primary.pin_counts[ready] == 1
    manager.shutdown()
    assert manager._promotion_ready_fallbacks == {}
    assert primary.pin_counts[ready] == 0


def test_owner_wait_not_beneficial_fails_open_instead_of_deferring():
    first_key, second_key = _key(131), _key(132)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([first_key, second_key], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=1)
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=1_000.0,
        load_cost_us=1_000.0,
    )
    first = ReqContext("owner-active")
    second = ReqContext("owner-not-beneficial")

    assert manager.lookup(first_key, first) is None
    manager.on_schedule_end()
    assert manager.lookup(second_key, second) is None
    manager.on_schedule_end()

    assert second.req_id in manager._promotion_bypass
    assert second.req_id not in manager._promotion_queue
    assert second.req_id not in manager._promotion_plans
    assert primary.pin_counts[second_key] == 0
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == second.req_id
    ][-1]
    assert fallback["reason"] == "resource_wait_not_beneficial"
    assert fallback["queue_position"] == 0
    assert fallback["queue_attempt"] == 1
    assert fallback["predicted_wait_us"] == 1_000.0


def test_queue_retry_reuses_its_sticky_policy_load_decision():
    class CountingLoadCoordinator(_LookupCoordinator):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def decide_load(self, *args, **kwargs):
            self.calls += 1
            return super().decide_load(*args, **kwargs)

    cold = _key(142)
    primary = _PrefixPrimary(capacity=1)
    primary.fail_reservation = True
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier)
    coordinator = CountingLoadCoordinator()
    manager._coordinator = coordinator
    context = ReqContext("sticky-policy-retry")

    assert manager.lookup(cold, context) is None
    manager.on_schedule_end()
    assert manager.lookup(cold, context) is None
    manager.on_schedule_end()

    assert coordinator.calls == 1
    assert context.req_id in manager._promotion_queue
    state = manager._promotion_queue[context.req_id]
    assert state.policy_load_admit is True
    assert state.policy_load_reason == "accepted"


def test_policy_rejection_happens_before_owner_resource_wait():
    class RejectingLoadCoordinator(_LookupCoordinator):
        def decide_load(self, *_args, **kwargs):
            if kwargs["req_id"] == "policy-first-owner":
                return SAVERDecision("load", True, Tier.GPU, 1.0, "accepted")
            return SAVERDecision("load", False, None, 0.0, "no_benefit")

    first_key, rejected_key = _key(138), _key(139)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([first_key, rejected_key], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=1)
    manager._coordinator = RejectingLoadCoordinator()
    first = ReqContext("policy-first-owner")
    rejected = ReqContext("policy-before-wait")

    assert manager.lookup(first_key, first) is None
    manager.on_schedule_end()
    assert manager.lookup(rejected_key, rejected) is None
    manager.on_schedule_end()

    assert rejected.req_id in manager._promotion_bypass
    assert rejected.req_id not in manager._promotion_queue
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == rejected.req_id
    ][-1]
    assert fallback["reason"] == "policy_no_benefit"
    assert not any(
        event == "promotion_reservation_wait" and fields["request_id"] == rejected.req_id
        for event, fields in manager._saver_metrics.events
    )


def test_waiting_fifo_head_prevents_later_waiter_from_leapfrogging():
    first_key, later_key = _key(140), _key(141)
    primary = _PrefixPrimary(capacity=2)
    primary.fail_reservation = True
    tier = _PrefixTier([first_key, later_key])
    manager = _lookup_manager(primary, tier)
    first = ReqContext("fifo-head")
    later = ReqContext("fifo-later")

    assert manager.lookup(first_key, first) is None
    assert manager.lookup(later_key, later) is None
    manager.on_schedule_end()

    waits = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_reservation_wait"
    ]
    assert [fields["request_id"] for fields in waits] == [
        first.req_id,
        later.req_id,
    ]
    assert list(manager._promotion_queue) == [first.req_id, later.req_id]
    assert later.req_id not in manager._promotion_bypass
    assert manager._promotion_queue[later.req_id].budget_ns is not None
    assert primary.prepare_write_calls == [[first_key]]


def test_fifo_successors_preflight_heterogeneous_waits_without_reservation():
    class HeterogeneousCoordinator(_LookupCoordinator):
        def estimate_recompute_cost_us(self, req_id, _saved_tokens):
            return {
                "fifo-head-budget": 100_000_000.0,
                "fifo-low-benefit": 100.0,
                "fifo-missing-cost": None,
                "fifo-useful": 100_000_000.0,
            }[req_id]

        def estimate_load_cost_us(self, _blocks):
            return 100.0

    keys = [_key(value) for value in range(143, 147)]
    primary = _PrefixPrimary(capacity=4)
    primary.fail_reservation = True
    tier = _PrefixTier(keys)
    manager = _lookup_manager(
        primary,
        tier,
        queue_safety_factor=1_000_000.0,
    )
    manager._coordinator = HeterogeneousCoordinator()
    head = ReqContext("fifo-head-budget")
    low_benefit = ReqContext("fifo-low-benefit")
    missing_cost = ReqContext("fifo-missing-cost")
    useful = ReqContext("fifo-useful")

    for key, context in zip(keys, (head, low_benefit, missing_cost, useful)):
        assert manager.lookup(key, context) is None
    manager.on_schedule_end()

    assert primary.prepare_write_calls == [[keys[0]]]
    assert low_benefit.req_id in manager._promotion_bypass
    assert missing_cost.req_id in manager._promotion_bypass
    assert useful.req_id in manager._promotion_queue
    assert manager._promotion_queue[useful.req_id].budget_ns is not None
    assert manager._promotion_queue[useful.req_id].policy_load_admit is True
    fallbacks = {
        fields["request_id"]: fields["reason"]
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback"
    }
    assert fallbacks[low_benefit.req_id] == "resource_wait_not_beneficial"
    assert fallbacks[missing_cost.req_id] == "resource_wait_cost_unavailable"


def test_owner_release_admits_a_fifo_waiter_before_its_cost_budget_expires():
    first_key, second_key = _key(133), _key(134)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([first_key, second_key], max_pending=2)
    manager = _lookup_manager(primary, tier, max_owners=1)
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=100_000_000.0,
        load_cost_us=100_000.0,
    )
    first = ReqContext("owner-release-first")
    second = ReqContext("owner-release-second")

    assert manager.lookup(first_key, first) is None
    manager.on_schedule_end()
    assert manager.lookup(second_key, second) is None
    manager.on_schedule_end()
    assert second.req_id in manager._promotion_queue

    tier.finish(index=0)
    manager._process_finished_jobs()
    manager.on_request_finished(first)
    manager._processed_jobs_this_step = False
    assert manager.lookup(second_key, second) is None
    manager.on_schedule_end()

    assert second.req_id in manager._promotion_plans
    assert second.req_id not in manager._promotion_queue
    reserved = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_plan_reserved" and fields["request_id"] == second.req_id
    ][-1]
    assert reserved["queue_attempt"] >= 1
    assert reserved["queue_budget_us"] is not None
    assert reserved["queue_terminal_reason"] is None


def test_wait_deadline_does_not_extend_when_resource_reason_changes():
    manager = _lookup_manager(_PrefixPrimary(), _PrefixTier())
    manager._coordinator = _LookupCoordinator(
        recompute_cost_us=10_000.0,
        load_cost_us=10.0,
    )
    req_id = "stable-deadline"
    manager._enter_promotion_wait(req_id, 100)

    assert not manager._wait_for_promotion_resource(
        req_id,
        "owner_limit",
        prefix_blocks=1,
        missing_blocks=1,
        reserve_limit_blocks=1,
        reserved_union_blocks=1,
        saved_tokens=16,
        load_blocks=1,
        now_ns=100,
    )
    first_deadline = manager._promotion_queue[req_id].deadline_ns
    assert not manager._wait_for_promotion_resource(
        req_id,
        "ssd_read_slot",
        prefix_blocks=1,
        missing_blocks=1,
        reserve_limit_blocks=1,
        reserved_union_blocks=1,
        saved_tokens=16,
        load_blocks=1,
        now_ns=101,
    )
    state = manager._promotion_queue[req_id]
    assert state.deadline_ns == first_deadline
    assert state.attempt == 2
    assert state.reason == "ssd_read_slot"


def test_waiter_limit_fails_open_without_creating_a_deferred_request():
    first_key, rejected_key = _key(135), _key(136)
    primary = _PrefixPrimary(capacity=2)
    tier = _PrefixTier([first_key, rejected_key])
    manager = _lookup_manager(primary, tier, max_waiters=1)
    first = ReqContext("only-waiter")
    rejected = ReqContext("waiter-limit")

    assert manager.lookup(first_key, first) is None
    assert manager.lookup(rejected_key, rejected) is False

    assert list(manager._promotion_queue) == [first.req_id]
    assert rejected.req_id in manager._promotion_bypass
    assert rejected.req_id not in manager._promotion_scans
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == rejected.req_id
    ][-1]
    assert fallback["reason"] == "waiter_limit"
    assert fallback["queue_terminal_reason"] == "waiter_limit"
    assert fallback["queue_position"] == 1


def test_active_io_stall_timeout_remains_separate_from_queue_budget(monkeypatch):
    cold = _key(137)
    primary = _PrefixPrimary(capacity=1)
    tier = _PrefixTier([cold])
    manager = _lookup_manager(primary, tier, timeout_ns=5, queue_timeout_ns=1_000_000)
    context = ReqContext("active-io-stall")

    assert manager.lookup(cold, context) is None
    manager.on_schedule_end()
    plan = manager._promotion_plans[context.req_id]
    plan.last_progress_ns = 0
    monkeypatch.setattr(
        "src.integration.vllm.offloading.manager.time.monotonic_ns",
        lambda: 10,
    )
    manager._finalize_promotion_scans()

    assert context.req_id in manager._promotion_bypass
    fallback = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_fallback" and fields["request_id"] == context.req_id
    ][-1]
    assert fallback["reason"] == "owner_stall_fallback"
    assert fallback["fallback_stage"] == "during_io"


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
    assert not any(
        event in {"promotion_gpu_load_prepared", "promotion_gpu_load_completed"}
        for event, _fields in manager._saver_metrics.events
    )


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


def test_foreground_request_is_counted_before_a_complete_block_exists():
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
    )

    coordinator.begin_request("early-request")
    assert coordinator.active_request_count() == 1

    coordinator.observe_request([], "early-request")
    assert coordinator.active_request_count() == 1

    coordinator.finish_request("early-request")
    assert coordinator.active_request_count() == 0


@pytest.mark.parametrize("failure_site", ["profile", "super"])
def test_new_request_failure_rolls_back_only_its_active_registration(
    monkeypatch,
    failure_site,
):
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
    )
    coordinator.begin_request("existing")
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._coordinator = coordinator

    if failure_site == "profile":
        def fail_profile(*_args, **_kwargs):
            raise RuntimeError("profile failed")

        monkeypatch.setattr(coordinator, "observe_recompute_profile", fail_profile)
    else:
        def fail_super(*_args, **_kwargs):
            raise RuntimeError("super failed")

        monkeypatch.setattr(
            TieringOffloadingManager,
            "on_new_request",
            fail_super,
        )

    failed_context = ReqContext(
        "failed-request",
        {
            "saver_recompute_cost_us": 12_000.0,
            "saver_recompute_tokens": 128,
        },
    )
    with pytest.raises(RuntimeError, match="failed"):
        manager.on_new_request(failed_context)

    assert coordinator.active_request_count() == 1
    assert not coordinator.has_recompute_profile("failed-request")
    coordinator.finish_request("existing")
    assert coordinator.active_request_count() == 0


def test_new_request_failure_preserves_preexisting_recompute_profile(monkeypatch):
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
    )
    coordinator.observe_recompute_profile(
        "retry",
        {
            "saver_recompute_cost_us": 8_000.0,
            "saver_recompute_tokens": 64,
        },
    )
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._coordinator = coordinator

    def fail_super(*_args, **_kwargs):
        raise RuntimeError("super failed")

    monkeypatch.setattr(TieringOffloadingManager, "on_new_request", fail_super)

    with pytest.raises(RuntimeError, match="super failed"):
        manager.on_new_request(ReqContext("retry"))

    assert coordinator.has_recompute_profile("retry")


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


def test_primary_backing_reserve_uses_bounded_decaying_burst_estimate():
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._num_blocks = 100
    manager._recent_store_blocks = 3
    assert manager.backing_reserve_target(0.05) == 5

    manager._recent_store_blocks = 12
    manager._backing_burst_ewma = 6.0
    assert manager.backing_reserve_target(0.05) == 6
    assert manager._backing_burst_ewma == pytest.approx(5.25)

    manager._backing_burst_ewma = 90.0
    assert manager.backing_reserve_target(0.05) == 25


def test_deferred_backing_never_splits_one_logical_block_across_kv_groups():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="all",
        metrics=metrics,
        expected_kv_groups=2,
    )
    keys = [_group_key(75, 0), _group_key(75, 1)]
    coordinator.observe_request(keys, "group-owner")
    decisions = coordinator.decide_store_prefix(keys, req_id="group-owner")
    assert all(decisions[key].backing_tier == Tier.SSD for key in keys)
    blocks = OrderedDict()
    for index, key in enumerate(keys):
        coordinator.mark_cpu_resident(key, True)
        block = BlockStatus(index)
        block.ref_cnt = 0
        blocks[key] = block

    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._coordinator = coordinator
    manager._policy = SimpleNamespace(blocks=blocks, get=blocks.get)
    manager._metrics = metrics

    assert manager.deferred_backing_candidates(
        max_blocks=1,
        urgent=[],
    ) == []
    assert manager.deferred_backing_candidates(
        max_blocks=2,
        urgent=[],
    ) == keys

    blocks[keys[1]].ref_cnt = 1
    assert manager.deferred_backing_candidates(
        max_blocks=2,
        urgent=[],
    ) == []


def test_nonurgent_backing_has_one_bounded_credit_per_pressure_episode():
    first, second = _key(76), _key(77)
    pressure = {"value": 1.0}
    submitted = []
    metrics = _LookupMetrics()
    coordinator = SimpleNamespace(
        update_ssd_stats=lambda _stats: None,
        urgent_backing_keys=lambda: (),
        backing_reserve_counts=lambda: (0, 0),
        active_request_count=lambda: 0,
        consume_urgent_backing=lambda _keys: None,
    )
    candidates = iter(([first], [second]))
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary.cpu_pressure = lambda: pressure["value"]
    primary.backing_reserve_target = lambda _ratio: 2
    primary.deferred_backing_candidates = lambda **_kwargs: next(candidates)
    primary.prepare_read = lambda _keys, _context: CPULoadStoreSpec([0])
    tier = SimpleNamespace(
        stats=lambda: {
            "pending_read_jobs": 0,
            "pending_write_jobs": 0,
            "capacity_bytes": 1024,
        },
        submit_store=submitted.append,
    )
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager.secondary_tiers = [tier]
    manager._coordinator = coordinator
    manager._saver_metrics = metrics
    manager._promotion_plans = {}
    manager._promotion_queue = OrderedDict()
    manager._promotion_scans = {}
    manager._backing_mode = "deferred"
    manager._backing_max_active_requests = 0
    manager._backing_max_inflight_jobs = 1
    manager._backing_defer_reason = None
    manager._backing_high_watermark = 0.8
    manager._backing_low_watermark = 0.7
    manager._backing_pressure_active = False
    manager._backing_pressure_episode = 0
    manager._backing_pressure_credit_blocks = 0
    manager._backing_pressure_initial_deficit = 0
    manager._backing_pressure_best_deficit = 0
    manager._backing_reserve_ratio = 0.5
    manager._backing_step_bytes = 128
    manager._backing_block_bytes = 128
    manager._backing_context = ReqContext("__backing__")
    manager._job_id_counter = 0
    manager._transfer_jobs = {}

    manager._submit_deferred_backing()
    manager._submit_deferred_backing()
    assert len(submitted) == 1
    assert any(
        event == "ssd_backing_deferred"
        and fields["reason"] == "ssd_reserve_no_net_gain"
        for event, fields in metrics.events
    )

    pressure["value"] = 0.5
    manager._submit_deferred_backing()
    pressure["value"] = 1.0
    manager._submit_deferred_backing()

    assert len(submitted) == 2
    assert manager._backing_pressure_episode == 2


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
        coordinator.begin_request("active-without-complete-block")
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


@pytest.mark.parametrize("waiting_state", ["queue", "pending_scan"])
def test_deferred_backing_yields_to_waiting_prefix_promotions(waiting_state):
    key = _key(61)
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="all",
    )
    coordinator.observe_request([key], "foreground")
    assert coordinator.decide_store(key).backing_tier == Tier.SSD
    coordinator.mark_cpu_resident(key, True)
    coordinator.request_urgent_backing([key])
    assert coordinator.urgent_backing_keys() == (key,)

    submitted = []
    tier = SimpleNamespace(
        stats=lambda: {"pending_read_jobs": 0, "pending_write_jobs": 0},
        submit_store=submitted.append,
    )
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary.cpu_pressure = lambda: 1.0
    primary.backing_reserve_target = lambda _ratio: 1
    primary.deferred_backing_candidates = lambda **_kwargs: [key]
    primary.prepare_read = lambda _keys, _context: CPULoadStoreSpec([0])

    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager.secondary_tiers = [tier]
    manager._coordinator = coordinator
    manager._saver_metrics = metrics
    manager._promotion_plans = {}
    manager._promotion_queue = OrderedDict()
    manager._promotion_scans = {}
    context = ReqContext("waiting-promotion")
    if waiting_state == "queue":
        manager._promotion_queue[context.req_id] = _PromotionWaitState(
            entered_ns=0,
            deadline_ns=1,
        )
    else:
        scan = _PromotionScan(context)
        scan.keys.append(key)
        scan.key_set.add(key)
        scan.pending_keys.add(key)
        manager._promotion_scans[context.req_id] = scan
    manager._backing_mode = "deferred"
    manager._backing_max_active_requests = 8
    manager._backing_max_inflight_jobs = 1
    manager._backing_defer_reason = None
    manager._backing_high_watermark = 0.8
    manager._backing_low_watermark = 0.7
    manager._backing_pressure_active = False
    manager._backing_reserve_ratio = 0.05
    manager._backing_step_bytes = 128
    manager._backing_block_bytes = 128
    manager._backing_context = ReqContext("__backing__")
    manager._job_id_counter = 0
    manager._transfer_jobs = {}

    manager._submit_deferred_backing()

    assert submitted == []
    assert manager._transfer_jobs == {}
    assert coordinator.urgent_backing_keys() == (key,)
    deferred = [
        fields
        for event, fields in metrics.events
        if event == "ssd_backing_deferred"
    ]
    assert deferred[-1]["reason"] == "foreground_read_priority"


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


def test_lru_coordinator_preserves_order_without_running_learning_path():
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        ssd_enabled=True,
        policy_mode="lru",
    )
    first, second, third = (_key(21), _key(22), _key(23))
    blocks = [BlockStatus(index) for index in range(3)]
    for block in blocks:
        block.ref_cnt = 0
    weights_before = coordinator.engine.weights()

    coordinator.observe_request([first, second, third], "r1")
    coordinator.record_ready(first, "r1")
    coordinator.finish_request("r1")
    coordinator.observe_lookup(first, "r2")
    coordinator.record_ready(first, "r2")
    coordinator.finish_request("r2")
    decision = coordinator.decide_store(first)
    selected = coordinator.rank_eviction_candidates(
        [(second, blocks[1]), (first, blocks[0]), (third, blocks[2])],
        2,
    )
    coordinator.mark_ssd_skipped(first, reason="test")
    coordinator.mark_load_result([first], success=True)
    coordinator.record_eviction(second)

    assert coordinator.eviction_engine is None
    assert selected == [second, first]
    assert coordinator.snapshot(first).reuse_count == 1
    assert decision.admit
    assert decision.target_tier == Tier.CPU
    assert decision.backing_tier == Tier.SSD
    assert coordinator.engine.weights() == weights_before
    assert coordinator.feature_summary() == {}
    learning_events = {
        "policy_feedback",
        "policy_weight_update",
        "policy_feature_summary",
    }
    assert not any(event in learning_events for event, _fields in metrics.events)


def test_lru_primary_uses_same_deferred_backing_lifecycle(
    tmp_path, monkeypatch
):
    def fake_primary_init(self, *_args, **_kwargs):
        self._num_blocks = 2

    monkeypatch.setattr(
        CPUPrimaryTierOffloadingManager,
        "__init__",
        fake_primary_init,
    )
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="all",
        policy_mode="lru",
    )
    manager = SAVERPrimaryTierOffloadingManager(
        hash_block_size=16,
        policy_mode="lru",
        admission_enabled=True,
        metrics_dir=str(tmp_path),
        metrics_run_id="lru-primary",
        metrics_mode="summary",
        coordinator=coordinator,
    )
    first, second = _key(31), _key(32)
    first_block, second_block = BlockStatus(0), BlockStatus(1)
    first_block.ref_cnt = 0
    second_block.ref_cnt = 0

    assert isinstance(manager._policy, SAVERAdvisoryCachePolicy)
    manager._policy.insert(first, first_block)
    manager._policy.insert(second, second_block)
    assert coordinator.snapshot(first).cpu_resident is True
    assert coordinator.snapshot(second).cpu_resident is True

    assert manager._policy.evict(1, protected=set()) is None
    assert coordinator.urgent_backing_keys() == (first,)

    coordinator.mark_ssd_result(first, success=True)
    victims = manager._policy.evict(1, protected=set())
    assert victims == [(first, first_block)]
    assert coordinator.snapshot(first).cpu_resident is False
    assert coordinator.snapshot(second).cpu_resident is True
    assert coordinator.eviction_engine is None
    assert not any(
        event in {"policy_feedback", "policy_weight_update"}
        for event, _fields in metrics.events
    )


@pytest.mark.parametrize("policy_mode", ["saver", "arc"])
def test_non_lru_policy_modes_keep_existing_learning_path(policy_mode):
    metrics = _LookupMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode=policy_mode,
    )
    key = _key(24)

    coordinator.observe_lookup(key, "r1")
    coordinator.record_ready(key, "r1")

    assert coordinator.eviction_engine is not None
    assert any(event == "policy_feedback" for event, _fields in metrics.events)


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
