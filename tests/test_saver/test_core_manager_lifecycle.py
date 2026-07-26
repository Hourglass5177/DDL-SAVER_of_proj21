"""Promotion lifecycle tests through the real manager state-machine entry."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import JobResult

from src.integration.vllm.offloading.manager import (
    SAVERTieringOffloadingManager,
    _PromotionScan,
)
from src.saver.runtime.policy_engine import SAVERDecision
from src.saver.storage.base import Tier


def _key(seed: int) -> bytes:
    return bytes([seed]) * 16 + (0).to_bytes(4, "big")


def _group_key(seed: int, group: int) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


class _Metrics:
    mode = "diagnostic"

    def __init__(self):
        self.events = []

    def record(self, event, **fields):
        self.events.append((event, fields))


class _Coordinator:
    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1, "accepted")

    def estimate_recompute_cost_us(self, *_args):
        return 1_000_000

    def estimate_load_cost_us(self, *_args):
        return 100


class _Primary:
    def __init__(self, capacity: int):
        self.capacity_blocks = capacity
        self.state = {}
        self.pins = defaultdict(int)
        self.prepare_write_calls = []

    def lookup(self, key, _context):
        return self.state.get(key, False)

    def prepare_write(self, keys, _context):
        keys = list(keys)
        self.prepare_write_calls.append(keys)
        for key in keys:
            self.state[key] = None
        return PrepareStoreOutput(
            keys_to_store=keys,
            store_spec=CPULoadStoreSpec(np.arange(100, 100 + len(keys))),
            evicted_keys=[],
        )

    def complete_write(self, keys, _context, success=True):
        for key in keys:
            if success:
                self.state[key] = True
            else:
                self.state.pop(key, None)

    def prepare_read(self, keys, _context):
        keys = list(keys)
        for key in keys:
            assert self.state.get(key) is True
            self.pins[key] += 1
        return CPULoadStoreSpec(np.arange(len(keys)))

    def complete_read(self, keys, _context):
        for key in keys:
            assert self.pins[key] > 0
            self.pins[key] -= 1


class _Secondary:
    tier_type = "fake-ssd"

    def __init__(self, resident):
        self.resident = set(resident)
        self.jobs = []
        self.finished = []
        self.canceled = []

    def lookup(self, key, _context):
        return key in self.resident

    lookup_for_plan = lookup

    def submit_load(self, metadata):
        self.jobs.append(metadata)

    def get_finished_jobs(self):
        result, self.finished = self.finished, []
        return result

    def finish(self, success):
        assert len(self.jobs) == 1
        self.finished.append(JobResult(self.jobs[0].job_id, success))

    def cancel_load(self, job_id):
        self.canceled.append(job_id)

    def stats(self):
        return {"pending_read_jobs": 0, "max_pending_read_jobs": 2}


class _PlanStateSecondary(_Secondary):
    def __init__(self, states):
        super().__init__(key for key, state in states.items() if state is True)
        self.states = states
        self.plan_lookup_calls = []

    def lookup_for_plan(self, key, _context):
        self.plan_lookup_calls.append(key)
        return self.states.get(key, False)


class _BatchPlanStateSecondary(_PlanStateSecondary):
    def __init__(self, states):
        super().__init__(states)
        self.batch_lookup_calls = []

    def lookup_many_for_plan(self, keys, context):
        keys = list(keys)
        self.batch_lookup_calls.append((keys, context.req_id))
        return {key: self.states.get(key, False) for key in keys}


def _manager(primary, secondary, *, partial=True):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager.secondary_tiers = [secondary]
    manager._coordinator = _Coordinator()
    manager._saver_metrics = _Metrics()
    manager._saver_hash_block_size = 16
    manager._promotion_stall_timeout_ns = 10**12
    manager._promotion_queue_hard_timeout_ns = 10**9
    manager._promotion_queue_safety_factor = 2
    manager._promotion_max_waiters = 8
    manager._promotion_max_owners = 2
    manager._promotion_reserve_ratio = 1
    manager._promotion_partial_enabled = partial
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
    manager._job_id_counter = 0
    manager._pending_load_submissions = {}
    manager._processed_jobs_this_step = False
    manager._request_level_tiers = defaultdict(set)
    manager.events = None
    manager._backing_mode = "eager"
    return manager


def _scan(request_id, keys, tier):
    return _PromotionScan(
        req_context=ReqContext(request_id),
        keys=list(keys),
        key_set=set(keys),
        missing_by_tier={tier: list(keys)},
    )


def _assert_empty(manager):
    assert manager._promotion_plans == {}
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._transfer_jobs == {}


def test_complete_prefix_uses_real_reserve_and_completion_then_releases_all_ownership():
    keys = [_key(1), _key(2)]
    primary, tier = _Primary(2), _Secondary(keys)
    manager = _manager(primary, tier)
    assert manager._reserve_scan(_scan("owner", keys, tier), 10)
    assert len(tier.jobs) == 1
    tier.finish(True)
    manager._process_finished_jobs()
    assert manager._promotion_key_jobs == {}
    assert all(primary.state[key] is True for key in keys)
    manager._release_promotion_plan("owner", "gpu_load_prepared")
    _assert_empty(manager)
    assert all(primary.pins[key] == 0 for key in keys)


def test_capacity_without_partial_support_fails_open_before_io_without_leak():
    keys = [_key(3), _key(4)]
    primary, tier = _Primary(1), _Secondary(keys)
    manager = _manager(primary, tier, partial=False)
    assert manager._reserve_scan(_scan("too-large", keys, tier), 10)
    assert "too-large" in manager._promotion_bypass
    assert tier.jobs == [] and primary.prepare_write_calls == []
    _assert_empty(manager)


def test_partial_prefix_truncates_at_complete_multigroup_logical_boundary():
    logical = [
        [_group_key(seed, group) for group in (0, 1)]
        for seed in (10, 11, 12)
    ]
    keys = [key for group in logical for key in group]
    selected, tail = keys[:4], keys[4:]
    primary, tier = _Primary(4), _Secondary(keys)
    manager = _manager(primary, tier, partial=True)

    assert manager._reserve_scan(_scan("partial", keys, tier), 10)
    assert primary.prepare_write_calls == [selected]
    assert len(tier.jobs) == 1 and tier.jobs[0].keys == selected
    assert manager._promotion_cutoff_keys["partial"] == set(tail)
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "promotion_prefix_truncated"
    )
    assert event["requested_logical_blocks"] == 3
    assert event["selected_logical_blocks"] == 2
    assert event["recompute_full_blocks"] == 1
    assert event["selected_logical_positions"] == [0, 1]
    assert event["first_recomputed_block_position"] == 2

    tier.finish(True)
    manager._process_finished_jobs()
    manager._release_promotion_plan("partial", "gpu_load_prepared")
    _assert_empty(manager)
    assert all(primary.pins[key] == 0 for key in selected)
    assert all(key not in primary.state for key in tail)


@pytest.mark.parametrize("success", [True, False])
def test_same_key_shared_flight_submits_once_and_converges_for_all_consumers(success):
    key = _key(5)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    assert manager._reserve_scan(_scan("producer", [key], tier), 10)
    assert manager._reserve_scan(_scan("consumer", [key], tier), 11)
    assert len(tier.jobs) == 1
    token = next(iter(manager._promotion_job_tokens.values()))
    assert token.consumers == {"producer", "consumer"}
    tier.finish(success)
    manager._process_finished_jobs()
    if success:
        manager._release_promotion_plan("producer", "gpu_load_prepared")
        manager._release_promotion_plan("consumer", "gpu_load_prepared")
        assert primary.state[key] is True
    else:
        assert {"producer", "consumer"} <= manager._promotion_bypass
        assert primary.lookup(key, ReqContext("after-failed-load")) is False
    _assert_empty(manager)
    assert primary.pins[key] == 0


@pytest.mark.parametrize("batch", [False, True])
def test_final_promotion_revalidation_batches_when_available_and_preserves_states(batch):
    keys = [_key(6), _key(7), _key(8)]
    states = {keys[0]: True, keys[1]: None, keys[2]: False}
    tier = (
        _BatchPlanStateSecondary(states)
        if batch
        else _PlanStateSecondary(states)
    )
    manager = _manager(_Primary(3), tier)
    ready, missing, dependencies, pending, absent = manager._reclassify_promotion_prefix(
        _scan("revalidate", keys, tier), set(keys)
    )
    assert ready == set()
    assert missing == {tier: [keys[0]]}
    assert dependencies == {}
    assert pending == {keys[1]}
    assert absent == {keys[2]}
    if batch:
        assert tier.batch_lookup_calls == [(keys, "revalidate")]
        assert tier.plan_lookup_calls == []
    else:
        assert tier.plan_lookup_calls == keys


def test_batch_revalidation_skips_lower_tier_after_an_earlier_hit():
    keys = [_key(9), _key(10)]
    first = _BatchPlanStateSecondary({keys[0]: True, keys[1]: False})
    second = _BatchPlanStateSecondary({keys[0]: True, keys[1]: True})
    manager = _manager(_Primary(2), first)
    manager.secondary_tiers = [first, second]
    _ready, missing, _dependencies, _pending, _absent = (
        manager._reclassify_promotion_prefix(
            _scan("tier-order", keys, first),
            set(keys),
        )
    )
    assert missing == {first: [keys[0]], second: [keys[1]]}
    assert first.batch_lookup_calls == [(keys, "tier-order")]
    assert second.batch_lookup_calls == [([keys[1]], "tier-order")]
