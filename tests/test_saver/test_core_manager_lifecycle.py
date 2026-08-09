"""Focused tests for complete-prefix CPU/SSD promotion lifecycle."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
from vllm.v1.kv_offload.tiering.base import JobMetadata, JobResult
from vllm.v1.request import RequestStatus

import src.integration.vllm.offloading.manager as offloading_manager
from src.integration.vllm.offloading.connector import SAVEROffloadingConnector
from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
    SAVERTieringOffloadingManager,
    _PromotionScan,
)
from src.integration.vllm.offloading.metrics import _completed_external_loads
from src.integration.vllm.offloading.policy import (
    SAVERAdvisoryCachePolicy,
    SAVERDecision,
    SAVERPolicyCoordinator,
    Tier,
)
from src.runtime.adaptive_metrics import build_native_physical_prefix_reuse


def _key(seed: int, group: int = 0) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


class _Metrics:
    mode = "summary"

    def __init__(self):
        self.events = []

    def record(self, event, **fields):
        self.events.append((event, fields))

    def flush(self):
        return None


class _Coordinator:
    expected_kv_groups = 2

    def observe_lookup(self, *_args):
        return None

    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1, "accepted")

    def emit_feature_summary(self):
        return None


class _Primary:
    def __init__(self, capacity: int):
        self._capacity_blocks = capacity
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

    complete_store = complete_write

    @property
    def capacity_blocks(self):
        return self._capacity_blocks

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

    def shutdown(self):
        return None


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
        return {
            "pending_read_jobs": 0,
            "max_pending_read_jobs": 2,
            "capacity_blocks": 8,
            "capacity_bytes": 80,
        }

    def shutdown(self):
        return None


def _manager(primary, secondary):
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager.primary_tier = primary
    manager.secondary_tiers = [secondary]
    manager._coordinator = _Coordinator()
    manager._saver_metrics = _Metrics()
    manager._saver_hash_block_size = 16
    manager._promotion_max_owners = 2
    manager._promotion_plans = {}
    manager._promotion_scans = {}
    manager._external_lookup_position_bases = {}
    manager._direct_ready_prefix_positions = {}
    manager._promotion_bypass = set()
    manager._promotion_reserved_refs = {}
    manager._promotion_job_tokens = {}
    manager._promotion_key_jobs = {}
    manager._next_promotion_flight_generation = 0
    manager._external_gpu_load_attributions = {}
    manager._gpu_cached_block_query = None
    manager._external_lookup_summary = {
        "lookups": 0,
        "ready_blocks": 0,
        "ready_tokens": 0,
        "pending": 0,
    }
    manager._transfer_jobs = {}
    manager._job_id_counter = 0
    manager._pending_load_submissions = {}
    manager._processed_jobs_this_step = False
    manager._request_level_tiers = defaultdict(set)
    manager.events = None
    manager._backing_mode = "eager"
    manager._backing_block_bytes = 10
    return manager


def _triple_primary(
    *, policy_mode: str = "chain", expected_kv_groups: int = 1
):
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=expected_kv_groups,
        policy_mode=policy_mode,
    )
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary._policy_mode = policy_mode
    primary._coordinator = coordinator
    primary._policy = SAVERAdvisoryCachePolicy(8, coordinator)
    return primary, coordinator, primary._policy


def _insert_cpu(policy, keys, *, ref_cnt: int = 0):
    blocks = []
    for index, key in enumerate(keys):
        block = BlockStatus(index)
        block.ref_cnt = ref_cnt
        policy.insert(key, block)
        blocks.append(block)
    return blocks


def test_cache_geometry_and_cpu_store_completion_are_exact():
    primary, tier = _Primary(6), _Secondary([])
    manager = _manager(primary, tier)
    manager.record_cache_geometry(4)
    manager._backing_mode = "deferred"
    keys = [_key(1, 0), _key(1, 1)]
    manager.complete_store(keys, ReqContext("store"), True)

    geometry = next(
        fields for event, fields in manager._saver_metrics.events
        if event == "cache_geometry"
    )
    completion = next(
        fields for event, fields in manager._saver_metrics.events
        if event == "cpu_store_complete"
    )
    assert geometry["gpu_logical_blocks"] == 4
    assert geometry["cpu_logical_blocks"] == 3
    assert geometry["ssd_logical_blocks"] == 4
    assert completion["completed_blocks"] == 2
    assert completion["expected_kv_groups"] == 2


def test_triple_completion_stages_group_then_existing_lru_reclaims_it():
    groups = [
        [_key(seed, group) for group in (0, 1)]
        for seed in (50, 51, 52)
    ]
    primary, coordinator, policy = _triple_primary(expected_kv_groups=2)
    blocks = _insert_cpu(policy, [*groups[0], *groups[1], *groups[2]])
    for key in [*groups[0], *groups[1], *groups[2]]:
        coordinator.mark_ssd_result(key, success=True)
    for block in blocks[2:4]:
        block.ref_cnt = 1

    def complete_read(_keys, _context):
        assert all(block.ref_cnt == 1 for block in blocks[2:4])
        for block in blocks[2:4]:
            block.ref_cnt = 0

    primary.complete_read = complete_read
    tier = _Secondary([])
    manager = _manager(primary, tier)
    manager._gpu_cached_block_query = lambda key: key in groups[1]
    manager._transfer_jobs[90] = JobMetadata(
        90,
        groups[1],
        np.asarray([2, 3]),
        False,
        ReqContext("backing"),
    )
    tier.finished.append(JobResult(90, True))

    manager._process_finished_jobs()

    assert list(policy.blocks)[:2] == groups[1]
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "ssd_backing_cpu_triple_lru_staged"
    )
    assert event == {
        "success": True,
        "job_id": 90,
        "attempted_blocks": 2,
        "attempted_groups": 1,
        "triple_staged_blocks": 2,
        "triple_staged_groups": 1,
        "gpu_absent_skipped_blocks": 0,
        "gpu_absent_skipped_groups": 0,
    }
    victims = policy.evict(2, set())
    assert victims is not None
    assert [key for key, _block in victims] == groups[1]


def test_triple_staging_skips_group_when_one_gpu_sibling_is_absent():
    oldest = [_key(53, group) for group in (0, 1)]
    candidate = [_key(54, group) for group in (0, 1)]
    primary, coordinator, policy = _triple_primary(expected_kv_groups=2)
    _insert_cpu(policy, [*oldest, *candidate])
    for key in candidate:
        coordinator.mark_ssd_result(key, success=True)
    before = list(policy.blocks)

    result = primary.stage_triple_backing_completion(
        candidate,
        lambda key: key == candidate[0],
    )

    assert result == (2, 1, 0, 0, 2, 1)
    assert list(policy.blocks) == before


def test_touch_restores_triple_staged_block_to_mru():
    oldest, staged, newest = (_key(seed) for seed in (55, 56, 57))
    primary, coordinator, policy = _triple_primary()
    _insert_cpu(policy, [oldest, staged, newest])
    coordinator.mark_ssd_result(staged, success=True)

    result = primary.stage_triple_backing_completion([staged], lambda _key: True)

    assert result == (1, 1, 1, 1, 0, 0)
    assert next(iter(policy.blocks)) == staged
    policy.touch([staged])
    assert next(reversed(policy.blocks)) == staged


@pytest.mark.parametrize(
    ("policy_mode", "expected_groups", "ref_cnt", "ssd_ready", "has_query"),
    (
        ("chain", 1, 0, True, False),
        ("chain", 1, 0, False, True),
        ("chain", 1, -1, True, True),
        ("chain", 1, 1, True, True),
        ("chain", 2, 0, True, True),
        ("lru", 1, 0, True, True),
    ),
    ids=("query-missing", "failed", "not-ready", "referenced", "incomplete", "lru"),
)
def test_triple_staging_ineligible_cases_do_not_reorder(
    policy_mode, expected_groups, ref_cnt, ssd_ready, has_query
):
    oldest, candidate = _key(58), _key(59)
    primary, coordinator, policy = _triple_primary(
        policy_mode=policy_mode,
        expected_kv_groups=expected_groups,
    )
    _insert_cpu(policy, [oldest])
    _insert_cpu(policy, [candidate], ref_cnt=ref_cnt)
    if ssd_ready:
        coordinator.mark_ssd_result(candidate, success=True)
    before = list(policy.blocks)
    query = (lambda _key: True) if has_query else None

    result = primary.stage_triple_backing_completion([candidate], query)

    assert list(policy.blocks) == before
    if policy_mode == "lru":
        assert result is None
    else:
        assert result == (1, 1, 0, 0, 0, 0)


def test_promotion_completion_does_not_stage_triple_lru():
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary.complete_write = lambda *_args: None
    primary.stage_triple_backing_completion = lambda *_args: pytest.fail(
        "promotion staged triple LRU"
    )
    tier = _Secondary([])
    manager = _manager(primary, tier)
    key = _key(60)
    manager._transfer_jobs[91] = JobMetadata(
        91,
        [key],
        np.asarray([0]),
        True,
        ReqContext("promotion"),
    )
    tier.finished.append(JobResult(91, True))

    manager._process_finished_jobs()

    assert all(
        name != "ssd_backing_cpu_triple_lru_staged"
        for name, _fields in manager._saver_metrics.events
    )


def _scan(request_id, keys, base=0):
    return _PromotionScan(
        req_context=ReqContext(request_id),
        logical_position_base=base,
        keys=list(keys),
        key_set=set(keys),
    )


def _assert_empty(manager):
    assert manager._promotion_plans == {}
    assert manager._external_lookup_position_bases == {}
    assert manager._direct_ready_prefix_positions == {}
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._transfer_jobs == {}


def test_connector_sets_gpu_prefix_base_before_native_lookup():
    class Manager:
        def __init__(self):
            self.positions = []

        def set_external_lookup_position_base(self, request_id, position):
            self.positions.append((request_id, position))

    manager = Manager()

    class Scheduler:
        config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(offloaded_block_size=32),)
        )

        def __init__(self):
            self.manager = manager

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            assert manager.positions == [(request.request_id, 3)]
            return 64, True

    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = Scheduler()
    request = SimpleNamespace(request_id="base-owner")

    assert connector.get_num_new_matched_tokens(request, 96) == (64, True)


def test_connector_passes_terminal_disposition_to_cpu_policy():
    calls = []
    manager = SimpleNamespace(
        finish_request_policy=lambda req_id, *, commit_allowed: calls.append(
            (req_id, commit_allowed)
        )
    )
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(manager=manager)

    connector._finish_policy(
        SimpleNamespace(
            request_id="clean",
            status=RequestStatus.FINISHED_STOPPED,
        )
    )
    connector._finish_policy(
        SimpleNamespace(
            request_id="abort",
            status=RequestStatus.FINISHED_ABORTED,
        )
    )

    assert calls == [
        ("clean", True),
        ("abort", False),
    ]


def test_connector_records_geometry_and_disables_production_gpu_hook():
    calls = []
    query = lambda key: key == _key(1)
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(
        manager=SimpleNamespace(
            record_cache_geometry=lambda blocks: calls.append(
                ("geometry", blocks)
            ),
            set_gpu_cached_block_query=lambda callback: calls.append(
                ("query", callback)
            ),
        )
    )
    pool = SimpleNamespace(
        num_gpu_blocks=727,
        contains_cached_block=query,
        set_gpu_apc_hook=lambda hook: calls.append(("hook", hook)),
    )

    connector.bind_gpu_block_pool(pool)

    assert calls == [
        ("geometry", 727),
        ("query", query),
        ("hook", None),
    ]


@pytest.mark.parametrize(
    ("pressure", "pressure_active"),
    ((0.1, True), (0.6, False)),
)
def test_deferred_backing_idle_path_skips_tier_and_reserve_scans(
    pressure,
    pressure_active,
):
    def unexpected_call(*_args, **_kwargs):
        pytest.fail("idle deferred backing scanned cold state")

    primary = object.__new__(offloading_manager.SAVERPrimaryTierOffloadingManager)
    primary.cpu_pressure = lambda: pressure
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._backing_mode = "deferred"
    manager.secondary_tiers = [SimpleNamespace(stats=unexpected_call)]
    manager.primary_tier = primary
    manager._promotion_plans = {}
    manager._coordinator = SimpleNamespace(
        urgent_backing_keys=lambda: (),
        active_request_count=unexpected_call,
        backing_reserve_counts=unexpected_call,
    )
    manager._backing_low_watermark = 0.2
    manager._backing_high_watermark = 0.8
    manager._backing_pressure_active = pressure_active
    manager._backing_pressure_credit_blocks = 5
    manager._backing_pressure_initial_deficit = 5
    manager._backing_pressure_best_deficit = 4

    manager._submit_deferred_backing()

    if pressure <= manager._backing_low_watermark:
        assert not manager._backing_pressure_active
        assert manager._backing_pressure_credit_blocks == 0
        assert manager._backing_pressure_initial_deficit == 0
        assert manager._backing_pressure_best_deficit == 0


def test_deferred_backing_foreground_budget_skips_tier_stats():
    def unexpected_call(*_args, **_kwargs):
        pytest.fail("foreground request budget read tier state")

    primary = object.__new__(offloading_manager.SAVERPrimaryTierOffloadingManager)
    primary.cpu_pressure = lambda: 0.9
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._backing_mode = "deferred"
    manager.secondary_tiers = [SimpleNamespace(stats=unexpected_call)]
    manager.primary_tier = primary
    manager._promotion_plans = {}
    manager._coordinator = SimpleNamespace(
        urgent_backing_keys=lambda: (),
        active_request_count=lambda: 2,
        backing_reserve_counts=unexpected_call,
    )
    manager._backing_low_watermark = 0.2
    manager._backing_high_watermark = 0.8
    manager._backing_max_active_requests = 1
    manager._backing_pressure_active = False
    deferred = []
    manager._record_backing_deferred = lambda reason, **fields: deferred.append(
        (reason, fields)
    )

    manager._submit_deferred_backing()

    assert deferred == [
        (
            "foreground_request_budget",
            {"active_requests": 2, "limit": 1},
        )
    ]


def test_complete_prefix_reserves_loads_pins_and_releases():
    keys = [_key(1), _key(2)]
    primary, tier = _Primary(2), _Secondary(keys)
    manager = _manager(primary, tier)

    assert manager._reserve_scan(_scan("owner", keys))
    assert len(tier.jobs) == 1
    tier.finish(True)
    manager._process_finished_jobs()

    assert all(primary.state[key] is True for key in keys)
    assert all(primary.pins[key] == 1 for key in keys)
    manager._release_promotion_plan("owner", "gpu_load_prepared")
    _assert_empty(manager)
    assert all(primary.pins[key] == 0 for key in keys)


def test_prefix_larger_than_cpu_capacity_immediately_recomputes():
    keys = [_key(3), _key(4)]
    primary, tier = _Primary(1), _Secondary(keys)
    manager = _manager(primary, tier)

    assert manager._reserve_scan(_scan("too-large", keys))
    assert "too-large" in manager._promotion_bypass
    assert tier.jobs == []
    assert primary.prepare_write_calls == []
    _assert_empty(manager)


def test_owner_limit_bypasses_without_second_reservation_or_io():
    first, second = _key(30), _key(31)
    primary, tier = _Primary(2), _Secondary([first, second])
    manager = _manager(primary, tier)
    manager._promotion_max_owners = 1

    assert manager._reserve_scan(_scan("first", [first]))
    assert manager._reserve_scan(_scan("second", [second]))

    assert len(primary.prepare_write_calls) == 1
    assert len(tier.jobs) == 1
    assert "second" in manager._promotion_bypass
    manager._release_promotion_plan("first", "test_cleanup")


def test_stalled_promotion_fails_open(monkeypatch):
    key = _key(32)
    primary, tier = _Primary(1), _Secondary([key])
    manager = _manager(primary, tier)
    manager._promotion_stall_timeout_ns = 10
    manager._reserve_scan(_scan("stalled", [key]), now_ns=100)
    monkeypatch.setattr(offloading_manager.time, "monotonic_ns", lambda: 111)

    assert manager.lookup(key, ReqContext("stalled")) is False
    assert "stalled" in manager._promotion_bypass
    assert manager._promotion_plans == {}
    tier.finish(False)
    manager._process_finished_jobs()
    _assert_empty(manager)


@pytest.mark.parametrize("success", [True, False])
def test_same_key_shared_flight_submits_once(success):
    key = _key(5)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)

    assert manager._reserve_scan(_scan("producer", [key]))
    assert manager._reserve_scan(_scan("consumer", [key]))
    assert len(tier.jobs) == 1
    assert next(iter(manager._promotion_job_tokens.values())).consumers == {
        "producer",
        "consumer",
    }

    tier.finish(success)
    manager._process_finished_jobs()
    if success:
        manager._release_promotion_plan("producer", "gpu_load_prepared")
        manager._release_promotion_plan("consumer", "gpu_load_prepared")
        assert primary.state[key] is True
    else:
        assert {"producer", "consumer"} <= manager._promotion_bypass
        assert key not in primary.state
    _assert_empty(manager)


def test_cancel_one_shared_consumer_keeps_flight_for_other():
    key = _key(6)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    manager._reserve_scan(_scan("producer", [key]))
    manager._reserve_scan(_scan("consumer", [key]))

    manager._release_promotion_plan("producer", "request_finished")
    assert next(iter(manager._promotion_job_tokens.values())).consumers == {"consumer"}
    assert tier.canceled == []

    tier.finish(True)
    manager._process_finished_jobs()
    manager._release_promotion_plan("consumer", "gpu_load_prepared")
    assert primary.state[key] is True
    _assert_empty(manager)


def test_completed_gpu_load_records_cpu_and_ssd_physical_sources(monkeypatch):
    cpu_keys = [_key(7, group) for group in (0, 1)]
    ssd_keys = [_key(8, group) for group in (0, 1)]
    scan_keys = [*cpu_keys, *ssd_keys]
    load_keys = [*ssd_keys, *cpu_keys]
    primary, tier = _Primary(4), _Secondary(ssd_keys)
    primary.state.update({key: True for key in cpu_keys})
    manager = _manager(primary, tier)
    context = ReqContext("owner")

    manager._reserve_scan(_scan(context.req_id, scan_keys))
    tier.finish(True)
    manager._process_finished_jobs()
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda *_args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )
    manager.prepare_load(load_keys, context)
    manager.complete_load(load_keys, context)

    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "external_gpu_load_completed"
    )
    assert event["success"] is True
    assert event["cpu_primary_blocks"] == 1
    assert event["ssd_promotion_blocks"] == 1
    assert [row["source"] for row in event["key_source_classes"]] == [
        "ssd_promotion",
        "ssd_promotion",
        "cpu_primary",
        "cpu_primary",
    ]


def test_promotion_subset_keeps_scan_absolute_position(monkeypatch):
    cpu_keys = [_key(37, group) for group in (0, 1)]
    ssd_keys = [_key(38, group) for group in (0, 1)]
    scan_keys = [*cpu_keys, *ssd_keys]
    primary, tier = _Primary(4), _Secondary(ssd_keys)
    primary.state.update({key: True for key in cpu_keys})
    manager = _manager(primary, tier)
    context = ReqContext("promotion-subset")

    manager._reserve_scan(_scan(context.req_id, scan_keys, base=5))
    tier.finish(True)
    manager._process_finished_jobs()
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda *_args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )
    manager.prepare_load(ssd_keys, context)
    manager.complete_load(ssd_keys, context)

    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "external_gpu_load_completed"
    )
    assert event["position_basis"] == "promotion_plan_prefix"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        6,
        6,
    ]
    assert {row["source"] for row in event["key_source_classes"]} == {
        "ssd_promotion"
    }


def test_prepare_before_schedule_end_uses_active_scan_positions(monkeypatch):
    first = [_key(40, group) for group in (0, 1)]
    second = [_key(41, group) for group in (0, 1)]
    scan_keys = [*first, *second]
    load_keys = first
    primary, tier = _Primary(4), _Secondary([])
    primary.state.update({key: True for key in scan_keys})
    manager = _manager(primary, tier)
    context = ReqContext("direct-ready")

    manager.set_external_lookup_position_base(context.req_id, 8)
    scan = manager._scan_for(context)
    for key in scan_keys:
        manager._append_scan_key(scan, key)
    manager.set_external_lookup_position_base(context.req_id, 9)
    assert scan.logical_position_base == 8
    assert manager._promotion_scans == {context.req_id: scan}
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda *_args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )
    manager.prepare_load(load_keys, context)
    manager.complete_load(load_keys, context)

    event = next(
        {"event": name, **fields}
        for name, fields in manager._saver_metrics.events
        if name == "external_gpu_load_completed"
    )
    assert event["position_basis"] == "direct_ready_lookup_prefix"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        8,
        8,
    ]
    external = _completed_external_loads([event])
    signature = external["completed_request_signatures"][0]
    assert signature["position_scope"] == "full_prefix"
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [144],
            "errors": [""],
            "input_lens": [144],
            "output_lens": [2],
        },
        [
            {
                "request_id": context.req_id,
                "prompt_tokens": 144,
                "eligible_reuse_tokens": 144,
                "output_tokens": 2,
                "block_tokens": 16,
                "phase": "recall",
            }
        ],
        {"external_gpu_loads": external},
    )
    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 144
    assert manager._promotion_scans == {}
    manager._finalize_promotion_scans()
    assert manager._direct_ready_prefix_positions == {}


def test_scan_external_key_remains_batch_local(monkeypatch):
    scan_keys = [
        _key(seed, group)
        for seed in (42, 43)
        for group in (0, 1)
    ]
    load_keys = [_key(42, 0), _key(42, 1), _key(44, 0), _key(44, 1)]
    primary, tier = _Primary(6), _Secondary([])
    primary.state.update({key: True for key in {*scan_keys, *load_keys}})
    manager = _manager(primary, tier)
    context = ReqContext("direct-partial")

    manager._promotion_scans[context.req_id] = _scan(
        context.req_id, scan_keys, base=7
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda *_args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )
    manager.prepare_load(load_keys, context)
    manager.complete_load(load_keys, context)

    event = next(
        {"event": name, **fields}
        for name, fields in manager._saver_metrics.events
        if name == "external_gpu_load_completed"
    )
    assert event["position_basis"] == "prepare_key_order"
    signature = _completed_external_loads([event])[
        "completed_request_signatures"
    ][0]
    assert signature["position_scope"] == "load_batch_only"
    assert manager._promotion_scans == {}


def test_direct_ready_positions_clear_on_terminal_and_shutdown(monkeypatch):
    primary, tier = _Primary(2), _Secondary([])
    manager = _manager(primary, tier)
    manager._promotion_scans["terminal"] = _scan("terminal", [_key(44)])
    manager._external_lookup_position_bases["terminal"] = 2
    manager._direct_ready_prefix_positions["terminal"] = {_key(45): 0}
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )

    manager.on_request_finished(ReqContext("terminal"))
    assert manager._promotion_scans == {}
    assert manager._external_lookup_position_bases == {}
    assert manager._direct_ready_prefix_positions == {}

    manager._promotion_scans["shutdown"] = _scan("shutdown", [_key(45)])
    manager._external_lookup_position_bases["shutdown"] = 3
    manager._direct_ready_prefix_positions["shutdown"] = {_key(46): 0}
    manager.shutdown()
    assert manager._promotion_scans == {}
    assert manager._external_lookup_position_bases == {}
    assert manager._direct_ready_prefix_positions == {}


def test_cancel_all_consumers_drops_late_flight():
    key = _key(9)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    manager._reserve_scan(_scan("producer", [key]))
    manager._reserve_scan(_scan("consumer", [key]))

    manager._release_promotion_plan("producer", "request_finished")
    manager._release_promotion_plan("consumer", "request_finished")
    assert tier.canceled == [tier.jobs[0].job_id]
    tier.finish(True)
    manager._process_finished_jobs()

    assert key not in primary.state
    _assert_empty(manager)
