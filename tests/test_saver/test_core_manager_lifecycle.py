"""Promotion lifecycle tests through the real manager state-machine entry."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import JobResult

import src.integration.vllm.offloading.manager as offloading_manager
import src.integration.vllm.offloading.diagnostic_connector as diagnostic_connector
from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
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
    expected_kv_groups = 2

    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1, "accepted")

    def estimate_recompute_cost_us(self, *_args):
        return 1_000_000

    def estimate_load_cost_us(self, *_args):
        return 100


class _StoreCoordinator:
    expected_kv_groups = 2

    def __init__(self, frontier_mode: str):
        self.store_frontier_mode = frontier_mode
        self.store_frontier_growth_factor = (
            4 if frontier_mode == "geometric" else 1
        )

    def observe_request(self, *_args):
        return None

    def content_id(self, key):
        return bytes(key[:-4])

    def update_cpu_pressure(self, _pressure):
        return None

    def decide_store_prefix(self, keys, **_kwargs):
        return {
            key: SAVERDecision("store", True, Tier.CPU, 1, "accepted")
            for key in keys
        }


class _StorePolicy:
    @staticmethod
    def get(_key):
        return None


def _primary_store_manager(*, frontier_mode: str, admission_enabled: bool):
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._hash_block_size = 16
    manager._admission_enabled = admission_enabled
    manager._coordinator = _StoreCoordinator(frontier_mode)
    manager._policy = _StorePolicy()
    manager._metrics = _Metrics()
    manager._num_blocks = 4
    manager._get_num_free_blocks = lambda: 4
    manager._recent_store_blocks = 0
    manager._backing_burst_ewma = 0.0
    return manager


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
    manager._promotion_local_prefix_superseded = set()
    manager._promotion_cutoff_keys = {}
    manager._promotion_reserved_refs = {}
    manager._promotion_job_tokens = {}
    manager._promotion_key_jobs = {}
    manager._next_promotion_flight_generation = 0
    manager._gpu_load_secondary_keys = {}
    manager._gpu_load_secondary_positions = {}
    manager._gpu_load_secondary_sources = {}
    manager._external_gpu_load_attributions = {}
    manager._diagnostic_candidates = {}
    manager._capacity_probe_bindings = {}
    manager._capacity_prepared_loads = {}
    manager._capacity_store_manifests = {}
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


def test_capacity_progress_connector_bypasses_upstream_lookup(monkeypatch):
    bound: list[dict] = []
    manager = SimpleNamespace(
        bind_capacity_probe=lambda **kwargs: bound.append(kwargs) or True,
    )
    connector = object.__new__(
        diagnostic_connector.SaverCapacityBoundaryOffloadingConnector
    )
    connector.connector_scheduler = SimpleNamespace(manager=manager)
    contract = {
        "schema": "saver.capacity-boundary.v1",
        "run_nonce": "run",
        "prefix_index": 0,
        "role": "progress",
        "prompt_tokens": 1,
        "prompt_token_ids_sha256": "a" * 64,
    }
    monkeypatch.setattr(
        connector,
        "_capacity_contract",
        lambda _request: contract,
    )
    monkeypatch.setattr(
        diagnostic_connector.OffloadingConnector,
        "get_num_new_matched_tokens",
        lambda *_args: pytest.fail("progress must not enter upstream lookup"),
    )

    assert connector.get_num_new_matched_tokens(
        SimpleNamespace(request_id="capacity:run:p0:progress"), 0
    ) == (0, False)
    assert bound == [
        {
            "request_id": "capacity:run:p0:progress",
            "schema": "saver.capacity-boundary.v1",
            "run_nonce": "run",
            "prefix_index": 0,
            "capacity_role": "progress",
            "prompt_tokens": 1,
            "prompt_token_ids_sha256": "a" * 64,
            "gpu_local_tokens": 0,
        }
    ]


def _assert_empty(manager):
    assert manager._promotion_plans == {}
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._transfer_jobs == {}


def _supersession_plan(*, ready=False, partial=False, expected_kv_groups=1):
    prefix = _key(101)
    superseding = _key(102)
    keys = [prefix, superseding] if partial else [prefix]
    primary, tier = _Primary(1 if partial else 2), _Secondary(keys)
    manager = _manager(primary, tier, partial=partial)
    manager._coordinator.expected_kv_groups = expected_kv_groups
    manager._coordinator.observe_lookup = lambda *_args: None
    scan = _scan("owner", keys, tier)
    if not partial:
        scan.terminal_key = superseding
    assert manager._reserve_scan(scan, 10)
    if ready:
        tier.finish(True)
        manager._process_finished_jobs()
    return manager, primary, tier, ReqContext("owner"), prefix, superseding


def _end_scheduler_step(manager, tier):
    manager._maybe_process_finished_jobs = lambda: None
    manager._finalize_promotion_scans = lambda: None
    manager._flush_pending_promotions = lambda: None
    manager._submit_deferred_backing = lambda: None
    manager._flush_external_lookup_summary = lambda: None
    manager._coordinator.advance_step = lambda: None
    tier.on_schedule_end = lambda: None
    manager.on_schedule_end()


@pytest.mark.parametrize(
    ("ready", "partial"),
    [(False, False), (True, False), (False, True)],
)
def test_single_group_local_prefix_supersession_releases_only_current_step_plan(
    ready,
    partial,
):
    manager, primary, tier, context, prefix, superseding = _supersession_plan(
        ready=ready,
        partial=partial,
    )
    job_id = tier.jobs[0].job_id

    assert manager.lookup(superseding, context) is False
    assert context.req_id not in manager._promotion_plans
    assert context.req_id not in manager._promotion_bypass
    assert context.req_id in manager._promotion_local_prefix_superseded
    superseded = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_local_prefix_superseded"
    )
    assert superseded["reason"] == "local_gpu_prefix_superseded"
    assert superseded["superseding_key_id"] == offloading_manager._key_id(
        superseding
    )
    assert manager.lookup(prefix, context) is False
    if ready:
        assert tier.canceled == []
        assert primary.state[prefix] is True
        assert primary.pins[prefix] == 0
        _assert_empty(manager)
    else:
        assert tier.canceled == [job_id]
        tier.finish(True)
        manager._process_finished_jobs()
        _assert_empty(manager)

    # A local supersession must not become an irreversible request bypass.
    _end_scheduler_step(manager, tier)
    assert context.req_id not in manager._promotion_local_prefix_superseded
    assert manager.lookup(prefix, context) is (True if ready else None)
    assert context.req_id not in manager._promotion_bypass


@pytest.mark.parametrize(
    "case",
    [
        "unknown_then_supersession",
        "multi_group",
        "prefix_then_prepare",
        "step_reset",
    ],
)
def test_local_prefix_supersession_requires_explicit_single_group_step_evidence(
    monkeypatch,
    case,
):
    manager, primary, tier, context, prefix, superseding = _supersession_plan(
        ready=True,
        expected_kv_groups=2 if case == "multi_group" else 1,
    )
    plan = manager._promotion_plans[context.req_id]
    unknown = _key(103)

    if case == "unknown_then_supersession":
        assert manager.lookup(unknown, context) is False
        assert plan.any_lookup_seen_this_step is True
        assert manager.lookup(superseding, context) is False
    elif case == "multi_group":
        assert manager.lookup(superseding, context) is False
    else:
        assert manager.lookup(prefix, context) is True
        assert plan.any_lookup_seen_this_step is True
        assert manager.lookup(superseding, context) is False

    assert context.req_id in manager._promotion_plans
    assert context.req_id not in manager._promotion_local_prefix_superseded
    assert tier.canceled == []

    if case == "prefix_then_prepare":
        monkeypatch.setattr(
            offloading_manager.TieringOffloadingManager,
            "prepare_load",
            lambda *_args: SimpleNamespace(),
        )
        manager.prepare_load([prefix], context)
        _assert_empty(manager)
        assert primary.pins[prefix] == 0
        return

    if case == "step_reset":
        _end_scheduler_step(manager, tier)
        assert plan.any_lookup_seen_this_step is False
        assert manager.lookup(superseding, context) is False
        assert context.req_id not in manager._promotion_plans
        _assert_empty(manager)
        return

    manager._release_promotion_plan(context.req_id, "test_cleanup")
    _assert_empty(manager)


def test_local_prefix_supersession_detaches_one_shared_consumer_before_canceling():
    manager, _primary, tier, owner_context, prefix, superseding = (
        _supersession_plan(ready=False)
    )
    consumer_context = ReqContext("consumer")
    assert manager._reserve_scan(_scan("consumer", [prefix], tier), 11)
    job_id = tier.jobs[0].job_id

    assert manager.lookup(superseding, owner_context) is False
    token = manager._promotion_job_tokens[job_id]
    assert token.consumers == {consumer_context.req_id}
    assert owner_context.req_id not in manager._promotion_plans
    assert consumer_context.req_id in manager._promotion_plans
    assert tier.canceled == []

    tier.finish(True)
    manager._process_finished_jobs()
    manager._release_promotion_plan(consumer_context.req_id, "test_cleanup")
    _assert_empty(manager)


def test_complete_prefix_uses_real_reserve_and_completion_then_releases_all_ownership():
    keys = [_key(1), _key(2)]
    primary, tier = _Primary(2), _Secondary(keys)
    manager = _manager(primary, tier)
    assert manager._reserve_scan(_scan("owner", keys, tier), 10)
    assert len(tier.jobs) == 1
    submitted = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_flight_submitted"
    )
    assert submitted["request_id"] == "owner"
    assert submitted["job_id"] == tier.jobs[0].job_id
    assert submitted["flight_generation"] == 1
    assert submitted["key_ids"] == sorted(
        offloading_manager._key_id(key) for key in keys
    )
    assert submitted["submitted_monotonic_ns"] > 0
    tier.finish(True)
    manager._process_finished_jobs()
    assert manager._promotion_key_jobs == {}
    assert all(primary.state[key] is True for key in keys)
    completed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_flight_completed"
    )
    assert completed["flight_generation"] == submitted["flight_generation"]
    assert isinstance(completed["cpu_published_monotonic_ns"], int)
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


def test_geometric_store_frontier_clamps_to_leading_complete_kv_groups(monkeypatch):
    logical = [
        [_group_key(seed, group) for group in (0, 1)]
        for seed in (20, 21, 22)
    ]
    keys = [logical[index][group] for group in (0, 1) for index in range(3)]
    manager = _primary_store_manager(
        frontier_mode="geometric",
        admission_enabled=True,
    )

    def upstream_prepare_store(primary, incoming, _context):
        incoming = list(incoming)
        if len(incoming) > primary.capacity_blocks:
            raise RuntimeError("upstream oversized store input")
        return incoming

    monkeypatch.setattr(
        offloading_manager.CPUPrimaryTierOffloadingManager,
        "prepare_store",
        upstream_prepare_store,
    )

    selected = manager.prepare_store(keys, ReqContext("geometric"))
    assert selected == [logical[0][0], logical[1][0], logical[0][1], logical[1][1]]
    clamp = next(
        fields
        for event, fields in manager._metrics.events
        if event == "store_frontier_capacity_clamp"
    )
    assert clamp["selected_logical_blocks"] == 2
    assert clamp["selected_physical_blocks"] == 4


@pytest.mark.parametrize(
    ("frontier_mode", "admission_enabled"),
    [("linear", True), ("geometric", False)],
)
def test_non_geometric_or_admission_disabled_store_keeps_upstream_capacity_failure(
    monkeypatch,
    frontier_mode,
    admission_enabled,
):
    logical = [
        [_group_key(seed, group) for group in (0, 1)]
        for seed in (30, 31, 32)
    ]
    keys = [logical[index][group] for group in (0, 1) for index in range(3)]
    manager = _primary_store_manager(
        frontier_mode=frontier_mode,
        admission_enabled=admission_enabled,
    )

    def upstream_prepare_store(primary, incoming, _context):
        if len(list(incoming)) > primary.capacity_blocks:
            raise RuntimeError("upstream oversized store input")
        raise AssertionError("expected the upstream oversized-input failure")

    monkeypatch.setattr(
        offloading_manager.CPUPrimaryTierOffloadingManager,
        "prepare_store",
        upstream_prepare_store,
    )

    with pytest.raises(RuntimeError, match="upstream oversized"):
        manager.prepare_store(keys, ReqContext("legacy"))
    assert not any(
        event == "store_frontier_capacity_clamp"
        for event, _fields in manager._metrics.events
    )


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
        assert key not in primary.state
    _assert_empty(manager)
    assert primary.pins[key] == 0


def test_shared_flight_detach_preserves_remaining_consumer_and_attribution():
    key = _key(6)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    assert manager._reserve_scan(_scan("producer", [key], tier), 10)
    assert manager._reserve_scan(_scan("consumer", [key], tier), 11)
    job_id = tier.jobs[0].job_id
    manager._release_promotion_plan("producer", "request_finished")
    detached = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_consumer_detached"
        and fields["request_id"] == "producer"
    )
    assert detached["job_id"] == job_id
    assert detached["remaining_consumer_request_ids"] == ["consumer"]
    assert detached["key_ids"] == [offloading_manager._key_id(key)]
    assert detached["detached_monotonic_ns"] > 0
    tier.finish(True)
    manager._process_finished_jobs()
    assert primary.state[key] is True
    manager._release_promotion_plan("consumer", "gpu_load_prepared")
    _assert_empty(manager)


def test_gpu_promotion_events_keep_per_key_source_flight_binding(monkeypatch):
    cpu_keys = [_group_key(7, group) for group in (0, 1)]
    ssd_keys = [_group_key(8, group) for group in (0, 1)]
    keys = [*cpu_keys, *ssd_keys]
    load_keys = [*ssd_keys, *cpu_keys]
    primary, tier = _Primary(4), _Secondary(ssd_keys)
    primary.state.update({key: True for key in cpu_keys})
    manager = _manager(primary, tier)
    context = ReqContext("owner")
    assert manager._reserve_scan(_scan("owner", keys, tier), 10)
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
    submitted = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_flight_submitted"
    )
    prepared = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_gpu_load_prepared"
    )
    completed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_gpu_load_completed"
    )
    external_prepared = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "external_gpu_load_prepared"
    )
    external_completed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "external_gpu_load_completed"
    )
    expected = [
        {
            "key_id": offloading_manager._key_id(key),
            "job_id": submitted["job_id"],
            "flight_generation": submitted["flight_generation"],
        }
        for key in ssd_keys
    ]
    assert prepared["key_ids"] == [
        offloading_manager._key_id(key) for key in ssd_keys
    ]
    assert prepared["key_source_flights"] == expected
    assert completed["key_source_flights"] == expected
    expected_ssd_key_position_pairs = [
        {
            "key_id": offloading_manager._key_id(key),
            "group_index": group,
            "logical_position": 1,
        }
        for group, key in enumerate(ssd_keys)
    ]
    for event in (prepared, completed):
        assert event["blocks"] == 2
        assert event["tokens"] == 16
        assert event["physical_key_blocks"] == 2
        assert event["physical_key_tokens"] == 32
        assert event["logical_blocks"] == 1
        assert event["logical_tokens"] == 16
        assert event["position_basis"] == "promotion_plan_prefix"
        assert event["key_position_pairs"] == expected_ssd_key_position_pairs
    expected_key_position_pairs = [
        {
            "key_id": offloading_manager._key_id(key),
            "group_index": group,
            "logical_position": position,
        }
        for position, group_keys in ((1, ssd_keys), (0, cpu_keys))
        for group, key in enumerate(group_keys)
    ]
    expected_source_classes = [
        {
            **pair,
            "source": "ssd_promotion",
            "job_id": submitted["job_id"],
            "flight_generation": submitted["flight_generation"],
        }
        for pair in expected_key_position_pairs[:2]
    ] + [
        {
            **pair,
            "source": "cpu_primary",
        }
        for pair in expected_key_position_pairs[2:]
    ]
    for event in (external_prepared, external_completed):
        assert event["request_id"] == context.req_id
        assert event["blocks"] == 2
        assert event["tokens"] == 32
        assert event["block_tokens"] == 16
        assert event["physical_key_blocks"] == 4
        assert event["physical_key_tokens"] == 64
        assert event["logical_blocks"] == 2
        assert event["logical_tokens"] == 32
        assert event["key_ids"] == [
            offloading_manager._key_id(key) for key in load_keys
        ]
        assert event["logical_positions"] == [1, 0]
        assert event["position_basis"] == "promotion_plan_prefix"
        assert event["expected_kv_groups"] == 2
        assert event["logical_group_evidence"] == [
            {
                "logical_position": 1,
                "key_count": 2,
                "group_indices": [0, 1],
            },
            {
                "logical_position": 0,
                "key_count": 2,
                "group_indices": [0, 1],
            },
        ]
        assert event["key_position_pairs"] == expected_key_position_pairs
        assert event["key_source_classes"] == expected_source_classes
        assert event["cpu_primary_blocks"] == 1
        assert event["cpu_primary_tokens"] == 16
        assert event["cpu_primary_physical_key_blocks"] == 2
        assert event["cpu_primary_physical_key_tokens"] == 32
        assert event["cpu_primary_logical_blocks"] == 1
        assert event["cpu_primary_logical_tokens"] == 16
        assert event["ssd_promotion_blocks"] == 1
        assert event["ssd_promotion_tokens"] == 16
        assert event["ssd_promotion_physical_key_blocks"] == 2
        assert event["ssd_promotion_physical_key_tokens"] == 32
        assert event["ssd_promotion_logical_blocks"] == 1
        assert event["ssd_promotion_logical_tokens"] == 16
    manager.complete_load([cpu_keys[0]], context)
    incomplete = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "external_gpu_load_completed" and fields["success"] is False
    ]
    assert incomplete == [
        {
            "success": False,
            "failure_code": "source_attribution_incomplete",
            "missing_source_key_ids": [
                offloading_manager._key_id(cpu_keys[0])
            ],
            "request_id": context.req_id,
            "blocks": 0,
            "tokens": 0,
            "block_tokens": 16,
            "physical_key_blocks": 1,
            "physical_key_tokens": 16,
            "logical_blocks": 0,
            "logical_tokens": 0,
            "key_ids": [offloading_manager._key_id(cpu_keys[0])],
            "logical_positions": [],
            "position_basis": "prepare_key_order",
            "expected_kv_groups": 2,
            "logical_group_evidence": [
                {
                    "logical_position": 0,
                    "key_count": 1,
                    "group_indices": [0],
                }
            ],
            "key_position_pairs": [
                {
                    "key_id": offloading_manager._key_id(cpu_keys[0]),
                    "group_index": 0,
                    "logical_position": 0,
                }
            ],
        }
    ]
    external_events = [
        (event, fields)
        for event, fields in manager._saver_metrics.events
        if event.startswith("external_gpu_load_")
    ]
    manager._saver_metrics.mode = "summary"
    manager.prepare_load(cpu_keys, ReqContext("summary"))
    manager.complete_load(cpu_keys, ReqContext("summary"))
    assert [
        (event, fields)
        for event, fields in manager._saver_metrics.events
        if event.startswith("external_gpu_load_")
    ] == external_events
    assert manager._external_gpu_load_attributions == {}

    summary_primary, summary_tier = _Primary(2), _Secondary(ssd_keys)
    summary_manager = _manager(summary_primary, summary_tier)
    summary_manager._saver_metrics.mode = "summary"
    summary_context = ReqContext("summary-promotion")
    assert summary_manager._reserve_scan(
        _scan(summary_context.req_id, ssd_keys, summary_tier), 10
    )
    summary_tier.finish(True)
    summary_manager._process_finished_jobs()
    monkeypatch.setattr(
        summary_manager,
        "_external_gpu_load_groups",
        lambda *_args: pytest.fail("summary must not enrich promotion telemetry"),
    )
    summary_manager.prepare_load(ssd_keys, summary_context)
    summary_manager.complete_load(ssd_keys, summary_context)
    summary_prepared = next(
        fields
        for event, fields in summary_manager._saver_metrics.events
        if event == "promotion_gpu_load_prepared"
    )
    summary_completed = next(
        fields
        for event, fields in summary_manager._saver_metrics.events
        if event == "promotion_gpu_load_completed"
    )
    assert set(summary_prepared) == {"success", "request_id", "blocks", "tokens"}
    assert "physical_key_blocks" not in summary_completed
    assert "logical_blocks" not in summary_completed
    assert all(
        "group_index" not in pair
        for pair in summary_completed["key_position_pairs"]
    )
    assert not any(
        event.startswith("external_gpu_load_")
        for event, _fields in summary_manager._saver_metrics.events
    )


def test_successful_cpu_producer_only_observes_active_flight_overlap():
    key = _key(8)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    manager._backing_mode = "deferred"
    primary.complete_store = lambda *_args: None
    assert manager._reserve_scan(_scan("consumer", [key], tier), 10)
    manager.complete_store([key], ReqContext("producer"), success=True)
    overlap = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "promotion_producer_overlap"
    )
    assert overlap["producer_request_id"] == "producer"
    assert overlap["overlap_scope"] == "entire_flight"
    assert overlap["consumer_request_ids"] == ["consumer"]
    assert overlap["key_ids"] == [offloading_manager._key_id(key)]
    assert overlap["flight_generation"] == 1
    assert tier.canceled == []
    manager._release_promotion_plan("consumer", "request_finished")
    tier.finish(False)
    manager._process_finished_jobs()
    _assert_empty(manager)


def test_all_consumers_detached_before_ssd_completion_drops_late_flight():
    key = _key(9)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    assert manager._reserve_scan(_scan("producer", [key], tier), 10)
    assert manager._reserve_scan(_scan("consumer", [key], tier), 11)
    manager._release_promotion_plan("producer", "request_finished")
    manager._release_promotion_plan("consumer", "request_finished")
    assert tier.canceled == [tier.jobs[0].job_id]
    tier.finish(True)
    manager._process_finished_jobs()
    _assert_empty(manager)
    assert key not in primary.state
    event_names = [event for event, _fields in manager._saver_metrics.events]
    assert "promotion_gpu_load_prepared" not in event_names
    assert "promotion_gpu_load_completed" not in event_names


def test_request_finished_after_cpu_publish_clears_flight_source_before_gpu_prepare(
    monkeypatch,
):
    key = _key(10)
    primary, tier = _Primary(2), _Secondary([key])
    manager = _manager(primary, tier)
    context = ReqContext("owner")
    assert manager._reserve_scan(_scan("owner", [key], tier), 10)
    tier.finish(True)
    manager._process_finished_jobs()
    plan = manager._promotion_plans[context.req_id]
    assert plan.ready_source_jobs
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )
    manager.on_request_finished(context)
    assert context.req_id not in manager._promotion_plans
    assert manager._gpu_load_secondary_sources == {}
    _assert_empty(manager)
    event_names = [event for event, _fields in manager._saver_metrics.events]
    assert "promotion_gpu_load_prepared" not in event_names
    assert "promotion_gpu_load_completed" not in event_names


def test_summary_mode_omits_new_resource_shadow_event_when_cost_is_unavailable():
    manager = _manager(_Primary(2), _Secondary([]))
    manager._saver_metrics.mode = "summary"
    manager._promotion_execution_funnel_enabled = False
    manager._coordinator.estimate_recompute_cost_us = lambda *_args: None
    manager._coordinator.estimate_load_cost_us = lambda *_args: None
    assert manager._wait_for_promotion_resource(
        "summary-request",
        "cpu_reserve_limit",
        prefix_blocks=1,
        missing_blocks=1,
        reserve_limit_blocks=1,
        reserved_union_blocks=2,
        saved_tokens=16,
        load_blocks=1,
        now_ns=10,
    )
    names = [event for event, _fields in manager._saver_metrics.events]
    assert "promotion_resource_blocked" not in names
    assert "promotion_shadow_zero_increment_join" not in names
    assert "promotion_flight_submitted" not in names


def _patch_capacity_load_lifecycle(monkeypatch, manager):
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda _manager, _keys, _context: SimpleNamespace(),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda _manager, _keys, _context: None,
    )
    manager._release_promotion_plan = (
        lambda req_id, _reason: manager._promotion_plans.pop(req_id, None)
    )
    manager._record_promotion_state_snapshot = lambda **_kwargs: None


def test_capacity_completion_attributes_complete_cpu_and_ssd_kv_groups(
    monkeypatch,
):
    logical = [
        [_group_key(seed, group) for group in (0, 1)]
        for seed in (40, 41)
    ]
    keys = [key for group in logical for key in group]
    primary, tier = _Primary(8), _Secondary(keys)
    manager = _manager(primary, tier)
    _patch_capacity_load_lifecycle(monkeypatch, manager)
    request_id = "capacity:run:p0:recovery"
    assert manager.bind_capacity_probe(
        request_id=request_id,
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=0,
        capacity_role="recovery",
        prompt_tokens=48,
        prompt_token_ids_sha256="a" * 64,
        gpu_local_tokens=16,
    )
    manager._promotion_scans[request_id] = _scan(
        request_id, keys, tier
    )
    manager._promotion_plans[request_id] = SimpleNamespace(
        secondary_keys=set(logical[1]),
        logical_position_by_key=manager._logical_position_by_key(keys),
    )

    context = ReqContext(request_id)
    manager.prepare_load(keys, context)
    manager.complete_load(list(reversed(keys)), context)

    completed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_external_gpu_load_completed"
    )
    assert completed["success"] is True
    assert completed["complete_group_positions"] == [1, 2]
    assert completed["cpu_complete_group_positions"] == [1]
    assert completed["ssd_complete_group_positions"] == [2]
    assert completed["complete_tokens"] == 32
    assert completed["cpu_complete_tokens"] == 16
    assert completed["ssd_complete_tokens"] == 16
    assert {
        (item["logical_position"], item["group_index"], item["source"])
        for item in completed["key_position_pairs"]
    } == {
        (1, 0, "cpu"),
        (1, 1, "cpu"),
        (2, 0, "ssd"),
        (2, 1, "ssd"),
    }


def test_capacity_completion_fails_closed_for_incomplete_group_or_conflict(
    monkeypatch,
):
    key = _group_key(50, 0)
    primary, tier = _Primary(8), _Secondary([key])
    manager = _manager(primary, tier)
    _patch_capacity_load_lifecycle(monkeypatch, manager)
    request_id = "capacity:run:p1:recovery"
    binding = dict(
        request_id=request_id,
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=1,
        capacity_role="recovery",
        prompt_tokens=16,
        prompt_token_ids_sha256="b" * 64,
        gpu_local_tokens=0,
    )
    assert manager.bind_capacity_probe(**binding)
    assert manager.bind_capacity_probe(**binding)
    manager._promotion_scans[request_id] = _scan(
        request_id, [key], tier
    )
    context = ReqContext(request_id)
    manager.prepare_load([key], context)
    manager.complete_load([key], context)
    completed = next(
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_external_gpu_load_completed"
    )
    assert completed["success"] is False
    assert completed["failure_code"] == "incomplete_kv_group"
    assert completed["complete_tokens"] == 0

    conflict = dict(binding, gpu_local_tokens=16)
    assert manager.bind_capacity_probe(**conflict) is False
    conflict_event = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_scheduler_boundary_observed"
        and fields["success"] is False
    ][-1]
    assert conflict_event["failure_code"] == "binding_conflict"


def _bind_capacity_materialize(manager, request_id="capacity:run:p0:materialize"):
    assert manager.bind_capacity_probe(
        request_id=request_id,
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=0,
        capacity_role="materialize",
        prompt_tokens=32,
        prompt_token_ids_sha256="c" * 64,
        gpu_local_tokens=0,
    )
    return ReqContext(request_id)


def test_capacity_materialize_manifest_uses_actual_primary_selected_keys(monkeypatch):
    # 32 tokens / 16-token block * two KV groups: materialization owns all
    # full prompt blocks (4), unlike APC/recovery's 31-token cacheable edge.
    keys = [_key(61), _key(62), _key(63), _key(64)]
    manager = _manager(_Primary(8), _Secondary(keys))
    context = _bind_capacity_materialize(manager)
    manager._coordinator.observe_lookup = lambda *_args: None
    assert manager.lookup(keys[0], context) is False
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_store",
        lambda *_args: SimpleNamespace(keys_to_store=keys),
    )

    manager.prepare_store(keys, context)

    manifest = manager._capacity_store_manifests[context.req_id]
    assert manifest.requested_key_ids == tuple(sorted(offloading_manager._key_id(key) for key in keys))
    assert manifest.selected_key_ids == tuple(
        sorted(offloading_manager._key_id(key) for key in keys)
    )
    event, fields = next(
        item
        for item in manager._saver_metrics.events
        if item[0] == "capacity_store_manifest_published"
    )
    assert event == "capacity_store_manifest_published"
    assert fields["success"] is True
    assert fields["selected_key_ids"] == sorted(
        offloading_manager._key_id(key) for key in keys
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )
    manager.on_request_finished(context)
    finalized = [
        item
        for item in manager._saver_metrics.events
        if item[0] == "capacity_store_manifest_finalized"
    ][-1]
    assert finalized[1]["success"] is True
    with pytest.raises(ValueError, match="invalid capacity boundary binding"):
        manager.bind_capacity_probe(
            request_id="capacity:run:p1:materialize",
            schema="saver.capacity-boundary.v1",
            run_nonce="run",
            prefix_index=1,
            capacity_role="materialize",
            prompt_tokens=32,
            prompt_token_ids_sha256="d" * 64,
            gpu_local_tokens=16,
        )


def test_capacity_materialize_manifest_keeps_requested_geometry_when_primary_defers(
    monkeypatch,
):
    # This is the real capacity geometry: 4096 / 16 * one KV group = 256
    # requested materialization keys.  A deferred primary result is not a
    # conflict and cannot shrink that target to the selected (empty) set.
    keys = [_key(seed) for seed in range(256)]
    manager = _manager(_Primary(256), _Secondary(keys))
    manager._coordinator.expected_kv_groups = 1
    assert manager.bind_capacity_probe(
        request_id="capacity:run:p0:materialize-4096",
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=0,
        capacity_role="materialize",
        prompt_tokens=4096,
        prompt_token_ids_sha256="e" * 64,
        gpu_local_tokens=0,
    )
    context = ReqContext("capacity:run:p0:materialize-4096")
    primary_results = iter(
        [SimpleNamespace(keys_to_store=keys[:128]), None]
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_store",
        lambda *_args: next(primary_results),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )

    manager.prepare_store(keys[:128], context)
    assert manager.prepare_store(keys[128:], context) is None
    manifest = manager._capacity_store_manifests[context.req_id]
    assert len(manifest.requested_key_ids) == 256
    assert len(manifest.selected_key_ids) == 128
    assert manager._capacity_probe_bindings[context.req_id].failed_reason == ""

    manager.on_request_finished(context)
    finalized = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_store_manifest_finalized"
    ][-1]
    assert finalized["success"] is True
    assert finalized["requested_blocks"] == 256
    assert finalized["primary_selected_blocks"] == 128


def test_capacity_progress_ticks_once_completes_and_rejects_data_paths(monkeypatch):
    manager = _manager(_Primary(8), _Secondary([]))
    request_id = "capacity:run:p0:progress"
    context = ReqContext(request_id)
    assert manager.bind_capacity_probe(
        request_id=request_id,
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=0,
        capacity_role="progress",
        prompt_tokens=1,
        prompt_token_ids_sha256="f" * 64,
        gpu_local_tokens=0,
    )
    manager._maybe_process_finished_jobs = lambda: None
    manager._finalize_promotion_scans = lambda: None
    manager._flush_pending_promotions = lambda: None
    manager._submit_deferred_backing = lambda: None
    manager._flush_external_lookup_summary = lambda: None
    manager._coordinator.advance_step = lambda: None
    manager.secondary_tiers[0].on_schedule_end = lambda: None
    manager._record_promotion_state_snapshot = lambda **_kwargs: None
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )
    binding_events = list(manager._saver_metrics.events)

    # Empty collection callbacks are harmless no-ops; none may enter a data
    # path.  A lookup always carries one key and is therefore rejected below.
    assert manager.prepare_store([], context) is None
    assert manager.prepare_load([], context) is None
    manager.complete_store([], context)
    manager.complete_load([], context)
    assert manager._saver_metrics.events == binding_events

    manager.on_schedule_end()
    manager.on_schedule_end()
    ticks = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_progress_tick"
    ]
    assert len(ticks) == 1
    assert ticks[0]["success"] is True

    manager.on_request_finished(context)
    complete = [
        fields
        for event, fields in manager._saver_metrics.events
        if event == "capacity_progress_complete"
    ]
    assert len(complete) == 1
    assert complete[0]["success"] is True

    assert manager.bind_capacity_probe(
        request_id="capacity:run:p1:progress",
        schema="saver.capacity-boundary.v1",
        run_nonce="run",
        prefix_index=1,
        capacity_role="progress",
        prompt_tokens=1,
        prompt_token_ids_sha256="a" * 64,
        gpu_local_tokens=0,
    )
    bad_context = ReqContext("capacity:run:p1:progress")
    key = _key(99)
    assert manager.lookup(key, bad_context) is False
    with pytest.raises(RuntimeError, match="attempted to store"):
        manager.prepare_store([key], bad_context)
    with pytest.raises(RuntimeError, match="attempted GPU load"):
        manager.prepare_load([key], bad_context)
    with pytest.raises(RuntimeError, match="completed KV store"):
        manager.complete_store([key], bad_context)
    with pytest.raises(RuntimeError, match="completed GPU load"):
        manager.complete_load([key], bad_context)
    rejected_events = [
        event for event, _fields in manager._saver_metrics.events
        if event.startswith("capacity_progress_") and event.endswith("rejected")
    ]
    assert rejected_events == [
        "capacity_progress_lookup_rejected",
        "capacity_progress_store_rejected",
        "capacity_progress_gpu_load_rejected",
        "capacity_progress_store_rejected",
        "capacity_progress_gpu_load_rejected",
    ]
    assert not any(
        event.startswith("external_") or event.startswith("promotion_")
        for event, _fields in manager._saver_metrics.events
    )


@pytest.mark.parametrize("conflict", [False, True])
def test_capacity_materialize_manifest_is_idempotent_or_conflicts_closed(
    monkeypatch,
    conflict,
):
    keys = [_key(63), _key(64)]
    manager = _manager(_Primary(8), _Secondary(keys))
    context = _bind_capacity_materialize(manager)
    results = iter(
        [
            SimpleNamespace(keys_to_store=[keys[0]]),
            SimpleNamespace(keys_to_store=[keys[0]] if conflict else []),
        ]
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_store",
        lambda *_args: next(results),
    )

    manager.prepare_store(keys, context)
    manager.prepare_store(keys if not conflict else [keys[1]], context)

    events = [
        item for item in manager._saver_metrics.events
        if item[0].startswith("capacity_store_manifest")
    ]
    if conflict:
        assert events[-1][0] == "capacity_store_manifest_conflict"
        assert events[-1][1]["success"] is False
        assert (
            manager._capacity_probe_bindings[context.req_id].failed_reason
            == "selected_store_key_not_requested"
        )
    else:
        assert len(events) == 1
        assert events[0][1]["success"] is True
