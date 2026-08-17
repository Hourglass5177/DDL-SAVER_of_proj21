"""Focused tests for complete-prefix CPU/SSD promotion lifecycle."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import PrepareStoreOutput, ReqContext
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus
from vllm.v1.kv_offload.tiering.base import JobResult
from vllm.v1.request import RequestStatus

import src.integration.vllm.offloading.manager as offloading_manager
from src.integration.vllm.offloading.connector import SAVEROffloadingConnector
from src.integration.vllm.offloading.manager import (
    SAVERPrimaryTierOffloadingManager,
    SAVERTieringOffloadingManager,
    _ExternalGpuLoadAttribution,
    _PromotionScan,
)
from src.integration.vllm.offloading.metrics import _completed_external_loads
from src.integration.vllm.offloading.policy import (
    PromotionSourceSlotOffer,
    SAVERAdvisoryCachePolicy,
    SAVERDecision,
    SAVERPolicyCoordinator,
    Tier,
)
from src.runtime.adaptive_metrics import build_native_physical_prefix_reuse
from src.saver.engine.chain_survival import ChainSurvivalEvictionGroup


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


def _admission_manager() -> SAVERPrimaryTierOffloadingManager:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="adaptive",
    )
    manager = object.__new__(SAVERPrimaryTierOffloadingManager)
    manager._hash_block_size = 16
    manager._policy_mode = "chain"
    manager._admission_enabled = False
    manager._coordinator = coordinator
    manager._policy = SAVERAdvisoryCachePolicy(2, coordinator)
    manager._metrics = _Metrics()
    manager._num_blocks = 2
    manager._num_allocated_blocks = 2
    manager._free_list = []
    manager.counts = None
    manager.events = None
    manager.medium = CPULoadStoreSpec.medium()
    manager._recent_store_blocks = 0
    manager._backing_burst_ewma = 0.0
    manager._backing_group_defer_signature = None
    manager._promotion_source_slot_offer = None
    return manager


def test_hybrid_regret2_keeps_gpu_hook_dormant() -> None:
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="regret2",
    )
    assert manager.gpu_apc_hook is None
    assert manager.external_position_tracking_enabled is True


def test_single_group_lru_uses_shared_gpu_last_copy_hook() -> None:
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="lru",
    )

    assert manager.gpu_apc_hook is manager._coordinator


def _activate_admission_chain(manager: SAVERPrimaryTierOffloadingManager) -> None:
    engine = manager._coordinator.eviction_engine
    assert engine is not None
    content = b"admission-recalled"
    physical = (b"admission-evicted-0", b"admission-evicted-1")
    engine.begin_chain(0)
    engine.stage_access(0, content, 0, 2)
    assert engine.close_eviction_decision(
        0,
        (
            ChainSurvivalEvictionGroup(
                content,
                physical,
                2,
                2,
                (0, 1),
            ),
        ),
        physical,
    ) == 1
    assert engine.complete_access(0, content, reused=False)
    assert engine.finish_chain(0, commit_allowed=True)


def _seed_admission_resident(
    manager: SAVERPrimaryTierOffloadingManager,
) -> tuple[bytes, bytes]:
    resident = (_key(70, 0), _key(70, 1))
    for index, key in enumerate(resident):
        block = BlockStatus(index)
        block.ref_cnt = 0
        manager._policy.insert(key, block)
        manager._coordinator.mark_ssd_result(key, success=True)
    return resident


@pytest.mark.parametrize("incoming_priority", ((1.0, 0), (2.0, 0)))
def test_equal_or_hotter_chain_overflow_keeps_base_admission(
    monkeypatch: pytest.MonkeyPatch,
    incoming_priority: tuple[float, int],
) -> None:
    manager = _admission_manager()
    resident = _seed_admission_resident(manager)
    incoming = (_key(71, 0), _key(71, 1))
    _activate_admission_chain(manager)
    priorities = {
        manager._coordinator.content_id(resident[0]): (1.0, 0),
        manager._coordinator.content_id(incoming[0]): incoming_priority,
    }
    monkeypatch.setattr(
        manager._coordinator,
        "placement_priority",
        lambda key, *, req_id: priorities[manager._coordinator.content_id(key)],
    )

    result = manager.prepare_store(incoming, ReqContext("warm-overflow"))

    assert result is not None
    assert tuple(result.keys_to_store) == incoming
    assert tuple(result.evicted_keys) == resident
    assert not any(
        event == "chain_admission_veto"
        for event, _fields in manager._metrics.events
    )


def test_inactive_chain_overflow_keeps_base_admission() -> None:
    manager = _admission_manager()
    resident = _seed_admission_resident(manager)
    incoming = (_key(72, 0), _key(72, 1))

    result = manager.prepare_store(incoming, ReqContext("inactive-overflow"))

    assert result is not None
    assert tuple(result.keys_to_store) == incoming
    assert tuple(result.evicted_keys) == resident
    assert not any(
        event == "chain_admission_veto"
        for event, _fields in manager._metrics.events
    )


def test_growth_suffix_uses_reuse_for_natural_deferred_backing() -> None:
    manager = _admission_manager()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="adaptive",
        store_probation_tokens=16 * 64,
        store_frontier_growth_factor=4,
    )
    manager._coordinator = coordinator
    manager._policy_mode = "lru"
    manager._admission_enabled = True
    manager._num_blocks = 128
    manager._num_allocated_blocks = 0
    manager._free_list = []
    manager._policy = SAVERAdvisoryCachePolicy(128, coordinator)

    prefix = tuple(_key(index) for index in range(64))
    suffix = tuple(_key(64 + index) for index in range(29))
    first = manager.prepare_store(prefix, ReqContext("prime"))
    assert first is not None
    manager.complete_store(first.keys_to_store, ReqContext("prime"), True)

    coordinator.record_initial_gpu_prefix("growth", 64)
    growth = manager.prepare_store(
        (*prefix, *suffix),
        ReqContext("growth"),
    )
    assert growth is not None
    assert tuple(growth.keys_to_store) == suffix
    manager.complete_store(growth.keys_to_store, ReqContext("growth"), True)
    assert coordinator.urgent_backing_keys() == ()

    manager.touch(suffix, ReqContext("growth"))
    coordinator.finish_request("growth")
    manager.touch(suffix, ReqContext("growth-reuse"))
    assert coordinator.urgent_backing_keys() == suffix

    for key in suffix:
        coordinator.mark_ssd_pending(key)
        assert key in coordinator.urgent_backing_keys()
        coordinator.mark_ssd_result(key, success=True)
    assert coordinator.urgent_backing_keys() == ()

    manager.touch(suffix, ReqContext("growth-reuse-again"))
    assert coordinator.urgent_backing_keys() == ()
    coordinator.finish_request("prime")
    coordinator.finish_request("growth-reuse")
    coordinator.finish_request("growth-reuse-again")
    assert coordinator.active_request_count() == 0


def test_strictly_colder_overflow_vetoes_complete_new_tail_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _admission_manager()
    resident = _seed_admission_resident(manager)
    first = (_key(73, 0), _key(73, 1))
    second = (_key(74, 0), _key(74, 1))
    incoming = (first[0], second[0], first[1], second[1])
    _activate_admission_chain(manager)
    priorities = {
        manager._coordinator.content_id(resident[0]): (1.0, 0),
        manager._coordinator.content_id(first[0]): (0.5, 0),
    }
    monkeypatch.setattr(
        manager._coordinator,
        "placement_priority",
        lambda key, *, req_id: priorities[manager._coordinator.content_id(key)],
    )
    engine = manager._coordinator.eviction_engine
    assert engine is not None
    ghost_before = engine.state_summary()["ghost"].copy()

    result = manager.prepare_store(incoming, ReqContext("cold-overflow"))

    assert result is not None
    assert result.keys_to_store == []
    assert result.evicted_keys == []
    assert tuple(manager._policy.blocks) == resident
    ghost_after = engine.state_summary()["ghost"]
    assert ghost_after == ghost_before
    vetoes = [
        fields
        for event, fields in manager._metrics.events
        if event == "chain_admission_veto"
    ]
    assert vetoes == [
        {
            "request_id": "cold-overflow",
            "comparisons": 1,
            "incoming_rejections": 1,
            "rejected_blocks": 4,
            "rejected_groups": 2,
        }
    ]


class _Coordinator:
    expected_kv_groups = 2
    prefix_closure_enabled = False

    def active_request_count(self):
        return 0

    def native_run_telemetry_summary(self):
        return {}

    def observe_lookup(self, *_args):
        return None

    def observe_prefix_lookup(self, *_args, **_kwargs):
        return None

    def censor_prefix_request(self, *_args, **_kwargs):
        return None

    def decide_load(self, *_args, **_kwargs):
        return SAVERDecision("load", True, Tier.GPU, 1, "accepted")

    def resident_epoch(self, *_args):
        return None

    def record_external_gpu_load_cost(self, _source, transfer_us):
        return transfer_us

    def emit_feature_summary(self):
        return None

    def record_initial_gpu_prefix(self, request_id, blocks):
        prefixes = getattr(self, "initial_gpu_prefix_blocks", {})
        prefixes.setdefault(request_id, blocks)
        self.initial_gpu_prefix_blocks = prefixes


class _Primary:
    def __init__(self, capacity: int):
        self._capacity_blocks = capacity
        self.state = {}
        self.pins = defaultdict(int)
        self.prepare_write_calls = []
        self.touch_calls = []
        self.exact_reserve_success = True
        self.exact_reserve_calls = []
        self.destructive_reserve_calls = []
        self.destructive_victims = []
        self.reserve_promotion_success = True
        self.reserve_promotion_calls = []
        self.reserve_promotion_evicted_keys = []
        self.reverse_promotion_allocation = False
        self.next_promotion_source_slot_offer = None
        self.promotion_source_slot_offer = None
        self.pop_promotion_source_slot_offer_calls = 0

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

    def reserve_promotion_exact(self, keys, context, offer):
        keys = list(keys)
        self.exact_reserve_calls.append((keys, context.req_id, offer))
        if not self.exact_reserve_success:
            return None
        allocated = list(reversed(keys)) if self.reverse_promotion_allocation else keys
        for key in offer.victim_keys:
            self.state.pop(key, None)
        for key in allocated:
            self.state[key] = None
        return PrepareStoreOutput(
            keys_to_store=allocated,
            store_spec=CPULoadStoreSpec(
                np.arange(200, 200 + len(allocated))
            ),
            evicted_keys=list(offer.victim_keys),
        )

    def reserve_promotion(self, keys, context):
        keys = list(keys)
        self.reserve_promotion_calls.append((keys, context.req_id))
        if not self.reserve_promotion_success:
            self.promotion_source_slot_offer = (
                self.next_promotion_source_slot_offer
            )
            return None
        for key in self.reserve_promotion_evicted_keys:
            self.state.pop(key, None)
        for key in keys:
            self.state[key] = None
        return PrepareStoreOutput(
            keys_to_store=keys,
            store_spec=CPULoadStoreSpec(np.arange(300, 300 + len(keys))),
            evicted_keys=list(self.reserve_promotion_evicted_keys),
        )

    def reserve_promotion_destructive(self, keys, context):
        keys = list(keys)
        self.destructive_reserve_calls.append((keys, context.req_id))
        for key in self.destructive_victims:
            self.state.pop(key, None)
        for key in keys:
            self.state[key] = None
        return PrepareStoreOutput(
            keys_to_store=keys,
            store_spec=CPULoadStoreSpec(np.arange(400, 400 + len(keys))),
            evicted_keys=list(self.destructive_victims),
        )

    def pop_promotion_source_slot_offer(self):
        self.pop_promotion_source_slot_offer_calls += 1
        offer = self.promotion_source_slot_offer
        self.promotion_source_slot_offer = None
        return offer

    complete_store = complete_write

    @property
    def capacity_blocks(self):
        return self._capacity_blocks

    def has_inflight_blocks(self):
        return any(count > 0 for count in self.pins.values()) or any(
            value is None for value in self.state.values()
        )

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

    def touch(self, keys, context):
        self.touch_calls.append((list(keys), context.req_id))

    def shutdown(self):
        return None


class _Secondary:
    tier_type = "fake-ssd"

    def __init__(self, resident):
        self.resident = set(resident)
        self.jobs = []
        self.finished = []
        self.canceled = []
        self.touch_calls = []
        self.source_exchange_submissions = []
        self.source_exchange_completed = []
        self.source_exchange_rollbacks = []
        self.source_exchange_success = True
        self.source_exchange_failure_code = ""

    def lookup(self, key, _context):
        return key in self.resident

    lookup_for_plan = lookup

    def submit_load(self, metadata):
        self.jobs.append(metadata)

    def submit_source_slot_exchange(self, metadata, victim_keys, victim_block_ids):
        self.jobs.append(metadata)
        self.source_exchange_submissions.append(
            (metadata, tuple(victim_keys), tuple(victim_block_ids))
        )
        return len(tuple(victim_keys))

    def source_slot_exchange_status(self, _job_id):
        return {
            "success": self.source_exchange_success,
            "failure_code": self.source_exchange_failure_code,
        }

    def complete_source_slot_exchange(self, job_id, block_ids):
        self.source_exchange_completed.append((job_id, tuple(block_ids)))

    def rollback_source_slot_exchange(self, job_id):
        self.source_exchange_rollbacks.append(job_id)

    def get_finished_jobs(self):
        result, self.finished = self.finished, []
        return result

    def finish(self, success):
        assert len(self.jobs) == 1
        self.finished.append(JobResult(self.jobs[0].job_id, success))

    def cancel_load(self, job_id):
        self.canceled.append(job_id)

    def touch(self, keys, context):
        applied = [key for key in keys if key in self.resident]
        self.touch_calls.append((applied, context.req_id))
        return len(applied)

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
    manager._promotion_destructive_threshold_blocks = 0
    manager._promotion_plans = {}
    manager._promotion_scans = {}
    manager._external_lookup_position_bases = {}
    manager._external_lookup_initial_prefills = {}
    manager._external_lookup_verified_positions = {}
    manager._external_lookup_batch_positions = {}
    manager._direct_ready_prefix_positions = {}
    manager._promotion_bypass = set()
    manager._promotion_reserved_refs = {}
    manager._promotion_job_tokens = {}
    manager._promotion_key_jobs = {}
    manager._next_promotion_flight_generation = 0
    manager._external_gpu_load_attributions = {}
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
    manager._native_run_quiescent = False
    manager._request_level_tiers = defaultdict(set)
    manager.events = None
    manager._backing_mode = "eager"
    manager._backing_block_bytes = 10
    return manager


def test_external_reset_reopens_run_scoped_ssd_and_resets_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ResetTier:
        tier_type = "fake-ssd"

        def __init__(self, offloading_spec, primary_kv_view, **kwargs):
            self._offloading_spec = offloading_spec
            self._primary_kv_view = primary_kv_view
            self._slab_path = SimpleNamespace(parent="/tmp/saver-reset")
            self._capacity_bytes = 80
            self._max_pending_read_jobs = 2
            self._max_pending_write_jobs = 2
            self._max_pending_write_bytes = 80
            self._last_copy_admission_enabled = True
            self.kwargs = kwargs
            self.closed = False

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(offloading_manager, "SAVERSSDSecondaryTier", _ResetTier)
    primary, tier = _Primary(6), _ResetTier(
        SimpleNamespace(extra_config={}),
        object(),
    )
    primary.reset_calls = 0
    primary.reset_cache = lambda: setattr(
        primary, "reset_calls", primary.reset_calls + 1
    )
    primary.get_kv_memoryview = lambda: object()
    manager = _manager(primary, tier)

    manager.reset_cache()

    assert tier.closed is True
    assert primary.reset_calls == 1
    assert len(manager.secondary_tiers) == 1
    assert manager.secondary_tiers[0] is not tier
    assert manager._transfer_jobs == {}
    assert manager._pending_load_submissions == {}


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
    assert geometry["physical_key_block_bytes"] == 10
    assert geometry["logical_block_bytes"] == 20
    assert completion["completed_blocks"] == 2
    assert completion["expected_kv_groups"] == 2


def test_preliminary_touch_updates_primary_only():
    keys = [_key(1, 0), _key(1, 1)]
    primary, tier = _Primary(2), _Secondary(keys)
    manager = _manager(primary, tier)

    manager.touch(keys, ReqContext("preliminary"))

    assert primary.touch_calls == [(keys, "preliminary")]
    assert tier.touch_calls == []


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
    assert manager._external_lookup_initial_prefills == {}
    assert manager._external_lookup_batch_positions == {}
    assert manager._direct_ready_prefix_positions == {}
    assert manager._promotion_reserved_refs == {}
    assert manager._promotion_job_tokens == {}
    assert manager._promotion_key_jobs == {}
    assert manager._transfer_jobs == {}


def test_connector_sets_gpu_prefix_base_before_native_lookup():
    class Manager:
        def __init__(self):
            self.positions = []

        def set_external_lookup_position_base(
            self, request_id, position, *, initial_prefill
        ):
            self.positions.append((request_id, position, initial_prefill))

    manager = Manager()

    class Scheduler:
        active_kv_streaming = False
        config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(offloaded_block_size=32),)
        )

        def __init__(self):
            self.manager = manager

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 64, True

    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = Scheduler()
    request = SimpleNamespace(
        request_id="base-owner", prefill_stats=object(), num_preemptions=0
    )

    assert connector.get_num_new_matched_tokens(request, 96) == (64, True)
    request.num_preemptions = 1
    assert connector.get_num_new_matched_tokens(request, 64) == (64, True)
    request.prefill_stats = None
    assert connector.get_num_new_matched_tokens(request, 32) == (64, True)
    assert manager.positions == [
        (request.request_id, 3, True),
        (request.request_id, 2, False),
        (request.request_id, 1, False),
    ]

    request.num_preemptions = 0
    assert connector.get_num_new_matched_tokens(request, 32) == (64, True)
    assert manager.positions[-1] == (request.request_id, 1, True)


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
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(
        active_kv_streaming=False,
        manager=SimpleNamespace(
            ssd_last_copy_admission_enabled=False,
            record_cache_geometry=lambda blocks: calls.append(
                ("geometry", blocks)
            )
        )
    )
    pool = SimpleNamespace(
        num_gpu_blocks=727,
        set_gpu_apc_hook=lambda hook: calls.append(("hook", hook)),
    )

    connector.bind_gpu_block_pool(pool)

    assert calls == [("geometry", 727), ("hook", None)]


def test_preemption_cpu_signal_is_the_complete_ready_prefix_across_groups():
    ready = SimpleNamespace(is_ready=True)
    pending = SimpleNamespace(is_ready=False)
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary._policy = SimpleNamespace(
        get=lambda key: {
            b"g0-ready-0": ready,
            b"g0-ready-1": ready,
            b"g0-pending": pending,
            b"g1-ready-0": ready,
            b"g1-pending": pending,
        }.get(key)
    )

    assert primary.cpu_ready_prefix_blocks(
        (b"g0-ready-0", b"g0-ready-1", b"g0-pending")
    ) == 2
    assert primary.cpu_ready_prefix_blocks(
        (b"g1-ready-0", b"g1-pending", b"g0-ready-1")
    ) == 1

    tiering = object.__new__(SAVERTieringOffloadingManager)
    tiering.primary_tier = primary
    assert tiering.cpu_ready_prefix_stats(
        (
            (b"g0-ready-0", b"g0-ready-1", b"g0-pending"),
            (b"g1-ready-0", b"g1-pending", b"g0-ready-1"),
        )
    ) == (1, 3)


def test_connector_registers_last_copy_residency_probe_without_gpu_hook():
    hooks = []
    probes = []
    residency_probe = lambda _key: True
    connector = object.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(
        active_kv_streaming=False,
        manager=SimpleNamespace(
            ssd_last_copy_admission_enabled=True,
            record_cache_geometry=lambda _blocks: None,
            set_gpu_residency_probe=probes.append,
        )
    )
    pool = SimpleNamespace(
        num_gpu_blocks=160,
        set_gpu_apc_hook=hooks.append,
        is_gpu_apc_resident=residency_probe,
    )

    connector.bind_gpu_block_pool(pool)

    assert hooks == [None]
    assert probes == [residency_probe]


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


def test_unactionable_urgent_backing_is_consumed() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
    )
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary._coordinator = coordinator
    primary._policy = SAVERAdvisoryCachePolicy(4, coordinator)
    incomplete = _key(90, 0)
    oversized = (_key(91, 0), _key(91, 1))
    for index, key in enumerate((incomplete, *oversized)):
        block = BlockStatus(index)
        block.ref_cnt = 0
        primary._policy.insert(key, block)
    coordinator.request_urgent_backing((incomplete, oversized[0]))

    assert primary.actionable_urgent_backing_blocks(1) == 0
    assert coordinator.urgent_backing_keys() == ()


def test_terminal_urgent_backing_retries_are_bounded_before_quiescence() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=1,
        policy_mode="lru",
        ssd_enabled=True,
        backing_mode="deferred",
        backing_retry_limit=2,
    )
    primary = object.__new__(SAVERPrimaryTierOffloadingManager)
    primary._coordinator = coordinator
    primary._policy = SAVERAdvisoryCachePolicy(2, coordinator)
    primary._metrics = _Metrics()
    primary._backing_group_defer_signature = None
    key = _key(92)
    block = BlockStatus(0)
    block.ref_cnt = 0
    primary._policy.insert(key, block)
    coordinator.request_urgent_backing((key,))
    primary.cpu_pressure = lambda: 0.1
    primary.backing_reserve_target = lambda _ratio: 1
    primary.has_inflight_blocks = lambda: block.ref_cnt != 0

    def prepare_read(keys, _context):
        assert tuple(keys) == (key,)
        block.ref_cnt += 1
        return CPULoadStoreSpec(np.asarray([block.block_id]))

    def complete_read(keys, _context):
        assert tuple(keys) == (key,)
        assert block.ref_cnt == 1
        block.ref_cnt -= 1

    primary.prepare_read = prepare_read
    primary.complete_read = complete_read

    class BackingTier:
        def __init__(self):
            self.jobs = []
            self.finished = []
            self.submissions = 0
            self.mark_pending_on_submit = True

        def stats(self):
            return {
                "pending_jobs": len(self.jobs),
                "pending_read_jobs": 0,
                "pending_write_jobs": 0,
                "capacity_blocks": 8,
            }

        def submit_store(self, metadata):
            self.submissions += 1
            self.jobs.append(metadata)
            if self.mark_pending_on_submit:
                for submitted_key in metadata.keys:
                    coordinator.mark_ssd_pending(submitted_key)

        def finish(self, outcome):
            metadata = self.jobs.pop(0)
            for submitted_key in metadata.keys:
                if outcome == "failure":
                    coordinator.mark_ssd_result(
                        submitted_key,
                        success=False,
                    )
                else:
                    coordinator.mark_ssd_skipped(
                        submitted_key,
                        reason="write_backpressure",
                    )
            self.finished.append(JobResult(metadata.job_id, False))

        def get_finished_jobs(self):
            finished, self.finished = self.finished, []
            return finished

    tier = BackingTier()
    manager = _manager(primary, tier)
    manager._coordinator = coordinator
    manager._backing_mode = "deferred"
    manager._backing_low_watermark = 0.2
    manager._backing_high_watermark = 0.8
    manager._backing_reserve_ratio = 0.5
    manager._backing_step_bytes = 10
    manager._backing_block_bytes = 10
    manager._backing_max_active_requests = 0
    manager._backing_max_inflight_jobs = 1
    manager._backing_context = ReqContext("__saver_deferred_backing__")
    manager._backing_pressure_active = False
    manager._backing_pressure_episode = 0
    manager._backing_pressure_credit_blocks = 0
    manager._backing_pressure_initial_deficit = 0
    manager._backing_pressure_best_deficit = 0
    manager._backing_defer_reason = None

    assert manager._native_run_work_state()["deferred_backing_blocks"] == 1
    manager._maybe_record_native_run_quiescence()
    assert not any(
        event == "native_run_quiescent"
        for event, _fields in manager._saver_metrics.events
    )

    manager._submit_deferred_backing()
    manager._submit_deferred_backing()
    assert tier.submissions == 1
    assert coordinator.urgent_backing_keys() == (key,)
    assert block.ref_cnt == 1

    tier.finish("failure")
    manager._process_finished_jobs()
    assert coordinator.urgent_backing_keys() == (key,)
    assert manager._native_run_work_state()["deferred_backing_blocks"] == 1

    tier.mark_pending_on_submit = False
    manager._submit_deferred_backing()
    assert tier.submissions == 2
    manager._submit_deferred_backing()
    assert tier.submissions == 2
    tier.finish("resource_skip")
    manager._process_finished_jobs()

    assert coordinator.urgent_backing_keys() == ()
    assert coordinator._states[key].ssd_backing_attempts == 2
    assert manager.has_pending_work() is False
    manager._maybe_record_native_run_quiescence()
    for _ in range(3):
        manager._submit_deferred_backing()
        manager._maybe_record_native_run_quiescence()
    assert tier.submissions == 2
    assert sum(
        event == "native_run_quiescent"
        for event, _fields in manager._saver_metrics.events
    ) == 1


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


def test_cpu_reserve_unavailable_retries_while_promotion_plan_is_active():
    active_key = _key(33)
    ready_key = _key(34)
    retry_key = _key(35)
    overflow_key = _key(38)
    primary, tier = _Primary(4), _Secondary(
        [active_key, retry_key, overflow_key]
    )
    primary.state[ready_key] = True
    manager = _manager(primary, tier)

    assert manager._reserve_scan(_scan("active", [active_key]))
    retry_scan = _scan("retry", [ready_key, retry_key])
    manager._promotion_scans["retry"] = retry_scan
    manager._promotion_scans["overflow"] = _scan("overflow", [overflow_key])
    prepare_write = primary.prepare_write
    primary.prepare_write = lambda _keys, _context: None

    manager._finalize_promotion_scans()

    assert manager._promotion_scans == {"retry": retry_scan}
    assert "retry" not in manager._promotion_bypass
    assert "overflow" in manager._promotion_bypass
    assert (
        len(manager._promotion_plans) + len(manager._promotion_scans)
        == manager._promotion_max_owners
    )
    assert primary.pins[ready_key] == 0

    tier.finish(True)
    manager._process_finished_jobs()
    manager._release_promotion_plan("active", "gpu_load_prepared")
    primary.prepare_write = prepare_write
    manager._finalize_promotion_scans()

    assert manager._promotion_scans == {}
    assert "retry" in manager._promotion_plans
    assert "retry" not in manager._promotion_bypass
    assert primary.pins[ready_key] == 1


def test_cpu_reserve_unavailable_retries_while_gpu_load_is_active(monkeypatch):
    load_key = _key(39)
    ready_key = _key(40)
    retry_key = _key(41)
    primary, tier = _Primary(3), _Secondary([load_key, retry_key])
    primary.state[ready_key] = True
    manager = _manager(primary, tier)
    load_context = ReqContext("loading")

    assert manager._reserve_scan(_scan(load_context.req_id, [load_key]))
    tier.finish(True)
    manager._process_finished_jobs()
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "prepare_load",
        lambda _manager, keys, context: primary.prepare_read(keys, context),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda _manager, keys, context: primary.complete_read(keys, context),
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )
    manager.prepare_load([load_key], load_context)
    manager.on_request_finished(load_context)

    assert manager._promotion_plans == {}
    assert manager._external_gpu_load_attributions == {}
    assert primary.pins[load_key] == 1

    retry_scan = _scan("retry", [ready_key, retry_key])
    manager._promotion_scans["retry"] = retry_scan
    primary.prepare_write = lambda _keys, _context: None
    manager._finalize_promotion_scans()

    assert manager._promotion_scans == {"retry": retry_scan}
    assert "retry" not in manager._promotion_bypass
    assert primary.pins[ready_key] == 0

    manager.complete_load([load_key], load_context)
    assert primary.pins[load_key] == 0
    manager._finalize_promotion_scans()

    assert manager._external_gpu_load_attributions == {}
    assert manager._promotion_scans == {}
    assert "retry" in manager._promotion_bypass
    assert primary.pins[ready_key] == 0


def test_cpu_reserve_unavailable_without_active_plan_bypasses_immediately():
    ready_key = _key(36)
    missing_key = _key(37)
    primary, tier = _Primary(2), _Secondary([missing_key])
    primary.state[ready_key] = True
    primary.prepare_write = lambda _keys, _context: None
    manager = _manager(primary, tier)
    manager._promotion_scans["no-active"] = _scan(
        "no-active", [ready_key, missing_key]
    )

    manager._finalize_promotion_scans()

    assert manager._promotion_scans == {}
    assert "no-active" in manager._promotion_bypass
    assert primary.pins[ready_key] == 0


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


def test_schedule_end_expires_stale_promotion_and_releases_plan_resources(
    monkeypatch,
):
    ready_key = _key(42)
    ssd_key = _key(43)
    primary, tier = _Primary(2), _Secondary([ssd_key])
    primary.state[ready_key] = True
    manager = _manager(primary, tier)
    manager._promotion_stall_timeout_ns = 10

    assert manager._reserve_scan(
        _scan("schedule-end-stale", [ready_key, ssd_key]),
        now_ns=100,
    )
    job_id = next(iter(manager._promotion_job_tokens))
    token = manager._promotion_job_tokens[job_id]
    assert primary.pins[ready_key] == 1
    assert manager._promotion_reserved_refs == {ready_key: 1, ssd_key: 2}
    assert token.consumers == {"schedule-end-stale"}

    monkeypatch.setattr(offloading_manager.time, "monotonic_ns", lambda: 111)
    manager._finalize_promotion_scans = lambda: None
    manager._flush_pending_promotions = lambda: None
    tier.on_schedule_end = lambda: None
    manager._submit_deferred_backing = lambda: None
    manager._flush_external_lookup_summary = lambda: None
    manager._coordinator.advance_step = lambda: None
    manager._maybe_record_native_run_quiescence = lambda: None

    manager.on_schedule_end()

    assert manager._promotion_plans == {}
    assert "schedule-end-stale" in manager._promotion_bypass
    assert primary.pins[ready_key] == 0
    assert manager._promotion_reserved_refs == {ssd_key: 1}
    assert token.consumers == set()
    assert tier.canceled == [job_id]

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


def _start_exchange(manager, tier, request_id, incoming, victims):
    context = ReqContext(request_id)
    offer = PromotionSourceSlotOffer(
        victim_keys=tuple(victims),
        exchange_keys=tuple(victims),
        initial_safe_blocks=0,
    )
    manager._start_source_slot_exchange(
        _scan(request_id, incoming),
        prefix_keys=set(incoming),
        ready_keys=[],
        load_keys=list(incoming),
        missing_by_tier={tier: list(incoming)},
        dependencies={},
        offer=offer,
        now_ns=100,
    )
    return context, offer


def test_source_slot_exchange_shared_cancel_keeps_flight_and_exact_publish():
    incoming = [_key(90, group) for group in (0, 1)]
    victims = [_key(91, group) for group in (0, 1)]
    primary, tier = _Primary(4), _Secondary(incoming)
    primary.state.update({key: True for key in victims})
    manager = _manager(primary, tier)
    producer, offer = _start_exchange(
        manager,
        tier,
        "exchange-producer",
        incoming,
        victims,
    )

    assert manager._reserve_scan(_scan("exchange-consumer", incoming))
    manager._release_promotion_plan(producer.req_id, "request_finished")
    token = next(iter(manager._promotion_job_tokens.values()))
    assert token.consumers == {"exchange-consumer"}
    assert tier.canceled == []
    tier.finish(True)
    manager._process_finished_jobs()

    assert primary.exact_reserve_calls == [
        (incoming, producer.req_id, offer)
    ]
    assert all(primary.pins[key] == 0 for key in victims)
    assert all(primary.state[key] is True for key in incoming)
    assert len(tier.source_exchange_completed) == 1
    assert tier.source_exchange_rollbacks == []
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "promotion_source_slot_exchange"
    )
    assert event == {
        "request_id": producer.req_id,
        "required_evictions": 2,
        "initial_safe_blocks": 0,
        "exchange_blocks": 2,
        "incoming_ssd_blocks": 2,
        "actual_evicted_blocks": 2,
        "read_bytes": 20,
        "rewrite_bytes": 20,
        "success": True,
        "failure_code": "",
        "cpu_reserve_path": "exact",
    }
    assert primary.reserve_promotion_calls == []
    manager._release_promotion_plan("exchange-consumer", "gpu_load_prepared")
    _assert_empty(manager)


def test_source_slot_exchange_maps_staging_to_reordered_cpu_allocation():
    incoming = [_key(98, group) for group in (0, 1)]
    victims = [_key(99, group) for group in (0, 1)]
    primary, tier = _Primary(4), _Secondary(incoming)
    primary.state.update({key: True for key in victims})
    primary.reverse_promotion_allocation = True
    manager = _manager(primary, tier)
    context, _offer = _start_exchange(
        manager,
        tier,
        "exchange-reordered-allocation",
        incoming,
        victims,
    )

    tier.finish(True)
    manager._process_finished_jobs()

    # The CPU store spec is indexed by keys_to_store, while the SSD staging
    # buffer is indexed by token.keys. Preserve the key-to-slot association.
    assert tier.source_exchange_completed == [
        (tier.jobs[0].job_id, (201, 200))
    ]
    assert all(primary.state[key] is True for key in incoming)
    manager._release_promotion_plan(context.req_id, "gpu_load_prepared")
    _assert_empty(manager)


def test_large_promotion_can_drop_last_copy_without_source_slot_exchange(
    monkeypatch,
):
    incoming = [_key(110, group) for group in (0, 1)]
    victims = [_key(111, group) for group in (0, 1)]
    offer = PromotionSourceSlotOffer(
        victim_keys=tuple(victims),
        exchange_keys=tuple(victims),
        initial_safe_blocks=0,
    )
    primary, tier = _Primary(4), _Secondary(incoming)
    primary.state.update({key: True for key in victims})
    primary.reserve_promotion_success = False
    primary.next_promotion_source_slot_offer = offer
    primary.destructive_victims = victims
    manager = _manager(primary, tier)
    manager._promotion_destructive_threshold_blocks = 2
    monkeypatch.setattr(
        offloading_manager,
        "SAVERPrimaryTierOffloadingManager",
        _Primary,
    )

    assert manager._reserve_scan(_scan("destructive", incoming))

    assert primary.destructive_reserve_calls == [
        (incoming, "destructive")
    ]
    assert tier.source_exchange_submissions == []
    assert len(tier.jobs) == 1
    tier.finish(True)
    manager._process_finished_jobs()

    assert all(primary.state[key] is True for key in incoming)
    assert all(key not in primary.state for key in victims)
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "promotion_destructive_reservation"
    )
    assert event == {
        "success": True,
        "request_id": "destructive",
        "incoming_ssd_blocks": 2,
        "evicted_cpu_blocks": 2,
        "required_victims": 2,
        "exchange_blocks_avoided": 2,
        "selection_guard": "cold_one_shot_reuse_prefix",
        "threshold_blocks": 2,
    }
    manager._release_promotion_plan("destructive", "gpu_load_prepared")
    _assert_empty(manager)


def test_partial_source_slot_exchange_does_not_enable_destructive_promotion(
    monkeypatch,
):
    incoming = [_key(112, group) for group in (0, 1)]
    victims = [_key(113, group) for group in (0, 1)]
    offer = PromotionSourceSlotOffer(
        victim_keys=tuple(victims),
        exchange_keys=(victims[0],),
        initial_safe_blocks=0,
    )
    primary, tier = _Primary(4), _Secondary(incoming)
    primary.state.update({key: True for key in victims})
    primary.reserve_promotion_success = False
    primary.next_promotion_source_slot_offer = offer
    primary.destructive_victims = victims
    manager = _manager(primary, tier)
    manager._promotion_destructive_threshold_blocks = 1
    monkeypatch.setattr(
        offloading_manager,
        "SAVERPrimaryTierOffloadingManager",
        _Primary,
    )

    assert manager._reserve_scan(_scan("partial-exchange", incoming))

    assert primary.destructive_reserve_calls == []
    assert len(tier.source_exchange_submissions) == 1
    tier.finish(True)
    manager._process_finished_jobs()
    manager._release_promotion_plan(
        "partial-exchange", "gpu_load_prepared"
    )
    _assert_empty(manager)


def test_source_slot_exchange_safe_retry_commits_without_fallback():
    incoming = [_key(92, group) for group in (0, 1)]
    victims = [_key(93, group) for group in (0, 1)]
    safe_victim = _key(94)
    primary, tier = _Primary(6), _Secondary(incoming)
    primary.state.update({key: True for key in [*victims, safe_victim]})
    primary.exact_reserve_success = False
    primary.reserve_promotion_evicted_keys = [safe_victim]
    manager = _manager(primary, tier)
    context, offer = _start_exchange(
        manager,
        tier,
        "exchange-safe-retry",
        incoming,
        victims,
    )

    tier.finish(True)
    manager._process_finished_jobs()

    assert primary.exact_reserve_calls == [(incoming, context.req_id, offer)]
    assert primary.reserve_promotion_calls == [(incoming, context.req_id)]
    assert all(primary.state[key] is True for key in victims)
    assert safe_victim not in primary.state
    assert all(primary.state[key] is True for key in incoming)
    assert tier.source_exchange_completed == [
        (tier.jobs[0].job_id, (300, 301))
    ]
    assert tier.source_exchange_rollbacks == []
    assert context.req_id not in manager._promotion_bypass
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "promotion_source_slot_exchange"
    )
    assert event["success"] is True
    assert event["actual_evicted_blocks"] == 1
    assert event["cpu_reserve_path"] == "safe_retry"
    manager._release_promotion_plan(context.req_id, "gpu_load_prepared")
    _assert_empty(manager)


def test_source_slot_exchange_cpu_reserve_failure_restores_ssd_sources():
    incoming = [_key(95, group) for group in (0, 1)]
    victims = [_key(96, group) for group in (0, 1)]
    primary, tier = _Primary(4), _Secondary(incoming)
    primary.state.update({key: True for key in victims})
    primary.exact_reserve_success = False
    primary.reserve_promotion_success = False
    primary.next_promotion_source_slot_offer = PromotionSourceSlotOffer(
        victim_keys=(_key(97),),
        exchange_keys=(_key(97),),
        initial_safe_blocks=0,
    )
    manager = _manager(primary, tier)
    context, _offer = _start_exchange(
        manager,
        tier,
        "exchange-rollback",
        incoming,
        victims,
    )

    tier.finish(True)
    manager._process_finished_jobs()

    assert all(primary.pins[key] == 0 for key in victims)
    assert all(primary.state[key] is True for key in victims)
    assert set(incoming) <= tier.resident
    assert tier.source_exchange_completed == []
    assert tier.source_exchange_rollbacks == [tier.jobs[0].job_id]
    assert primary.pop_promotion_source_slot_offer_calls == 1
    assert primary.promotion_source_slot_offer is None
    assert context.req_id in manager._promotion_bypass
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "promotion_source_slot_exchange"
    )
    assert event["success"] is False
    assert event["failure_code"] == "cpu_reserve_failed"
    assert event["actual_evicted_blocks"] == 0
    assert event["cpu_reserve_path"] == "safe_retry"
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
    clock = iter((1_000_000, 9_000_000))
    monkeypatch.setattr(
        offloading_manager.time,
        "perf_counter_ns",
        lambda: next(clock),
    )
    manager.prepare_load(load_keys, context)
    manager.complete_load(load_keys, context)

    event = next(
        {"event": name, **fields}
        for name, fields in manager._saver_metrics.events
        if name == "external_gpu_load_completed"
    )
    assert event["success"] is True
    assert event["external_kv_access_batch_latency_us"] == 8_000.0
    assert event["external_kv_access_latency_us"] == 2_000.0
    assert event["cpu_primary_blocks"] == 1
    assert event["ssd_promotion_blocks"] == 1
    assert [row["source"] for row in event["key_source_classes"]] == [
        "ssd_promotion",
        "ssd_promotion",
        "cpu_primary",
        "cpu_primary",
    ]
    assert {
        row["external_kv_access_latency_us"]
        for row in event["key_source_classes"]
    } == {2_000.0}


@pytest.mark.parametrize(
    ("position_basis", "expected_positions"),
    (
        ("verified_lookup_prefix", "authoritative"),
        ("prepare_key_order", None),
    ),
)
def test_completed_gpu_load_passes_only_authoritative_positions_to_feedback(
    monkeypatch, position_basis, expected_positions
):
    keys = [_key(60, group) for group in (0, 1)]
    primary, tier = _Primary(2), _Secondary([])
    primary.state.update({key: True for key in keys})
    manager = _manager(primary, tier)
    context = ReqContext("feedback-position")
    positions = {key: 7 for key in keys}
    sources = {key: {"source": "cpu_primary"} for key in keys}
    observed = []
    manager._coordinator.regret2_engine = SimpleNamespace(
        cost_feedback_enabled=True
    )
    manager._coordinator.observe_external_load_feedback = (
        lambda loaded, request_id, source_by_key, logical_position_by_key: (
            observed.append(
                (
                    tuple(loaded),
                    request_id,
                    source_by_key,
                    logical_position_by_key,
                )
            )
        )
    )
    manager._external_gpu_load_attributions[context.req_id] = (
        _ExternalGpuLoadAttribution(
            sources,
            positions,
            position_basis,
            True,
        )
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )

    manager.complete_load(keys, context)

    assert len(observed) == 1
    loaded, request_id, source_by_key, logical_position_by_key = observed[0]
    assert loaded == tuple(keys)
    assert request_id == context.req_id
    assert source_by_key is sources
    assert logical_position_by_key is (
        positions if expected_positions == "authoritative" else None
    )


def test_completed_gpu_load_commits_only_full_ssd_groups_deep_to_shallow(
    monkeypatch,
):
    shallow = [_key(50, group) for group in (0, 1)]
    deep = [_key(51, group) for group in (0, 1)]
    cpu = [_key(52, group) for group in (0, 1)]
    incomplete = [_key(53, 0)]
    keys = [
        deep[1],
        cpu[0],
        shallow[1],
        incomplete[0],
        deep[0],
        cpu[1],
        shallow[0],
    ]
    primary, tier = _Primary(len(keys)), _Secondary([*deep, *incomplete])
    manager = _manager(primary, tier)
    context = ReqContext("recency-owner")
    positions = {
        **{key: 2 for key in shallow},
        **{key: 9 for key in deep},
        **{key: 7 for key in cpu},
        incomplete[0]: 5,
    }
    sources = {
        **{
            key: {
                "source": "ssd_promotion",
                "job_id": 10,
                "flight_generation": 1,
            }
            for key in shallow
        },
        **{
            key: {
                "source": "ssd_promotion",
                "job_id": 11,
                "flight_generation": 2,
            }
            for key in deep
        },
        **{key: {"source": "cpu_primary"} for key in cpu},
        incomplete[0]: {
            "source": "ssd_promotion",
            "job_id": 12,
            "flight_generation": 3,
        },
    }
    manager._external_gpu_load_attributions[context.req_id] = (
        _ExternalGpuLoadAttribution(
            sources, positions, "promotion_plan_prefix", True
        )
    )
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        lambda *_args: None,
    )

    manager.complete_load(keys, context)

    assert tier.touch_calls == [
        ([deep[0], deep[1]], context.req_id)
    ]
    event = next(
        fields
        for name, fields in manager._saver_metrics.events
        if name == "ssd_recency_committed"
    )
    assert event == {
        "success": True,
        "request_id": context.req_id,
        "blocks": 2,
        "logical_blocks": 1,
    }


def test_failed_gpu_load_does_not_commit_ssd_recency(monkeypatch):
    keys = [_key(54, group) for group in (0, 1)]
    primary, tier = _Primary(2), _Secondary(keys)
    manager = _manager(primary, tier)
    context = ReqContext("failed-recency")
    manager._external_gpu_load_attributions[context.req_id] = (
        _ExternalGpuLoadAttribution(
            {
                key: {
                    "source": "ssd_promotion",
                    "job_id": 13,
                    "flight_generation": 4,
                }
                for key in keys
            },
            {key: 3 for key in keys},
            "promotion_plan_prefix",
            True,
        )
    )

    def fail_complete(*_args):
        raise RuntimeError("GPU load failed")

    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "complete_load",
        fail_complete,
    )

    with pytest.raises(RuntimeError, match="GPU load failed"):
        manager.complete_load(keys, context)

    assert tier.touch_calls == []


@pytest.mark.parametrize(
    ("verified", "expected_basis", "expected_position"),
    [
        (False, "promotion_plan_prefix", 6),
        (True, "verified_lookup_prefix", 9),
    ],
)
def test_promotion_subset_keeps_authoritative_position(
    monkeypatch, verified, expected_basis, expected_position
):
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
    if verified:
        manager._external_lookup_batch_positions[context.req_id] = {
            key: expected_position for key in ssd_keys
        }
        manager._external_lookup_initial_prefills[context.req_id] = True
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
    assert event["position_basis"] == expected_basis
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        expected_position,
        expected_position,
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

    manager.set_external_lookup_position_base(
        context.req_id, 8, initial_prefill=True
    )
    scan = manager._scan_for(context)
    for key in scan_keys:
        manager._append_scan_key(scan, key)
    manager.set_external_lookup_position_base(
        context.req_id, 9, initial_prefill=False
    )
    assert manager._coordinator.initial_gpu_prefix_blocks == {
        context.req_id: 8
    }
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
    assert event["prefill_scope"] == "initial"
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


def test_lookup_base_positions_initial_external_batch(monkeypatch):
    load_keys = [_key(45, group) for group in (0, 1)]
    primary, tier = _Primary(2), _Secondary([])
    primary.state.update({key: True for key in load_keys})
    manager = _manager(primary, tier)
    context = ReqContext("lookup-base")
    manager.set_external_lookup_position_base(
        context.req_id, 7, initial_prefill=True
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
    assert event["position_basis"] == "lookup_prefix_base"
    assert event["prefill_scope"] == "initial"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        7,
        7,
    ]
    signature = _completed_external_loads([event])[
        "completed_request_signatures"
    ][0]
    assert signature["position_scope"] == "full_prefix"


def test_verified_lookup_positions_override_promotion_scan_order(monkeypatch):
    first = [_key(47, group) for group in (0, 1)]
    second = [_key(48, group) for group in (0, 1)]
    load_keys = [*first, *second]
    primary, tier = _Primary(4), _Secondary([])
    primary.state.update({key: True for key in load_keys})
    manager = _manager(primary, tier)
    manager._coordinator.prefix_closure_enabled = True
    context = ReqContext("verified-lookup")

    manager.set_external_lookup_position_base(
        context.req_id, 11, initial_prefill=True
    )
    for relative_position, keys in enumerate((first, second)):
        for key in keys:
            manager.set_external_lookup_position(
                context.req_id, key, relative_position
            )
            assert manager.lookup(key, context) is True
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
    assert event["position_basis"] == "verified_lookup_prefix"
    assert event["prefill_scope"] == "initial"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        11,
        11,
        12,
        12,
    ]
    signature = _completed_external_loads([event])[
        "completed_request_signatures"
    ][0]
    assert signature["position_scope"] == "full_prefix"


def test_conflicting_verified_lookup_positions_fail_closed(monkeypatch):
    load_keys = [_key(49, group) for group in (0, 1)]
    primary, tier = _Primary(2), _Secondary([])
    primary.state.update({key: True for key in load_keys})
    manager = _manager(primary, tier)
    manager._coordinator.prefix_closure_enabled = True
    context = ReqContext("verified-conflict")

    manager.set_external_lookup_position_base(
        context.req_id, 0, initial_prefill=True
    )
    for relative_position in (0, 1):
        for key in load_keys:
            manager.set_external_lookup_position(
                context.req_id, key, relative_position
            )
            assert manager.lookup(key, context) is True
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


def test_verified_lookup_positions_preserve_reverse_scan(monkeypatch):
    load_keys = [_key(50), _key(51)]
    primary, tier = _Primary(2), _Secondary([])
    primary.state.update({key: True for key in load_keys})
    manager = _manager(primary, tier)
    manager._coordinator.prefix_closure_enabled = True
    manager._coordinator.expected_kv_groups = 1
    context = ReqContext("verified-reverse")

    manager.set_external_lookup_position_base(
        context.req_id, 7, initial_prefill=False
    )
    for key, relative_position in zip(load_keys, (1, 0)):
        manager.set_external_lookup_position(
            context.req_id, key, relative_position
        )
        assert manager.lookup(key, context) is True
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
    assert event["position_basis"] == "verified_lookup_prefix"
    assert event["prefill_scope"] == "post_preemption"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        8,
        7,
    ]


def test_verified_lookup_positions_rebuild_after_async_retry(monkeypatch):
    load_keys = [_key(52, group) for group in (0, 1)]
    primary, tier = _Primary(2), _Secondary(load_keys)
    manager = _manager(primary, tier)
    manager._coordinator.prefix_closure_enabled = True
    context = ReqContext("verified-retry")

    manager.set_external_lookup_position_base(
        context.req_id, 4, initial_prefill=True
    )
    for key in load_keys:
        manager.set_external_lookup_position(context.req_id, key, 0)
        assert manager.lookup(key, context) is None
    manager._finalize_promotion_scans()
    tier.finish(True)
    manager._process_finished_jobs()

    manager.set_external_lookup_position_base(
        context.req_id, 4, initial_prefill=True
    )
    for key in load_keys:
        manager.set_external_lookup_position(context.req_id, key, 0)
        assert manager.lookup(key, context) is True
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
    assert event["position_basis"] == "verified_lookup_prefix"
    assert event["prefill_scope"] == "initial"
    assert [row["logical_position"] for row in event["key_position_pairs"]] == [
        4,
        4,
    ]


def test_direct_ready_positions_clear_on_terminal_and_shutdown(monkeypatch):
    primary, tier = _Primary(2), _Secondary([])
    manager = _manager(primary, tier)
    manager._promotion_scans["terminal"] = _scan("terminal", [_key(44)])
    manager._external_lookup_position_bases["terminal"] = 2
    manager._external_lookup_initial_prefills["terminal"] = True
    manager._external_lookup_batch_positions["terminal"] = {_key(44): 2}
    manager._direct_ready_prefix_positions["terminal"] = ({_key(45): 0}, True)
    monkeypatch.setattr(
        offloading_manager.TieringOffloadingManager,
        "on_request_finished",
        lambda *_args: None,
    )

    manager.on_request_finished(ReqContext("terminal"))
    assert manager._promotion_scans == {}
    assert manager._external_lookup_position_bases == {}
    assert manager._external_lookup_initial_prefills == {}
    assert manager._external_lookup_batch_positions == {}
    assert manager._direct_ready_prefix_positions == {}

    manager._promotion_scans["shutdown"] = _scan("shutdown", [_key(45)])
    manager._external_lookup_position_bases["shutdown"] = 3
    manager._external_lookup_initial_prefills["shutdown"] = False
    manager._external_lookup_batch_positions["shutdown"] = {_key(45): 3}
    manager._direct_ready_prefix_positions["shutdown"] = ({_key(46): 0}, False)
    manager.shutdown()
    assert manager._promotion_scans == {}
    assert manager._external_lookup_position_bases == {}
    assert manager._external_lookup_initial_prefills == {}
    assert manager._external_lookup_batch_positions == {}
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
