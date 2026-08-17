"""Production bridge tests for optional prefix-closure diagnostics."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

import pytest
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus

import src.integration.vllm.offloading.policy as offloading_policy
from src.integration.vllm.offloading.manager import (
    SAVERTieringOffloadingManager,
)
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.integration.vllm.offloading.prefix_closure_adapter import (
    PrefixClosureAdapter,
)


def _key(seed: int, group: int = 0) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def _adapter(
    metrics: _Metrics | None = None,
    *,
    groups: int = 1,
) -> PrefixClosureAdapter:
    return PrefixClosureAdapter(
        block_tokens=16,
        logical_group_bytes=4096,
        expected_group_count=groups,
        metrics=metrics,
    )


def _coordinator(
    metrics: _Metrics | None = None,
    *,
    groups: int = 1,
    policy_mode: str = "chain",
    diagnostic: bool = True,
) -> SAVERPolicyCoordinator:
    return SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=groups,
        policy_mode=policy_mode,
        metrics=metrics,
        prefix_closure_mode="online" if diagnostic else "off",
        logical_group_bytes=4096 if diagnostic else None,
    )


def _tier_state(
    coordinator: SAVERPolicyCoordinator,
    tier: str,
    key: bytes,
) -> str:
    adapter = coordinator._prefix_closure
    assert adapter is not None
    return adapter._tier_states[(tier, coordinator.content_id(key))].state


def _stable_state(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, Enum):
        return (type(value).__qualname__, value.name)
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple(
                (field.name, _stable_state(getattr(value, field.name)))
                for field in fields(value)
            ),
        )
    if isinstance(value, dict):
        items = [(_stable_state(key), _stable_state(item)) for key, item in value.items()]
        return tuple(sorted(items, key=repr))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_stable_state(item) for item in value), key=repr))
    if isinstance(value, (list, tuple)):
        return tuple(_stable_state(item) for item in value)
    if hasattr(value, "__dict__"):
        return (
            type(value).__qualname__,
            _stable_state(vars(value)),
        )
    return (type(value).__qualname__, repr(value))


def _non_adapter_state(coordinator: SAVERPolicyCoordinator) -> Any:
    adapter_fields = {
        "metrics",
        "prefix_closure_mode",
        "prefix_closure_enabled",
        "logical_group_bytes",
        "_prefix_closure",
        "prefix_closure_index",
    }
    return _stable_state(
        {
            key: value
            for key, value in vars(coordinator).items()
            if key not in adapter_fields
        }
    )


def _run_production_gpu_access(
    coordinator: SAVERPolicyCoordinator,
    request_id: str,
    candidates: tuple[tuple[int, bytes], ...],
    *,
    recomputed: bool,
) -> None:
    if coordinator.access_tracking_enabled:
        if recomputed:
            coordinator.stage_new_blocks(request_id, candidates)
        else:
            coordinator.stage_hits(request_id, candidates)
    if coordinator.prefix_closure_tracking_enabled:
        coordinator.observe_prefix_closure_access(request_id, candidates)
    if coordinator.access_tracking_enabled:
        coordinator.complete_access(request_id, len(candidates))
    if coordinator.prefix_closure_tracking_enabled:
        coordinator.complete_prefix_closure_access(
            request_id,
            len(candidates),
        )


def test_only_clean_dense_complete_requests_commit() -> None:
    metrics = _Metrics()
    adapter = _adapter(metrics)
    first, second = _key(1), _key(2)

    adapter.observe_positions(
        "clean",
        ((0, first), (1, second)),
        source="gpu_hook",
    )
    adapter.finish_request("clean", commit_allowed=True)
    assert adapter.index.chain_count == 1

    adapter.observe_positions(
        "aborted",
        ((0, _key(3)),),
        source="gpu_hook",
    )
    adapter.finish_request("aborted", commit_allowed=False)
    adapter.observe_positions(
        "gap",
        ((0, _key(4)), (2, _key(5))),
        source="external_lookup",
    )
    adapter.finish_request("gap", commit_allowed=True)

    assert adapter.index.chain_count == 1
    summary = adapter.telemetry_summary()
    assert summary is not None
    assert summary["commits"] == 1
    assert summary["commit_failures"] == 2
    assert summary["commit_failure_reasons"] == {
        "aborted": 1,
        "position_gap": 1,
    }
    assert metrics.events == []


def test_complete_physical_group_is_required_before_commit() -> None:
    adapter = _adapter(groups=2)
    adapter.observe_positions(
        "partial",
        ((0, _key(10, 0)),),
        source="gpu_hook",
    )
    adapter.finish_request("partial", commit_allowed=True)
    assert adapter.index.chain_count == 0

    adapter.observe_positions(
        "complete",
        ((0, _key(11, 0)), (0, _key(11, 1))),
        source="gpu_hook",
    )
    adapter.finish_request("complete", commit_allowed=True)
    assert adapter.index.chain_count == 1


def test_external_positions_preserve_base_and_fail_closed_on_repeats_gaps() -> None:
    coordinator = _coordinator()
    manager = object.__new__(SAVERTieringOffloadingManager)
    manager._coordinator = coordinator
    manager._external_lookup_position_bases = {}
    manager._external_lookup_initial_prefills = {}
    manager._external_lookup_verified_positions = {}
    manager._external_lookup_batch_positions = {}

    prefix = (_key(20), _key(21))
    suffix = (_key(22), _key(23))
    coordinator.observe_prefix_closure_access(
        "nonzero", ((0, prefix[0]), (1, prefix[1]))
    )
    manager.set_external_lookup_position_base(
        "nonzero", 2, initial_prefill=True
    )
    for relative_position, key in enumerate(suffix):
        manager.set_external_lookup_position("nonzero", key, relative_position)
        position = manager._consume_external_lookup_position("nonzero", key)
        assert position == 2 + relative_position
        coordinator.observe_prefix_lookup(
            key,
            "nonzero",
            logical_position=position,
        )
        coordinator.observe_lookup(key, "nonzero")
    coordinator.finish_request("nonzero", commit_allowed=True)
    assert coordinator.prefix_closure_index is not None
    assert coordinator.prefix_closure_index.chain_count == 1

    repeated = _key(24)
    manager.set_external_lookup_position_base(
        "repeated", 0, initial_prefill=True
    )
    for relative_position in (0, 1):
        manager.set_external_lookup_position("repeated", repeated, relative_position)
        position = manager._consume_external_lookup_position("repeated", repeated)
        assert position == relative_position
        coordinator.observe_prefix_lookup(
            repeated,
            "repeated",
            logical_position=position,
        )
        coordinator.observe_lookup(repeated, "repeated")
    coordinator.finish_request("repeated", commit_allowed=True)

    manager.set_external_lookup_position_base("gap", 2, initial_prefill=True)
    manager.set_external_lookup_position("gap", _key(25), 1)
    gap_position = manager._consume_external_lookup_position("gap", _key(25))
    assert gap_position == 3
    coordinator.observe_prefix_lookup(
        _key(25),
        "gap",
        logical_position=gap_position,
    )
    coordinator.observe_lookup(_key(25), "gap")
    coordinator.finish_request("gap", commit_allowed=True)

    manager.set_external_lookup_position_base(
        "mismatch", 0, initial_prefill=True
    )
    manager.set_external_lookup_position("mismatch", _key(26), 0)
    assert manager._consume_external_lookup_position("mismatch", _key(27)) is None
    coordinator.finish_request("mismatch", commit_allowed=True)

    assert coordinator.prefix_closure_index.chain_count == 1


def test_cpu_store_failure_and_complete_group_readiness() -> None:
    coordinator = _coordinator(groups=2)
    group_zero, group_one = _key(30, 0), _key(30, 1)
    failed = BlockStatus(0)

    coordinator.track_cpu_block(group_zero, failed)
    coordinator.complete_cpu_store((group_zero,))
    assert _tier_state(coordinator, "cpu", group_zero) == "failed"

    failed.ref_cnt = 0
    coordinator.complete_cpu_store((group_zero,))
    assert _tier_state(coordinator, "cpu", group_zero) == "not_ready"

    ready = BlockStatus(1)
    ready.ref_cnt = 0
    coordinator.track_cpu_block(group_one, ready)
    coordinator.complete_cpu_store((group_one,))
    assert _tier_state(coordinator, "cpu", group_one) == "ready"


def test_ssd_pending_failure_cancel_ready_and_delete_transitions() -> None:
    coordinator = _coordinator()
    key = _key(40)

    coordinator.mark_ssd_pending(key)
    assert _tier_state(coordinator, "ssd", key) == "pending"
    coordinator.mark_ssd_result(key, success=False)
    assert _tier_state(coordinator, "ssd", key) == "failed"
    coordinator.mark_ssd_pending(key)
    coordinator.mark_ssd_cancelled(key)
    assert _tier_state(coordinator, "ssd", key) == "cancelled"
    coordinator.mark_ssd_pending(key)
    coordinator.mark_ssd_result(key, success=True)
    assert _tier_state(coordinator, "ssd", key) == "ready"
    coordinator.mark_ssd_absent(key)
    assert _tier_state(coordinator, "ssd", key) == "not_ready"


def test_gpu_insert_evict_and_reset_epochs_are_actual_transitions() -> None:
    coordinator = _coordinator()
    first, second = _key(50), _key(51)

    coordinator.observe_prefix_closure_access(
        "gpu-insert", ((0, first), (1, second))
    )
    adapter = coordinator._prefix_closure
    assert adapter is not None
    assert ("gpu", coordinator.content_id(first)) not in adapter._tier_states
    coordinator.complete_prefix_closure_access("gpu-insert", 2)
    assert _tier_state(coordinator, "gpu", first) == "ready"
    assert _tier_state(coordinator, "gpu", second) == "ready"

    coordinator.evict_gpu_apc(second)
    assert _tier_state(coordinator, "gpu", second) == "not_ready"

    coordinator.begin_gpu_apc_reset()
    snapshot = coordinator.prefix_closure_index.state_summary()
    assert snapshot["tiers"]["gpu"]["known"] is False
    coordinator.complete_gpu_apc_reset()
    snapshot = coordinator.prefix_closure_index.state_summary()
    assert snapshot["tiers"]["gpu"]["known"] is True


def test_candidate_shadow_is_censored_for_multi_group_and_unbounded_batch() -> None:
    metrics = _Metrics()
    adapter = _adapter(metrics, groups=2)
    candidates = tuple(
        (index, 100 + index, _key(index + 60, index % 2)) for index in range(4)
    )

    adapter.record_gpu_decision("multi", candidates, ())
    adapter.censor_gpu_candidates(
        "oversized",
        candidate_count=65,
        reason="candidate_window_exceeded",
    )

    summary = adapter.telemetry_summary()
    assert summary is not None
    assert summary["candidate_records"] == 4
    assert summary["available_candidate_records"] == 0
    assert summary["censored_candidate_records"] == 4
    assert summary["censored_batch_blocks"] == 69
    assert summary["censor_reasons"] == {
        "unsupported_group_geometry": 5,
        "candidate_window_exceeded": 1,
    }
    assert summary["successor_distributions"]["successor_groups"][
        "count"
    ] == 0
    assert metrics.events == []


@pytest.mark.parametrize("policy_mode", ("lru", "chain", "regret2"))
def test_external_prefix_position_observation_is_adapter_only(
    policy_mode: str,
) -> None:
    off = _coordinator(policy_mode=policy_mode, diagnostic=False)
    shadow = _coordinator(policy_mode=policy_mode, diagnostic=True)
    key = _key(79)

    shadow.observe_prefix_lookup(key, "external", logical_position=7)
    assert _non_adapter_state(off) == _non_adapter_state(shadow)

    off.observe_lookup(key, "external")
    shadow.observe_lookup(key, "external")
    assert _non_adapter_state(off) == _non_adapter_state(shadow)


@pytest.mark.parametrize("policy_mode", ("lru", "chain", "regret2"))
def test_production_hook_shadow_is_live_state_and_action_equivalent(
    policy_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        offloading_policy.time,
        "perf_counter_ns",
        lambda: 1_000_000,
    )
    metrics = _Metrics()
    off = _coordinator(policy_mode=policy_mode, diagnostic=False)
    shadow = _coordinator(metrics, policy_mode=policy_mode, diagnostic=True)
    rows = tuple((index, 200 + index, _key(index + 80)) for index in range(3))
    staged = tuple((index, key) for index, (_h, _b, key) in enumerate(rows))
    for coordinator in (off, shadow):
        _run_production_gpu_access(
            coordinator,
            "seed",
            staged,
            recomputed=True,
        )

    admissions = tuple(
        coordinator.admit("decision", staged)
        for coordinator in (off, shadow)
    )
    assert admissions[0] == admissions[1]
    for coordinator in (off, shadow):
        coordinator.close_admission(
            "decision",
            tuple(key for _position, key in staged),
            (),
        )
        coordinator.update_cpu_pressure(1.0)

    actions = tuple(
        coordinator.decide_store_prefix(
            (key for _position, key in staged),
            req_id="decision",
        )
        for coordinator in (off, shadow)
    )
    assert actions[0] == actions[1]

    off_action = off.prepare_native_victims("decision", rows, (0, 1))
    shadow_action = shadow.prepare_native_victims("decision", rows, (0, 1))
    assert off_action == shadow_action

    selected = rows[:2]
    applied = rows[:1]
    off.close_native_victims("decision", off_action[0], selected, applied)
    shadow.close_native_victims("decision", shadow_action[0], selected, applied)
    assert off.placement_takeover_active(req_id="decision") == (
        shadow.placement_takeover_active(req_id="decision")
    )
    off.finish_request("seed", commit_allowed=True)
    shadow.finish_request("seed", commit_allowed=True)
    assert _non_adapter_state(off) == _non_adapter_state(shadow)

    summary = shadow.native_run_telemetry_summary()[
        "prefix_closure_shadow"
    ]
    assert summary is not None
    assert summary["actions"] == 1
    assert summary["selected_applied_mismatches"] == 1
    assert not any(
        event.startswith("prefix_closure_")
        for event, _fields in metrics.events
    )
    assert off._prefix_closure is None


def test_request_metadata_overflow_is_request_local() -> None:
    metrics = _Metrics()
    adapter = _adapter(metrics)
    adapter.index.membership_capacity = 2
    anchor = _key(110)

    adapter.observe_gpu_access("baseline", ((0, anchor),))
    adapter.complete_gpu_access("baseline", 1)
    adapter.finish_request("baseline", commit_allowed=True)
    adapter.record_gpu_decision("before", ((0, 1, anchor),), ())
    before = adapter.telemetry_summary()
    assert before is not None
    assert before["available_candidate_records"] == 1
    anchor_content = adapter.content_id(anchor)
    assert adapter.index.closure_externality(anchor_content, "gpu").available is True

    overflow = tuple((position, _key(111 + position)) for position in range(3))
    adapter.observe_positions("overflow", overflow, source="gpu_hook")
    adapter.finish_request("overflow", commit_allowed=True)
    assert "overflow" not in adapter._requests
    assert adapter._request_metadata_count == 0

    adapter.record_gpu_decision("after-release", ((0, 2, anchor),), ())
    after_release = adapter.telemetry_summary()
    assert after_release is not None
    assert after_release["candidate_records"] == 2
    assert after_release["available_candidate_records"] == 2
    assert after_release["censored_candidate_records"] == 0
    assert after_release["censor_reasons"][
        "request_metadata_capacity"
    ] >= 1
    assert adapter.index.closure_externality(anchor_content, "gpu").available is True

    adapter.reset()
    assert adapter.index.closure_externality(anchor_content, "gpu").available is False
    adapter.observe_gpu_access("repopulate", ((0, anchor),))
    adapter.complete_gpu_access("repopulate", 1)
    adapter.finish_request("repopulate", commit_allowed=True)
    adapter.record_gpu_decision("after-reset", ((0, 3, anchor),), ())
    after_reset = adapter.telemetry_summary()
    assert after_reset is not None
    assert after_reset["candidate_records"] == 3
    assert after_reset["available_candidate_records"] == 3
    assert adapter.index.closure_externality(anchor_content, "gpu").available is True
    assert metrics.events == []


def test_policy_reset_has_only_adapter_owned_prefix_state() -> None:
    coordinator = _coordinator()
    adapter = coordinator._prefix_closure
    assert adapter is not None
    adapter.observe_positions("reset", ((0, _key(100)),), source="gpu_hook")
    adapter.finish_request("reset", commit_allowed=True)
    assert adapter.index.chain_count == 1

    coordinator.reset()

    assert adapter.index.chain_count == 0
    assert not hasattr(coordinator, "_prefix_requests")
    assert not hasattr(coordinator, "_prefix_tier_states")
