from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from src.integration.vllm.offloading.policy import (
    SAVERPolicyCoordinator,
    Tier,
)
from src.runtime.native_runner import (
    build_run_contract,
    build_server_command,
    parse_args,
)


def _native_args(tmp_path, *extra: str):
    args = parse_args(
        [
            "--model-path",
            "model",
            "--trace",
            "requests.jsonl",
            "--output-dir",
            str(tmp_path),
            "--policy",
            "regret2",
            *extra,
        ]
    )
    args.ssd_root = tmp_path / "ssd"
    return args


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def record(self, event: str, **fields: Any) -> None:
        self.events.append((event, fields))

    def named(self, event: str) -> list[dict[str, Any]]:
        return [fields for name, fields in self.events if name == event]


def _key(content: int, group: int = 0) -> bytes:
    return bytes([content]) * 16 + group.to_bytes(4, "big")


def _seed_indexed_candidates(
    coordinator: SAVERPolicyCoordinator,
) -> tuple[bytes, bytes, bytes]:
    first, recovery, value = _key(1), _key(2), _key(3)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator.set_gpu_residency_probe(lambda key: key == recovery)
    for token_start, key in enumerate((first, recovery, value)):
        state = coordinator._state(key)
        state.token_start = token_start * 16
        coordinator.mark_cpu_resident(key, True)
    return first, recovery, value


@pytest.mark.parametrize(
    ("cli", "mode"),
    [
        ((), "off"),
        (("--expected-recovery-shadow",), "shadow"),
        (("--expected-recovery-mode", "shadow"), "shadow"),
        (("--expected-recovery-mode", "plan_only"), "plan_only"),
        (("--expected-recovery-mode", "online"), "online"),
    ],
)
def test_native_expected_recovery_mode_is_explicit_and_default_off(
    tmp_path, cli, mode
) -> None:
    args = _native_args(tmp_path, *cli)
    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="mode"
    )
    config = json.loads(
        command[command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]

    assert args.expected_recovery_mode == mode
    assert config["expected_recovery_mode"] == mode
    assert config["expected_recovery_shadow"] is (mode == "shadow")


def test_native_rejects_shadow_alias_mode_conflict(tmp_path) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-shadow",
            "--expected-recovery-mode",
            "online",
        )


def test_run_contract_distinguishes_expected_recovery_modes(tmp_path) -> None:
    manifest = {
        "point_id": "contract",
        "arrival_process": {"request_rate": 3.0},
    }
    off = _native_args(tmp_path / "off")
    online = _native_args(
        tmp_path / "online", "--expected-recovery-mode", "online"
    )

    off_contract = build_run_contract(
        off, tmp_path / "trace.jsonl", tmp_path / "manifest.json", manifest
    )
    online_contract = build_run_contract(
        online,
        tmp_path / "trace.jsonl",
        tmp_path / "manifest.json",
        manifest,
    )

    assert off_contract["expected_recovery_mode"] == "off"
    assert online_contract["expected_recovery_mode"] == "online"
    assert off_contract != online_contract


@pytest.mark.parametrize("mode", ("plan_only", "online"))
def test_expected_recovery_active_modes_require_regret2_v2(mode: str) -> None:
    with pytest.raises(ValueError, match="requires regret2 v2"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="lru",
            expected_recovery_mode=mode,
        )
    with pytest.raises(ValueError, match="requires regret2 v2"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            regret2_selection_semantics="legacy_only",
            expected_recovery_mode=mode,
        )


def test_tracking_modes_do_not_enable_shadow_events() -> None:
    off = SAVERPolicyCoordinator(block_tokens=16, policy_mode="regret2")
    plan_only = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="plan_only",
    )
    online = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )

    assert off.expected_recovery_tracking_enabled is False
    assert plan_only.expected_recovery_tracking_enabled is True
    assert online.expected_recovery_tracking_enabled is True
    assert plan_only.expected_recovery_shadow is False
    assert online.expected_recovery_shadow is False


def test_online_constructs_three_expert_engine_but_plan_only_does_not() -> None:
    plan_only = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="plan_only",
    )
    online = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )

    assert plan_only.regret2_engine is not None
    assert online.regret2_engine is not None
    assert plan_only.regret2_engine.state_summary()["online_roster"] == (
        "lru",
        "reuse_prefix",
    )
    assert online.regret2_engine.state_summary()["online_roster"] == (
        "lru",
        "reuse_prefix",
        "expected_recovery_cost",
    )
    online.reset()
    assert online.regret2_engine.state_summary()["online_roster"][-1] == (
        "expected_recovery_cost"
    )


def test_plan_only_preserves_two_expert_action_and_engine_state() -> None:
    disabled = SAVERPolicyCoordinator(block_tokens=16, policy_mode="regret2")
    metrics = _Metrics()
    plan_only = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="plan_only",
        metrics=metrics,
    )
    _seed_indexed_candidates(disabled)
    _seed_indexed_candidates(plan_only)

    disabled_result = disabled.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="same",
        legal=lambda _candidate: True,
    )
    plan_only_result = plan_only.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="same",
        legal=lambda _candidate: True,
    )

    assert disabled_result == plan_only_result
    assert disabled.regret2_engine is not None
    assert plan_only.regret2_engine is not None
    assert disabled.regret2_engine.state_summary() == (
        plan_only.regret2_engine.state_summary()
    )
    assert plan_only._expected_recovery_plan_stats[(
        "cpu",
        "cpu_indexed",
    )] == {"plans": 1, "available": 1, "differs_from_lru": 1}
    assert metrics.named("expected_recovery_plan_status") == []


def test_online_indexed_path_can_select_expected_recovery_expert() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    _first, recovery, _value = _seed_indexed_candidates(coordinator)
    assert coordinator.regret2_engine is not None
    coordinator.regret2_engine._tiers["cpu"].scores[:] = [0.0, 0.0, 10.0]

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="online-indexed",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert result[0] == (recovery,)
    assert result[1] is not None
    selected = metrics.named("regret2_plan_selected")[-1]
    assert selected["expert"] == "expected_recovery_cost"
    assert coordinator._expected_recovery_plan_stats[(
        "cpu",
        "cpu_indexed",
    )]["differs_from_lru"] == 1


def test_missing_recovery_cost_fails_closed_to_two_experts() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    keys = (_key(10), _key(11))
    for key in keys:
        coordinator.mark_cpu_resident(key, True)
        coordinator.mark_ssd_result(key, success=True)

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.SSD,
        request_id="missing-cost",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert coordinator._expected_recovery_plan_stats[(
        "ssd",
        "ssd_indexed",
    )]["available"] == 0
    summary = coordinator.regret2_engine.state_summary()
    assert summary["tiers"]["ssd"]["selections_by_expert"][
        "expected_recovery_cost"
    ] == 0


def test_online_gpu_plan_preserves_last_copy_partition_quota() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    copied = (_key(20), _key(21))
    unique = (_key(22), _key(23))
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    for key in copied:
        coordinator.mark_cpu_resident(key, True)
    for token_start, key in enumerate((*copied, *unique)):
        coordinator._state(key).token_start = token_start * 16
    assert coordinator.regret2_engine is not None
    coordinator.regret2_engine._tiers["gpu"].scores[:] = [0.0, 0.0, 10.0]

    result = coordinator.select_regret2_eviction(
        (*copied, *unique),
        3,
        tier=Tier.GPU,
        request_id="gpu-partition",
        preserve_last_copy=True,
    )

    assert result is not None
    assert set(result[0]) == {*copied, unique[0]}
    assert sum(key in copied for key in result[0]) == 2
    assert sum(key in unique for key in result[0]) == 1


def test_online_discard_closes_unapplied_selection_token() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    first, recovery, _value = _seed_indexed_candidates(coordinator)
    assert coordinator.regret2_engine is not None
    coordinator.regret2_engine._tiers["cpu"].scores[:] = [0.0, 0.0, 10.0]
    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="discard",
        legal=lambda _candidate: True,
    )
    assert result is not None and result[1] is not None

    assert not coordinator.close_regret2_eviction(
        result[1], result[0], (first,)
    )
    assert result[0] == (recovery,)
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0


def test_active_resident_index_updates_share_one_lock() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="plan_only",
    )
    lock = coordinator._expected_recovery_lock
    assert lock is not None
    entered = threading.Event()
    finished = threading.Event()

    def publish() -> None:
        entered.set()
        coordinator.mark_cpu_resident(_key(30), True)
        finished.set()

    with lock:
        worker = threading.Thread(target=publish)
        worker.start()
        assert entered.wait(timeout=1.0)
        assert not finished.wait(timeout=0.05)
    worker.join(timeout=1.0)

    assert finished.is_set()
    assert coordinator.resident_candidates.state_summary()["tiers"]["cpu"][
        "complete_groups"
    ] == 1


def test_reset_clears_all_recovery_cost_ewmas() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    coordinator._cpu_load_cost_us = 1.0
    coordinator._ssd_load_cost_us = 2.0
    coordinator._ssd_store_cost_us = 3.0
    coordinator._recompute_cost_us = 4.0

    coordinator.reset()

    assert coordinator._cpu_load_cost_us is None
    assert coordinator._ssd_load_cost_us is None
    assert coordinator._ssd_store_cost_us is None
    assert coordinator._recompute_cost_us is None
