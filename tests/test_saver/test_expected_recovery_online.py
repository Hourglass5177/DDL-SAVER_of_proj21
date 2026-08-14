from __future__ import annotations

import json
import math
import threading
from itertools import combinations
from types import SimpleNamespace
from typing import Any

import pytest

from src.integration.vllm.offloading.policy import (
    SAVERPolicyCoordinator,
    Tier,
    _gate_expected_recovery_direct_pareto,
)
from src.runtime.native_runner import (
    build_run_contract,
    build_server_command,
    parse_args,
)
from src.saver.engine.expected_recovery import ExpectedRecoveryPlanner
from src.saver.engine.resident_index import (
    ResidentCandidate,
    ResidentCandidatePlan,
    ResidentRecoveryMetadata,
    ResidentValue,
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
    tier: Tier = Tier.CPU,
) -> tuple[bytes, bytes, bytes]:
    first, recovery, value = _key(1), _key(2), _key(3)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator.set_gpu_residency_probe(lambda key: key == recovery)
    for token_start, key in enumerate((first, recovery, value)):
        state = coordinator._state(key)
        state.token_start = token_start * 16
        if tier == Tier.CPU:
            coordinator.mark_cpu_resident(key, True)
        else:
            coordinator.mark_ssd_result(key, success=True)
    return first, recovery, value


def _set_indexed_recovery(
    coordinator: SAVERPolicyCoordinator,
    tier: Tier,
    key: bytes,
    *,
    reuse: int,
    seen: int,
    last_serial: int,
    cost: float | None,
) -> None:
    coordinator.resident_candidates.update_recovery_metadata(
        tier.name.lower(),
        coordinator.content_id(key),
        ResidentRecoveryMetadata(
            reuse,
            seen,
            last_serial,
            "recompute",
            cost,
        ),
    )


def _pareto_plan(
    expert: str,
    content: int,
    *,
    reuse: int,
    seen: int,
    last_serial: int,
    cost: float | None,
    include_metadata: bool = True,
) -> ResidentCandidatePlan:
    key = _key(content)
    recovery = (
        ResidentRecoveryMetadata(
            reuse,
            seen,
            last_serial,
            "recompute",
            cost,
        )
        if include_metadata
        else None
    )
    return ResidentCandidatePlan(
        expert,
        (
            ResidentCandidate(
                tier="cpu",
                logical_content_id=key,
                physical_keys=(key,),
                release_units=1,
                lru_event=content,
                value=ResidentValue(),
                event_sequence=content,
                residency_epoch=content,
                recovery=recovery,
            ),
        ),
    )


def _offloading_spec(monkeypatch, extra_config: dict[str, Any]):
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    from src.integration.vllm.offloading.spec import SAVEROffloadingSpec

    def initialize_base(self, _vllm_config, _kv_cache_config) -> None:
        self.extra_config = extra_config
        self.num_blocks = 1
        self.kv_bytes_per_offloaded_block = 1
        self.hash_block_size = 16
        self.eviction_policy = "lru"

    monkeypatch.setattr(CPUOffloadingSpec, "__init__", initialize_base)
    return SAVEROffloadingSpec(SimpleNamespace(), SimpleNamespace())


@pytest.mark.parametrize(
    ("cli", "mode"),
    [
        ((), "off"),
        (("--expected-recovery-shadow",), "shadow"),
        (("--expected-recovery-mode", "shadow"), "shadow"),
        (("--expected-recovery-mode", "plan_only"), "plan_only"),
        (("--expected-recovery-mode", "online"), "online"),
        (("--expected-recovery-mode", "direct"), "direct"),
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
    assert args.expected_recovery_direct_tiers == []
    assert config["expected_recovery_direct_tiers"] == []
    assert args.expected_recovery_direct_pareto is False
    assert config["expected_recovery_direct_pareto"] is False
    assert args.expected_recovery_online_planner == "exact"
    assert config["expected_recovery_online_planner"] == "exact"
    assert config["expected_recovery_shadow"] is (mode == "shadow")


def test_native_direct_tiers_repeat_into_config_and_run_contract(tmp_path) -> None:
    args = _native_args(
        tmp_path,
        "--expected-recovery-mode",
        "direct",
        "--expected-recovery-direct-tier",
        "gpu",
        "--expected-recovery-direct-tier",
        "ssd",
    )
    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="tiers"
    )
    config = json.loads(
        command[command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    manifest = {
        "point_id": "direct-tiers",
        "arrival_process": {"request_rate": 3.0},
    }
    contract = build_run_contract(
        args,
        tmp_path / "trace.jsonl",
        tmp_path / "manifest.json",
        manifest,
    )

    assert args.expected_recovery_direct_tiers == ["gpu", "ssd"]
    assert config["expected_recovery_direct_tiers"] == ["gpu", "ssd"]
    assert contract["expected_recovery_direct_tiers"] == ["gpu", "ssd"]


def test_native_direct_pareto_repeats_into_config_and_run_contract(
    tmp_path,
) -> None:
    args = _native_args(
        tmp_path,
        "--expected-recovery-mode",
        "direct",
        "--expected-recovery-direct-tier",
        "cpu",
        "--expected-recovery-direct-pareto",
    )
    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="pareto"
    )
    config = json.loads(
        command[command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    contract = build_run_contract(
        args,
        tmp_path / "trace.jsonl",
        tmp_path / "manifest.json",
        {"arrival_process": {"request_rate": 3.0}},
    )

    assert config["expected_recovery_direct_pareto"] is True
    assert contract["expected_recovery_direct_pareto"] is True


def test_native_online_risk_budget_repeats_into_config_and_contract(
    tmp_path,
) -> None:
    args = _native_args(
        tmp_path,
        "--expected-recovery-mode",
        "online",
        "--expected-recovery-online-risk-budget",
        "0.05",
        "--expected-recovery-online-planner",
        "greedy",
    )
    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="risk-budget"
    )
    config = json.loads(
        command[command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    contract = build_run_contract(
        args,
        tmp_path / "trace.jsonl",
        tmp_path / "manifest.json",
        {"arrival_process": {"request_rate": 3.0}},
    )

    assert args.expected_recovery_online_risk_budget == pytest.approx(0.05)
    assert args.expected_recovery_online_planner == "greedy"
    assert config["expected_recovery_online_risk_budget"] == pytest.approx(0.05)
    assert config["expected_recovery_online_planner"] == "greedy"
    assert contract["expected_recovery_online_risk_budget"] == pytest.approx(0.05)
    assert contract["expected_recovery_online_planner"] == "greedy"


def test_native_third_expert_prior_repeats_into_spec_config_and_contract(
    tmp_path, monkeypatch
) -> None:
    default = _native_args(tmp_path)
    args = _native_args(
        tmp_path,
        "--expected-recovery-mode",
        "online",
        "--regret2-third-expert-prior",
        "4.5",
    )
    command = build_server_command(
        args, metrics_dir=tmp_path / "events", run_id="third-prior"
    )
    config = json.loads(
        command[command.index("--kv-transfer-config") + 1]
    )["kv_connector_extra_config"]
    contract = build_run_contract(
        args,
        tmp_path / "trace.jsonl",
        tmp_path / "manifest.json",
        {"arrival_process": {"request_rate": 3.0}},
    )
    spec = _offloading_spec(
        monkeypatch,
        {
            "policy_mode": "regret2",
            "expected_recovery_mode": "online",
            "regret2_third_expert_prior": 4.5,
        },
    )

    assert default.regret2_third_expert_prior == 0.0
    assert args.regret2_third_expert_prior == pytest.approx(4.5)
    assert config["regret2_third_expert_prior"] == pytest.approx(4.5)
    assert contract["regret2_third_expert_prior"] == pytest.approx(4.5)
    assert spec.regret2_third_expert_prior == pytest.approx(4.5)

    inactive = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        regret2_third_expert_prior=4.5,
    )
    online = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        regret2_third_expert_prior=4.5,
    )
    assert inactive.regret2_engine is not None
    assert online.regret2_engine is not None
    assert inactive.regret2_engine.state_summary()["tiers"]["gpu"][
        "weights"
    ] == (1.0, 1.0)
    assert online.regret2_engine.state_summary()["tiers"]["gpu"][
        "weights_by_expert"
    ]["expected_recovery_cost"] == pytest.approx(math.exp(-2.25))


@pytest.mark.parametrize("prior", ("-0.01", "8.01", "nan", "inf"))
def test_native_third_expert_prior_validates_range(
    tmp_path, prior: str
) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--regret2-third-expert-prior",
            prior,
        )


def test_spec_validates_third_expert_prior(monkeypatch) -> None:
    with pytest.raises(ValueError, match=r"must be in \[0, 8\]"):
        _offloading_spec(
            monkeypatch,
            {"regret2_third_expert_prior": 8.1},
        )
    with pytest.raises(TypeError, match="must be numeric"):
        _offloading_spec(
            monkeypatch,
            {"regret2_third_expert_prior": True},
        )


@pytest.mark.parametrize("epsilon", ("-0.01", "0.251", "nan", "inf"))
def test_native_online_risk_budget_validates_range(
    tmp_path, epsilon: str
) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            "online",
            "--expected-recovery-online-risk-budget",
            epsilon,
        )


@pytest.mark.parametrize("mode", ("off", "shadow", "plan_only", "direct"))
def test_native_online_risk_budget_requires_online_mode(
    tmp_path, mode: str
) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            mode,
            "--expected-recovery-online-risk-budget",
            "0.05",
        )


def test_native_greedy_online_planner_requires_positive_risk_budget(
    tmp_path,
) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            "online",
            "--expected-recovery-online-planner",
            "greedy",
        )


def test_native_direct_pareto_requires_direct_mode(tmp_path) -> None:
    with pytest.raises(SystemExit):
        _native_args(tmp_path, "--expected-recovery-direct-pareto")


def test_native_direct_pareto_rejects_explicit_gpu_tier(tmp_path) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            "direct",
            "--expected-recovery-direct-tier",
            "gpu",
            "--expected-recovery-direct-pareto",
        )


@pytest.mark.parametrize("mode", ("off", "shadow", "plan_only", "online"))
def test_native_direct_tier_requires_direct_mode(tmp_path, mode: str) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            mode,
            "--expected-recovery-direct-tier",
            "gpu",
        )


def test_native_direct_tier_rejects_unknown_tier(tmp_path) -> None:
    with pytest.raises(SystemExit):
        _native_args(
            tmp_path,
            "--expected-recovery-mode",
            "direct",
            "--expected-recovery-direct-tier",
            "remote",
        )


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


@pytest.mark.parametrize("mode", ("plan_only", "online", "direct"))
def test_expected_recovery_active_modes_require_regret2_v2(mode: str) -> None:
    with pytest.raises(ValueError, match="require regret2 v2"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="lru",
            expected_recovery_mode=mode,
        )
    with pytest.raises(ValueError, match="require regret2 v2"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            regret2_selection_semantics="legacy_only",
            expected_recovery_mode=mode,
        )


def test_policy_rejects_direct_tiers_outside_direct_mode() -> None:
    with pytest.raises(ValueError, match="requires expected_recovery_mode=direct"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            expected_recovery_mode="online",
            expected_recovery_direct_tiers=("gpu",),
        )

    with pytest.raises(ValueError, match="requires expected_recovery_mode=direct"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            expected_recovery_direct_pareto=True,
        )
    with pytest.raises(ValueError, match="explicit gpu direct tier"):
        SAVERPolicyCoordinator(
            block_tokens=16,
            policy_mode="regret2",
            expected_recovery_mode="direct",
            expected_recovery_direct_tiers=("gpu",),
            expected_recovery_direct_pareto=True,
        )


def test_spec_validates_and_normalizes_direct_tiers(monkeypatch) -> None:
    spec = _offloading_spec(
        monkeypatch,
        {
            "policy_mode": "regret2",
            "expected_recovery_mode": "direct",
            "expected_recovery_direct_tiers": ["GPU", "ssd"],
        },
    )

    assert spec.expected_recovery_direct_tiers == frozenset({"gpu", "ssd"})


def test_spec_rejects_direct_tiers_outside_direct_mode(monkeypatch) -> None:
    with pytest.raises(ValueError, match="requires expected_recovery_mode=direct"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "online",
                "expected_recovery_direct_tiers": ["gpu"],
            },
        )


def test_spec_validates_direct_pareto_scope(monkeypatch) -> None:
    spec = _offloading_spec(
        monkeypatch,
        {
            "policy_mode": "regret2",
            "expected_recovery_mode": "direct",
            "expected_recovery_direct_tiers": ["cpu", "ssd"],
            "expected_recovery_direct_pareto": True,
        },
    )
    assert spec.expected_recovery_direct_pareto is True

    with pytest.raises(ValueError, match="requires expected_recovery_mode=direct"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "online",
                "expected_recovery_direct_pareto": True,
            },
        )
    with pytest.raises(ValueError, match="explicit gpu direct tier"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "direct",
                "expected_recovery_direct_tiers": ["gpu"],
                "expected_recovery_direct_pareto": True,
            },
        )


def test_spec_validates_online_risk_budget(monkeypatch) -> None:
    spec = _offloading_spec(
        monkeypatch,
        {
            "policy_mode": "regret2",
            "expected_recovery_mode": "online",
            "expected_recovery_online_risk_budget": 0.1,
            "expected_recovery_online_planner": "GREEDY",
        },
    )
    assert spec.expected_recovery_online_risk_budget == pytest.approx(0.1)
    assert spec.expected_recovery_online_planner == "greedy"

    with pytest.raises(ValueError, match="requires expected_recovery_mode=online"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "off",
                "expected_recovery_online_risk_budget": 0.1,
            },
        )
    with pytest.raises(ValueError, match=r"must be in \[0, 0.25\]"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "online",
                "expected_recovery_online_risk_budget": 0.3,
            },
        )
    with pytest.raises(ValueError, match="requires a positive"):
        _offloading_spec(
            monkeypatch,
            {
                "policy_mode": "regret2",
                "expected_recovery_mode": "online",
                "expected_recovery_online_planner": "greedy",
            },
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
    direct = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
    )

    assert off.expected_recovery_tracking_enabled is False
    assert plan_only.expected_recovery_tracking_enabled is True
    assert online.expected_recovery_tracking_enabled is True
    assert direct.expected_recovery_tracking_enabled is True
    assert plan_only.expected_recovery_shadow is False
    assert online.expected_recovery_shadow is False
    assert direct.expected_recovery_shadow is False
    assert plan_only._expected_recovery_transaction_tracking is True
    assert online._expected_recovery_transaction_tracking is False
    assert direct._expected_recovery_transaction_tracking is True
    assert online._expected_recovery_lock is None


def test_online_mode_uses_fixed_three_expert_roster_only() -> None:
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
    assert online.regret2_engine.state_summary()["online_roster"] == (
        "lru",
        "reuse_prefix",
        "expected_recovery_cost",
    )


@pytest.mark.parametrize("mode", ("off", "shadow", "plan_only", "direct"))
def test_non_online_modes_keep_two_expert_roster(mode: str) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode=mode,
    )

    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["online_roster"] == (
        "lru",
        "reuse_prefix",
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
    )] == {
        "plans": 1,
        "available": 1,
        "same_as_lru": 0,
        "same_as_reuse": 0,
        "strict_new": 1,
        "selected_strict_new": 0,
    }
    assert metrics.named("expected_recovery_plan_status") == []


def test_online_equivalent_index_plan_uses_two_expert_subset() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    first, _recovery, _value = _seed_indexed_candidates(coordinator)
    assert coordinator.regret2_engine is not None

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="online-indexed",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert result[0] == (first,)
    assert result[1] is not None
    selected = metrics.named("regret2_plan_selected")[-1]
    assert selected["expert"] == "lru"
    stats = coordinator._expected_recovery_plan_stats[(
        "cpu",
        "cpu_indexed",
    )]
    assert stats["available"] == 1
    assert stats["same_as_lru"] == 1
    assert stats["strict_new"] == 0
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["recovery_participating"] is False
    assert coordinator.regret2_engine.state_summary()["tiers"]["cpu"][
        "selections"
    ] == (1, 0, 0)


def test_online_index_does_not_require_fallback_readiness() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    keys = (_key(10), _key(11), _key(12))
    for token_start, key in enumerate(keys):
        state = coordinator._state(key)
        state.token_start = token_start * 16
        state.last_access_step = (64, 0, 128)[token_start]
        coordinator.mark_cpu_resident(key, True)
        coordinator.mark_ssd_result(key, success=True)

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.SSD,
        request_id="missing-cost",
        legal=lambda _candidate: True,
    )

    assert result is not None
    stats = coordinator._expected_recovery_plan_stats[(
        "ssd",
        "ssd_indexed",
    )]
    assert stats["available"] == 1
    assert stats["strict_new"] == 1
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["recovery_participating"] is True
    assert opportunity["eligibility_reason"] == "eligible"
    summary = coordinator.regret2_engine.state_summary()
    assert summary["tiers"]["ssd"]["selections"] == (1, 0, 0)


def test_online_index_only_snapshots_fallbacks_for_selected_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    keys = tuple(_key(content) for content in range(20, 52))
    for ordinal, key in enumerate(keys):
        state = coordinator._state(key)
        state.token_start = ordinal * 16
        state.last_access_step = (
            0 if ordinal == 1 else 64 + ordinal
        )
        coordinator.mark_cpu_resident(key, True)

    probed: list[bytes] = []

    def fallback_snapshot(
        _tier: str, candidate_keys: tuple[bytes, ...], _request_id: str
    ) -> tuple[str, float]:
        probed.append(candidate_keys[0])
        return "recompute", 1.0

    monkeypatch.setattr(
        coordinator, "_fallback_snapshot", fallback_snapshot
    )

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="bounded-fallback-snapshots",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert set(probed) == {keys[0], keys[1], keys[-1]}
    assert len(probed) == 3


def test_online_indexed_third_expert_returns_closable_token() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    first, recovery, value = _key(53), _key(54), _key(55)
    coordinator._recompute_cost_us = 100.0
    for token_start, key in enumerate((first, recovery, value)):
        state = coordinator._state(key)
        state.token_start = token_start * 16
        state.last_access_step = (64, 0, 128)[token_start]
        coordinator.mark_cpu_resident(key, True)

    results = []
    for ordinal in range(3):
        result = coordinator.select_indexed_regret2_eviction(
            1,
            tier=Tier.CPU,
            request_id=f"online-indexed-{ordinal}",
            legal=lambda _candidate: True,
        )
        assert result is not None
        results.append(result)
        if ordinal < 2:
            assert coordinator.discard_regret2_selection(result[1])

    selected = results[-1]
    assert [result[0] for result in results] == [
        (first,),
        (value,),
        (recovery,),
    ]
    assert selected[1] is not None
    assert selected[2] == "regret2_indexed_expert"
    assert coordinator.close_regret2_eviction(
        selected[1], selected[0], selected[0]
    )
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["selected_direct"] is False
    assert opportunity["selected_recovery"] is True
    assert opportunity["recovery_participating"] is True


def test_direct_indexed_path_selects_recovery_without_learning_token() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        metrics=metrics,
    )
    _first, recovery, _value = _seed_indexed_candidates(coordinator)

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="direct-indexed",
        legal=lambda _candidate: True,
    )

    assert result == ((recovery,), None, "expected_recovery_direct")
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["arbitrations"] == 0
    assert metrics.named("regret2_plan_selected")[-1]["expert"] == (
        "expected_recovery_cost"
    )
    assert coordinator._expected_recovery_plan_stats[(
        "cpu",
        "cpu_indexed",
    )]["selected_strict_new"] == 1


def test_direct_pareto_selects_strict_new_dominating_plan() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_pareto=True,
    )
    coordinator._expected_recovery_clean_serial = 64
    lru = _pareto_plan(
        "lru", 101, reuse=3, seen=8, last_serial=64, cost=0.8
    )
    reuse = _pareto_plan(
        "reuse_prefix", 102, reuse=2, seen=8, last_serial=64, cost=0.8
    )
    recovery = _pareto_plan(
        "expected_recovery_cost",
        103,
        reuse=1,
        seen=8,
        last_serial=64,
        cost=0.5,
    )

    eligible, reason, scores = _gate_expected_recovery_direct_pareto(
        current_clean_serial=coordinator._expected_recovery_clean_serial,
        lru=lru,
        reuse=reuse,
        recovery=recovery,
        strict_new=True,
    )

    assert eligible is True
    assert reason == "eligible"
    assert scores["expected_recovery_cost"]["expected_reuse_risk"] < (
        scores["reuse_prefix"]["expected_reuse_risk"]
    )
    assert scores["expected_recovery_cost"]["expected_recovery_loss"] < (
        scores["lru"]["expected_recovery_loss"]
    )


def test_direct_pareto_rejects_physical_hit_risk_regression() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_pareto=True,
    )
    coordinator._expected_recovery_clean_serial = 64
    lru = _pareto_plan(
        "lru", 104, reuse=1, seen=8, last_serial=64, cost=0.9
    )
    reuse = _pareto_plan(
        "reuse_prefix", 105, reuse=2, seen=8, last_serial=64, cost=0.9
    )
    recovery = _pareto_plan(
        "expected_recovery_cost",
        106,
        reuse=3,
        seen=8,
        last_serial=64,
        cost=0.1,
    )

    eligible, reason, _scores = _gate_expected_recovery_direct_pareto(
        current_clean_serial=coordinator._expected_recovery_clean_serial,
        lru=lru,
        reuse=reuse,
        recovery=recovery,
        strict_new=True,
    )

    assert eligible is False
    assert reason == "expected_reuse_risk_regression"


def test_direct_pareto_rejects_recovery_cost_regression() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_pareto=True,
    )
    coordinator._expected_recovery_clean_serial = 64
    lru = _pareto_plan(
        "lru", 107, reuse=3, seen=8, last_serial=64, cost=0.1
    )
    reuse = _pareto_plan(
        "reuse_prefix", 108, reuse=2, seen=8, last_serial=64, cost=0.1
    )
    recovery = _pareto_plan(
        "expected_recovery_cost",
        109,
        reuse=1,
        seen=8,
        last_serial=64,
        cost=0.9,
    )

    eligible, reason, _scores = _gate_expected_recovery_direct_pareto(
        current_clean_serial=coordinator._expected_recovery_clean_serial,
        lru=lru,
        reuse=reuse,
        recovery=recovery,
        strict_new=True,
    )

    assert eligible is False
    assert reason == "expected_recovery_loss_regression"


def test_direct_pareto_requires_one_strict_recovery_cost_improvement() -> None:
    baseline = _pareto_plan(
        "lru", 115, reuse=1, seen=8, last_serial=64, cost=0.5
    )
    reuse = _pareto_plan(
        "reuse_prefix", 116, reuse=1, seen=8, last_serial=64, cost=0.5
    )
    recovery = _pareto_plan(
        "expected_recovery_cost",
        117,
        reuse=1,
        seen=8,
        last_serial=64,
        cost=0.5,
    )

    eligible, reason, _scores = _gate_expected_recovery_direct_pareto(
        current_clean_serial=64,
        lru=baseline,
        reuse=reuse,
        recovery=recovery,
        strict_new=True,
    )

    assert eligible is False
    assert reason == "no_strict_recovery_loss_improvement"


@pytest.mark.parametrize(
    ("recovery", "reason"),
    (
        (
            _pareto_plan(
                "expected_recovery_cost",
                112,
                reuse=0,
                seen=0,
                last_serial=64,
                cost=0.1,
                include_metadata=False,
            ),
            "missing_recovery_metadata",
        ),
        (
            _pareto_plan(
                "expected_recovery_cost",
                113,
                reuse=0,
                seen=0,
                last_serial=64,
                cost=None,
            ),
            "missing_fallback_cost",
        ),
        (
            _pareto_plan(
                "expected_recovery_cost",
                114,
                reuse=0,
                seen=0,
                last_serial=65,
                cost=0.1,
            ),
            "clean_serial_regression",
        ),
    ),
)
def test_direct_pareto_missing_or_invalid_evidence_fails_closed(
    recovery: ResidentCandidatePlan,
    reason: str,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_pareto=True,
    )
    coordinator._expected_recovery_clean_serial = 64
    lru = _pareto_plan(
        "lru", 110, reuse=2, seen=8, last_serial=64, cost=0.8
    )
    reuse = _pareto_plan(
        "reuse_prefix", 111, reuse=1, seen=8, last_serial=64, cost=0.8
    )

    eligible, actual_reason, _scores = (
        _gate_expected_recovery_direct_pareto(
            current_clean_serial=(
                coordinator._expected_recovery_clean_serial
            ),
            lru=lru,
            reuse=reuse,
            recovery=recovery,
            strict_new=True,
        )
    )

    assert eligible is False
    assert actual_reason == reason


def test_direct_pareto_rejection_falls_back_to_two_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_pareto=True,
        metrics=metrics,
    )
    first, recovery_key, value = _seed_indexed_candidates(coordinator)
    coordinator._expected_recovery_clean_serial = 64
    for key, reuse, seen, cost in (
        (first, 1, 8, 0.9),
        (value, 2, 8, 0.9),
        (recovery_key, 3, 8, 0.1),
    ):
        _set_indexed_recovery(
            coordinator,
            Tier.CPU,
            key,
            reuse=reuse,
            seen=seen,
            last_serial=64,
            cost=cost,
        )
    candidates = {
        candidate.logical_content_id: candidate
        for candidate in coordinator.resident_candidates.snapshot_legal(
            "cpu", lambda _candidate: True
        )
    }
    forced_recovery = ResidentCandidatePlan(
        "expected_recovery_cost",
        (candidates[coordinator.content_id(recovery_key)],),
    )
    monkeypatch.setattr(
        coordinator.resident_candidates,
        "recovery_plan",
        lambda *_args, **_kwargs: forced_recovery,
    )

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="pareto-risk-fallback",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert result[1] is not None
    assert result[2] == "regret2_indexed_expert"
    assert result[0] != (recovery_key,)
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["pareto_eligible"] is False
    assert opportunity["pareto_reason"] == (
        "expected_reuse_risk_regression"
    )


@pytest.mark.parametrize(
    ("tier", "direct_tiers", "selected_direct"),
    (
        (Tier.CPU, ("cpu",), True),
        (Tier.CPU, ("ssd",), False),
        (Tier.SSD, ("ssd",), True),
        (Tier.SSD, ("gpu",), False),
    ),
)
def test_direct_indexed_tier_selector_controls_cpu_and_ssd(
    tier: Tier,
    direct_tiers: tuple[str, ...],
    selected_direct: bool,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_tiers=direct_tiers,
    )
    _first, recovery, _value = _seed_indexed_candidates(coordinator, tier)

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=tier,
        request_id=f"direct-{tier.name.lower()}",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert (result[2] == "expected_recovery_direct") is selected_direct
    assert (result[0] == (recovery,)) is selected_direct


def test_direct_indexed_path_uses_bucketed_cost_age_product() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
    )
    fresh_cheap, stale_costly = _key(40), _key(41)
    for key in (fresh_cheap, stale_costly):
        coordinator.mark_cpu_resident(key, True)
    coordinator.resident_candidates.update_recovery_metadata(
        "cpu",
        coordinator.content_id(fresh_cheap),
        ResidentRecoveryMetadata(2, 3, 64, "cpu_primary", 0.4),
    )
    coordinator.resident_candidates.update_recovery_metadata(
        "cpu",
        coordinator.content_id(stale_costly),
        ResidentRecoveryMetadata(2, 3, 32, "cpu_primary", 0.5),
    )

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="bucketed-cost-age",
        legal=lambda _candidate: True,
    )

    assert result == (
        (stale_costly,),
        None,
        "expected_recovery_direct",
    )


def test_direct_missing_cost_matches_two_expert_fallback() -> None:
    disabled = SAVERPolicyCoordinator(block_tokens=16, policy_mode="regret2")
    direct = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
    )
    keys = (_key(14), _key(15))
    for coordinator in (disabled, direct):
        for key in keys:
            coordinator.mark_cpu_resident(key, True)
            coordinator.mark_ssd_result(key, success=True)

    disabled_result = disabled.select_indexed_regret2_eviction(
        1,
        tier=Tier.SSD,
        request_id="same",
        legal=lambda _candidate: True,
    )
    direct_result = direct.select_indexed_regret2_eviction(
        1,
        tier=Tier.SSD,
        request_id="same",
        legal=lambda _candidate: True,
    )

    assert direct_result == disabled_result
    assert direct._expected_recovery_plan_stats[(
        "ssd",
        "ssd_indexed",
    )]["available"] == 0


def test_online_deep_source_guard_is_hysteretic_after_source_maturity() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    coordinator._observe_expected_recovery_source_mix(
        ssd_groups=0, total_groups=1
    )
    for _ in range(47):
        coordinator._observe_expected_recovery_source_mix(
            ssd_groups=1, total_groups=1
        )

    assert coordinator._expected_recovery_ssd_share_ewma is not None
    assert coordinator._expected_recovery_ssd_share_ewma >= 0.5
    assert coordinator._expected_recovery_source_samples == 48
    assert coordinator._expected_recovery_online_ready() is False
    assert coordinator._expected_recovery_deep_guard_active is True

    for _ in range(10):
        coordinator._observe_expected_recovery_source_mix(
            ssd_groups=0, total_groups=1
        )
    assert coordinator._expected_recovery_ssd_share_ewma is not None
    assert coordinator._expected_recovery_ssd_share_ewma <= 0.35
    assert coordinator._expected_recovery_deep_guard_active is False
    assert coordinator._expected_recovery_online_ready() is True
    coordinator.reset()
    assert coordinator._expected_recovery_ssd_share_ewma is None
    assert coordinator._expected_recovery_source_samples == 0
    assert coordinator._expected_recovery_deep_guard_active is False


def test_online_does_not_build_recovery_plan_before_source_maturity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
    )
    keys = (_key(60), _key(61))
    for token_start, key in enumerate(keys):
        coordinator._state(key).token_start = token_start * 16

    monkeypatch.setattr(
        coordinator,
        "_expected_recovery_group_plan",
        lambda *_args, **_kwargs: pytest.fail(
            "immature online mode must not build the recovery plan"
        ),
    )

    result = coordinator.select_regret2_eviction(
        keys,
        1,
        tier=Tier.GPU,
        request_id="immature",
    )

    assert result is not None
    assert result[2] != "expected_recovery_online"


def test_shadow_can_snapshot_online_equivalent_features() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="shadow",
    )
    key = _key(62)
    content_id = coordinator.content_id(key)
    state = coordinator._state(key)
    state.reuse_count = 4
    state.finished_owners = 6
    state.last_access_step = 3
    coordinator._step = 11
    coordinator._expected_recovery_clean_seen[content_id] = 2
    coordinator._expected_recovery_clean_reuse[content_id] = 1
    coordinator._expected_recovery_clean_serial = 20
    coordinator._expected_recovery_last_clean_access_serial[content_id] = 18
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator.mark_cpu_resident(key, True)

    clean = coordinator._expected_recovery_candidate_snapshot(
        content_id=content_id,
        keys=(key,),
        release_units=1,
        lru_event=1,
        tier="gpu",
        request_id="feature-parity",
        fallback_cache={},
    )
    online = coordinator._expected_recovery_candidate_snapshot(
        content_id=content_id,
        keys=(key,),
        release_units=1,
        lru_event=1,
        tier="gpu",
        request_id="feature-parity",
        fallback_cache={},
        feature_mode="online",
    )

    assert (clean.reuse_count, clean.clean_seen_count, clean.clean_age) == (
        1,
        2,
        2,
    )
    assert (online.reuse_count, online.clean_seen_count, online.clean_age) == (
        4,
        6,
        8,
    )


@pytest.mark.parametrize(
    ("mode", "expected_reason"),
    (
        ("online", "regret2_indexed_expert"),
        ("direct", "expected_recovery_direct"),
    ),
)
def test_deep_source_guard_only_limits_online_recovery(
    mode: str, expected_reason: str
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode=mode,
    )
    first, recovery, value = _key(50), _key(51), _key(52)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator.set_gpu_residency_probe(lambda key: key == recovery)
    for token_start, key in enumerate((first, recovery, value)):
        coordinator._state(key).token_start = token_start * 16
        coordinator.mark_ssd_result(key, success=True)
    coordinator._expected_recovery_deep_guard_active = True

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.SSD,
        request_id="deep-source-guard",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert result[2] == expected_reason
    assert result[0] == ((first,) if mode == "online" else (recovery,))


@pytest.mark.parametrize("mode", ("online", "direct"))
def test_online_gpu_plan_preserves_last_copy_partition_quota(
    mode: str,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode=mode,
    )
    copied = (_key(20), _key(21))
    unique = (_key(22), _key(23))
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    for key in copied:
        coordinator.mark_cpu_resident(key, True)
    for token_start, key in enumerate((*copied, *unique)):
        coordinator._state(key).token_start = token_start * 16
    coordinator._expected_recovery_source_samples = 48
    assert coordinator.regret2_engine is not None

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


@pytest.mark.parametrize(
    ("direct_tiers", "selected_direct"),
    (
        ((), True),
        (("gpu",), True),
        (("cpu",), False),
        (("ssd",), False),
    ),
)
def test_direct_gpu_native_tier_selector(
    monkeypatch: pytest.MonkeyPatch,
    direct_tiers: tuple[str, ...],
    selected_direct: bool,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="direct",
        expected_recovery_direct_tiers=direct_tiers,
    )
    first, recovery, value = _key(90), _key(91), _key(92)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    for token_start, key in enumerate((first, recovery, value)):
        coordinator._state(key).token_start = token_start * 16
        coordinator.mark_cpu_resident(key, True)
    coordinator._step = 10
    coordinator._state(first).last_access_step = 9
    coordinator._state(recovery).last_access_step = 0
    coordinator._state(value).last_access_step = 8
    recovery_content_id = coordinator.content_id(recovery)

    def select_recovery(groups, *_args, **_kwargs):
        return tuple(
            group
            for group in groups
            if group.content_id == recovery_content_id
        )

    monkeypatch.setattr(
        coordinator, "_expected_recovery_group_plan", select_recovery
    )

    result = coordinator.select_regret2_eviction(
        (first, recovery, value),
        1,
        tier=Tier.GPU,
        request_id="direct-gpu-native",
    )

    assert result is not None
    assert (result[2] == "expected_recovery_direct") is selected_direct
    assert (result[0] == (recovery,)) is selected_direct


def test_online_gpu_context_rejects_ssd_backed_recovery_plan() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    cpu_backed, ssd_backed = _key(26), _key(27)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._ssd_load_cost_us = 20.0
    coordinator.mark_cpu_resident(cpu_backed, True)
    coordinator.mark_ssd_result(ssd_backed, success=True)
    cpu_content = coordinator.content_id(cpu_backed)
    ssd_content = coordinator.content_id(ssd_backed)
    coordinator._expected_recovery_clean_seen.update(
        {cpu_content: 5, ssd_content: 5}
    )
    coordinator._expected_recovery_clean_reuse[cpu_content] = 5
    coordinator._state(cpu_backed).reuse_count = 5

    result = coordinator.select_regret2_eviction(
        (cpu_backed, ssd_backed),
        1,
        tier=Tier.GPU,
        request_id="no-ssd-victim",
        preserve_last_copy=True,
    )

    assert result is not None
    assert result[0] == (cpu_backed,)
    assert result[2] == "regret2_expert"
    assert metrics.named("regret2_plan_selected")[-1]["expert"] == "lru"
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["selected_direct"] is False
    assert opportunity["source_safe"] is False


@pytest.mark.parametrize(
    ("equivalent_expert", "recovery_index"),
    (("lru", 0), ("reuse_prefix", 1)),
)
def test_online_equivalent_recovery_uses_two_expert_path_without_join(
    monkeypatch: pytest.MonkeyPatch,
    equivalent_expert: str,
    recovery_index: int,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    keys = (_key(68), _key(69))
    for token_start, key in enumerate(keys):
        coordinator._state(key).token_start = token_start * 16
        coordinator.mark_cpu_resident(key, True)
    coordinator._state(keys[0]).reuse_count = 5
    coordinator._expected_recovery_source_samples = 48
    recovery_content_id = coordinator.content_id(keys[recovery_index])

    def equivalent_recovery(groups, *_args, **_kwargs):
        return tuple(
            group
            for group in groups
            if group.content_id == recovery_content_id
        )

    monkeypatch.setattr(
        coordinator,
        "_expected_recovery_group_plan",
        equivalent_recovery,
    )

    result = coordinator.select_regret2_eviction(
        keys,
        1,
        tier=Tier.GPU,
        request_id=f"same-as-{equivalent_expert}",
    )

    assert result is not None
    assert result[1] is not None
    assert result[2] == "regret2_expert"
    assert metrics.named("regret2_plan_selected")[-1]["expert"] in {
        "lru",
        "reuse_prefix",
    }
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity[f"same_as_{'lru' if recovery_index == 0 else 'reuse'}"] is True
    assert opportunity["strict_new"] is False
    assert opportunity["eligibility_reason"] == "not_strict_new"
    assert opportunity["selected_direct"] is False
    assert opportunity["application_join_required"] is False
    assert coordinator._expected_recovery_pending_decisions == {}

    selected = tuple((index, index, key) for index, key in enumerate(result[0]))
    coordinator.close_native_victims(
        f"same-as-{equivalent_expert}", result[1], selected, selected
    )
    assert metrics.named("erc_decision_applied") == []


def test_online_gpu_third_expert_is_selected_via_engine_and_feedback_v2() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    first, recovery, value = _key(70), _key(71), _key(72)
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    for token_start, key in enumerate((first, recovery, value)):
        coordinator._state(key).token_start = token_start * 16
        coordinator.mark_cpu_resident(key, True)
    coordinator._step = 10
    coordinator._state(first).last_access_step = 9
    coordinator._state(recovery).last_access_step = 0
    coordinator._state(value).last_access_step = 8
    coordinator._expected_recovery_source_samples = 48

    results = []
    for ordinal in range(3):
        result = coordinator.select_regret2_eviction(
            (first, recovery, value),
            1,
            tier=Tier.GPU,
            request_id=f"online-gpu-{ordinal}",
        )
        assert result is not None
        results.append(result)
        if ordinal < 2:
            assert coordinator.discard_regret2_selection(result[1])

    result = results[-1]
    assert result[0] == (recovery,)
    assert result[1] is not None
    assert result[2] == "regret2_expert"
    assert [item[0] for item in results] == [
        (first,),
        (value,),
        (recovery,),
    ]
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["eligibility_reason"] == "eligible"
    assert opportunity["same_as_lru"] is False
    assert opportunity["same_as_reuse"] is False
    assert opportunity["strict_new"] is True
    assert opportunity["selected_direct"] is False
    assert opportunity["selected_recovery"] is True
    assert opportunity["recovery_participating"] is True
    assert opportunity["application_join_required"] is True
    assert coordinator._expected_recovery_pending_decisions == {
        (
            "online-gpu-2",
            "gpu",
            (coordinator.content_id(recovery),),
        ): opportunity["decision_id"]
    }
    selected = tuple((index, index, key) for index, key in enumerate(result[0]))
    coordinator.close_native_victims(
        "online-gpu-2", result[1], selected, selected
    )
    assert coordinator._expected_recovery_pending_decisions == {}
    assert metrics.named("erc_decision_applied") == [
        {
            "success": True,
            "decision_id": opportunity["decision_id"],
            "request_id": "online-gpu-2",
            "tier": "gpu",
            "selected_content_ids_hex": [
                coordinator.content_id(recovery).hex()
            ],
            "applied_content_ids_hex": [
                coordinator.content_id(recovery).hex()
            ],
            "selected_key_blocks": 1,
            "applied_key_blocks": 1,
        }
    ]
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0
    assert coordinator.regret2_engine.finish_request(
        "online-gpu-2", commit_allowed=True
    ).published_decisions == 1
    recovery_content = coordinator.content_id(recovery)
    assert coordinator.regret2_engine.observe_access(
        "online-gpu-feedback",
        recovery_content,
        source="cpu_primary",
        cost=0.1,
        epoch=None,
        access_tier="cpu",
    ) == 1
    assert coordinator.regret2_engine.finish_request(
        "online-gpu-feedback", commit_allowed=True
    ).feedback_updates == 1
    scores = coordinator.regret2_engine.state_summary()["tiers"]["gpu"][
        "scores_by_expert"
    ]
    assert scores["expected_recovery_cost"] == pytest.approx(-0.1)


def test_online_discard_closes_unapplied_selection_token() -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="plan_only",
    )
    first, recovery, _value = _seed_indexed_candidates(coordinator)
    assert coordinator.regret2_engine is not None
    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="discard",
        legal=lambda _candidate: True,
    )
    assert result is not None and result[1] is not None

    assert not coordinator.close_regret2_eviction(
        result[1], result[0], (recovery,)
    )
    assert result[0] == (first,)
    assert result[0] != (recovery,)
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


def test_reset_does_not_reuse_erc_decision_ids() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        metrics=metrics,
    )
    for request_id in ("before-reset", "after-reset"):
        coordinator._record_expected_recovery_plan_status(
            request_id=request_id,
            tier="gpu",
            path="gpu_native",
            available=False,
            baseline_content_ids=(_key(80),),
        )
        if request_id == "before-reset":
            coordinator.reset()

    assert [
        event["decision_id"]
        for event in metrics.named("erc_decision_opportunity")
    ] == [1, 2]


def _seed_online_risk_budget_candidates(
    coordinator: SAVERPolicyCoordinator,
    tier: Tier = Tier.CPU,
) -> tuple[bytes, bytes, bytes]:
    lru, recovery, reuse = _key(90), _key(91), _key(92)
    coordinator._step = 64
    coordinator._recompute_cost_us = 100.0
    coordinator.set_gpu_residency_probe(lambda key: key == recovery)
    for ordinal, key in enumerate((lru, recovery, reuse)):
        state = coordinator._state(key)
        state.token_start = ordinal * 16
        state.last_access_step = 0
        if tier == Tier.CPU:
            coordinator.mark_cpu_resident(key, True)
        else:
            coordinator.mark_ssd_result(key, success=True)
    return lru, recovery, reuse


def _seed_gpu_risk_budget_candidates(
    coordinator: SAVERPolicyCoordinator,
    features: tuple[tuple[int, int, int], ...],
) -> tuple[bytes, ...]:
    coordinator._step = 256
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._expected_recovery_source_samples = 48
    keys = tuple(_key(120 + ordinal) for ordinal in range(len(features)))
    for ordinal, (key, (reuse, seen, age)) in enumerate(
        zip(keys, features)
    ):
        state = coordinator._state(key)
        state.token_start = ordinal * 16
        state.reuse_count = reuse
        state.finished_owners = seen
        state.last_access_step = coordinator._step - age
        coordinator.mark_cpu_resident(key, True)
    return keys


def test_online_risk_budget_ignores_unavailable_baseline_retries() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )

    for ordinal in range(8):
        assert coordinator.select_indexed_regret2_eviction(
            1,
            tier=Tier.CPU,
            request_id=f"baseline-unavailable-{ordinal}",
            legal=lambda _candidate: True,
        ) is None

    # Scheduler retries before a complete two-expert baseline exists are not
    # third-expert opportunities and must not put diagnostic JSON on the hot
    # path.
    assert metrics.named("erc_decision_opportunity") == []


@pytest.mark.parametrize("tier", (Tier.CPU, Tier.SSD))
def test_online_risk_budget_third_expert_participates_and_closes(
    monkeypatch: pytest.MonkeyPatch,
    tier: Tier,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    lru, recovery, reuse = _seed_online_risk_budget_candidates(
        coordinator, tier
    )
    original_fallback = coordinator._fallback_snapshot
    probes: list[bytes] = []

    def counted_fallback(tier, keys, request_id):
        probes.append(keys[0])
        return original_fallback(tier, keys, request_id)

    monkeypatch.setattr(coordinator, "_fallback_snapshot", counted_fallback)

    results = []
    for ordinal in range(3):
        result = coordinator.select_indexed_regret2_eviction(
            1,
            tier=tier,
            request_id=f"risk-budget-close-{tier.name.lower()}",
            legal=lambda _candidate: True,
        )
        assert result is not None
        results.append(result)
        if ordinal < 2:
            assert coordinator.discard_regret2_selection(result[1])

    assert [result[0] for result in results] == [(lru,), (reuse,), (recovery,)]
    assert len(probes) == 3
    assert results[-1][1] is not None
    assert coordinator.close_regret2_eviction(
        results[-1][1], results[-1][0], results[-1][0]
    )
    opportunities = metrics.named("erc_decision_opportunity")[-3:]
    assert [event["cache_hit"] for event in opportunities] == [
        False,
        True,
        True,
    ]
    assert all(
        event["risk"] <= event["risk_budget"] for event in opportunities
    )
    assert opportunities[-1]["recovery_participating"] is True
    assert opportunities[-1]["selected_recovery"] is True
    assert opportunities[-1]["fail_reason"] is None


def test_online_risk_budget_cache_invalidates_on_resident_and_cost_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    _lru, recovery, _reuse = _seed_online_risk_budget_candidates(coordinator)
    original_fallback = coordinator._fallback_snapshot
    probes = 0

    def counted_fallback(tier, keys, request_id):
        nonlocal probes
        probes += 1
        return original_fallback(tier, keys, request_id)

    monkeypatch.setattr(coordinator, "_fallback_snapshot", counted_fallback)

    def select_and_discard() -> None:
        result = coordinator.select_indexed_regret2_eviction(
            1,
            tier=Tier.CPU,
            request_id="risk-budget-cache",
            legal=lambda _candidate: True,
        )
        assert result is not None
        assert coordinator.discard_regret2_selection(result[1])

    select_and_discard()
    first_probe_count = probes
    select_and_discard()
    assert probes == first_probe_count

    coordinator.refresh_resident(Tier.CPU, recovery)
    select_and_discard()
    after_resident_update = probes
    assert after_resident_update > first_probe_count

    coordinator.record_external_gpu_load_cost("cpu_primary", 10.0)
    select_and_discard()
    assert probes > after_resident_update
    assert [
        event["cache_hit"]
        for event in metrics.named("erc_decision_opportunity")[-4:]
    ] == [False, True, False, False]


def test_online_risk_budget_frontier_keeps_both_feasible_baselines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    lru, recovery, reuse = _seed_online_risk_budget_candidates(coordinator)
    original = coordinator.resident_candidates.online_recovery_frontier
    recovery_content_id = coordinator.content_id(recovery)

    def truncated_frontier(*args, **kwargs):
        return tuple(
            candidate
            for candidate in original(*args, **kwargs)
            if candidate.logical_content_id == recovery_content_id
        )

    monkeypatch.setattr(
        coordinator.resident_candidates,
        "online_recovery_frontier",
        truncated_frontier,
    )

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="risk-budget-baseline-union",
        legal=lambda _candidate: True,
    )

    assert result is not None
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["online_frontier_nodes"] == 1
    assert opportunity["planner_candidate_nodes"] == 3
    assert opportunity["fail_reason"] is None
    assert {
        coordinator.content_id(key) for key in (lru, recovery, reuse)
    } == {
        candidate.logical_content_id
        for candidate in coordinator.resident_candidates.snapshot_legal(
            "cpu", lambda _candidate: True
        )
    }


def test_online_greedy_risk_budget_uses_bounded_frontier_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        expected_recovery_online_planner="greedy",
        metrics=metrics,
    )
    _seed_online_risk_budget_candidates(coordinator)
    original_frontier = coordinator.resident_candidates.online_recovery_frontier
    bounds: list[dict[str, int]] = []

    def record_frontier(*args, **kwargs):
        bounds.append(dict(kwargs))
        return original_frontier(*args, **kwargs)

    monkeypatch.setattr(
        coordinator.resident_candidates,
        "online_recovery_frontier",
        record_frontier,
    )

    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="risk-budget-greedy",
        legal=lambda _candidate: True,
    )

    assert result is not None
    assert bounds == [{"min_nodes": 16, "max_nodes": 32}]
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["planner"] == "greedy_swap"
    assert opportunity["swaps"] >= 0
    assert opportunity["evaluated_pairs"] >= 0
    assert opportunity["risk"] <= opportunity["risk_budget"]


def test_online_zero_risk_budget_keeps_probability_only_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.0,
        metrics=metrics,
    )
    _seed_online_risk_budget_candidates(coordinator)

    def forbidden_frontier(*_args, **_kwargs):
        raise AssertionError("epsilon=0 entered the risk-budget path")

    monkeypatch.setattr(
        coordinator.resident_candidates,
        "online_recovery_frontier",
        forbidden_frontier,
    )
    result = coordinator.select_indexed_regret2_eviction(
        1,
        tier=Tier.CPU,
        request_id="risk-budget-zero",
        legal=lambda _candidate: True,
    )

    assert result is not None
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert "risk_budget" not in opportunity
    assert "cache_hit" not in opportunity


def test_online_risk_budget_gpu_third_expert_participates_and_closes() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    keys = _seed_gpu_risk_budget_candidates(
        coordinator,
        (
            (4, 4, 0),
            (5, 5, 128),
            (3, 5, 96),
            (0, 0, 0),
            (1, 1, 0),
        ),
    )

    results = []
    for ordinal in range(3):
        result = coordinator.select_regret2_eviction(
            keys,
            2,
            tier=Tier.GPU,
            request_id=f"risk-budget-gpu-{ordinal}",
        )
        assert result is not None
        results.append(result)
        if ordinal < 2:
            assert coordinator.discard_regret2_selection(result[1])

    recovery = (keys[1], keys[2])
    assert [set(result[0]) for result in results] == [
        {keys[0], keys[1]},
        {keys[3], keys[4]},
        set(recovery),
    ]
    result = results[-1]
    assert result[1] is not None
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["planner"] == "greedy_swap"
    assert opportunity["cache_hit"] is False
    assert opportunity["strict_new"] is True
    assert opportunity["recovery_participating"] is True
    assert opportunity["selected_recovery"] is True
    assert opportunity["risk"] <= opportunity["risk_budget"]
    assert opportunity["loss"] < min(
        opportunity["lru_loss"], opportunity["reuse_loss"]
    )
    assert all(
        partition["risk"] <= partition["budget"]
        for partition in opportunity["risk_budget_partitions"]
    )

    rows = tuple((index, index, key) for index, key in enumerate(result[0]))
    coordinator.close_native_victims(
        "risk-budget-gpu-2", result[1], rows, rows
    )
    assert coordinator._expected_recovery_pending_decisions == {}
    assert metrics.named("erc_decision_applied")[-1]["success"] is True


def test_gpu_risk_budget_prepare_maps_third_plan_inside_bounded_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    keys = _seed_gpu_risk_budget_candidates(
        coordinator,
        (
            (4, 4, 0),
            (5, 5, 128),
            (3, 5, 96),
            (0, 0, 0),
            (1, 1, 0),
        ),
    )
    rows = tuple(
        (handle, 300 + handle, key) for handle, key in enumerate(keys)
    )
    monkeypatch.setattr(
        coordinator.resident_candidates,
        "online_recovery_frontier",
        lambda *_args, **_kwargs: pytest.fail(
            "bounded GPU planner scanned the resident index"
        ),
    )

    assert coordinator.prepare_native_victims(
        "bounded-gpu-0", rows, (0, 1)
    ) == (None, None)
    second_token, second_handles = coordinator.prepare_native_victims(
        "bounded-gpu-1", rows, (0, 1)
    )
    assert second_token is not None
    assert second_handles == (3, 4)
    assert coordinator.discard_regret2_selection(second_token)

    token, handles = coordinator.prepare_native_victims(
        "bounded-gpu-2", rows, (0, 1)
    )
    assert token is not None
    assert handles == (1, 2)
    selected = tuple(rows[handle] for handle in handles)
    coordinator.close_native_victims(
        "bounded-gpu-2", token, selected, selected
    )

    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["recovery_participating"] is True
    assert opportunity["selected_recovery"] is True
    assert opportunity["risk_budget_partitions"][0]["partition"] == "copied"
    assert metrics.named("erc_decision_applied")[-1]["success"] is True


@pytest.mark.parametrize(
    ("failure", "expected_reason"),
    (
        ("cpu_not_ready", "all_insufficient_cpu_ready"),
        ("ssd_only", "all_insufficient_cpu_ready"),
        ("missing_cost", "all_insufficient_cpu_ready"),
        ("unknown_source", "all_insufficient_cpu_ready"),
        ("immature", "source_guard_not_ready"),
        ("deep_guard", "source_guard_not_ready"),
    ),
)
def test_gpu_risk_budget_untrusted_fallback_or_source_guard_uses_two_experts(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    expected_reason: str,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    keys = (_key(180), _key(181), _key(182))
    coordinator._step = 128
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._expected_recovery_source_samples = 48
    for ordinal, key in enumerate(keys):
        state = coordinator._state(key)
        state.token_start = ordinal * 16
        state.last_access_step = ordinal * 32
        if failure not in {"cpu_not_ready", "ssd_only"}:
            coordinator.mark_cpu_resident(key, True)
        if failure == "ssd_only":
            coordinator.mark_ssd_result(key, success=True)
    if failure == "missing_cost":
        coordinator._cpu_load_cost_us = None
    elif failure == "unknown_source":
        monkeypatch.setattr(
            coordinator,
            "_fallback_snapshot",
            lambda *_args, **_kwargs: ("unknown", 0.1),
        )
    elif failure == "immature":
        coordinator._expected_recovery_source_samples = 47
    elif failure == "deep_guard":
        coordinator._expected_recovery_deep_guard_active = True

    result = coordinator.select_regret2_eviction(
        keys,
        1,
        tier=Tier.GPU,
        request_id=f"gpu-fail-{failure}",
    )

    assert result is not None
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["recovery_participating"] is False
    assert opportunity["selected_recovery"] is False
    assert opportunity["fail_reason"] == expected_reason
    assert coordinator._expected_recovery_pending_decisions == {}


def test_gpu_risk_budget_incomplete_or_duplicate_window_fails_closed() -> None:
    duplicate = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
    )
    key = _key(190)
    assert duplicate.select_regret2_eviction(
        (key, key),
        1,
        tier=Tier.GPU,
        request_id="duplicate",
    ) is None

    incomplete = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_kv_groups=2,
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
    )
    assert incomplete.select_regret2_eviction(
        (_key(191, 0),),
        1,
        tier=Tier.GPU,
        request_id="incomplete",
    ) is None


def test_gpu_risk_budget_does_not_borrow_last_copy_partition_quota() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    copied = (_key(192), _key(193))
    unique = (_key(194), _key(195))
    coordinator._recompute_cost_us = 100.0
    coordinator._cpu_load_cost_us = 10.0
    coordinator._expected_recovery_source_samples = 48
    for ordinal, key in enumerate((*copied, *unique)):
        coordinator._state(key).token_start = ordinal * 16
    for key in copied:
        coordinator.mark_cpu_resident(key, True)

    result = coordinator.select_regret2_eviction(
        (*copied, *unique),
        3,
        tier=Tier.GPU,
        request_id="fixed-partitions",
        preserve_last_copy=True,
    )

    assert result is not None
    assert sum(key in copied for key in result[0]) == 2
    assert sum(key in unique for key in result[0]) == 1
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity["recovery_participating"] is False
    assert opportunity["fail_reason"] == "unique_insufficient_cpu_ready"


@pytest.mark.parametrize(
    ("features", "required_units"),
    (
        (
            (
                (4, 4, 0),
                (5, 5, 128),
                (3, 5, 96),
                (0, 0, 0),
                (1, 1, 0),
            ),
            2,
        ),
        (
            (
                (4, 4, 0),
                (4, 4, 8),
                (4, 4, 16),
                (6, 6, 128),
                (5, 6, 112),
                (7, 8, 120),
                (0, 0, 0),
                (1, 1, 0),
            ),
            3,
        ),
    ),
)
def test_gpu_bounded_greedy_matches_small_exhaustive_oracle(
    features: tuple[tuple[int, int, int], ...],
    required_units: int,
) -> None:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
    )
    keys = _seed_gpu_risk_budget_candidates(coordinator, features)
    groups = coordinator._complete_regret2_groups(keys)
    lru = coordinator._take_regret2_groups(groups, required_units)
    reuse = coordinator._take_regret2_groups(
        sorted(groups, key=coordinator._regret2_value_priority),
        required_units,
    )
    assert lru is not None and reuse is not None

    fallback_cache: dict[bytes, tuple[str, float | None]] = {}
    recovery, participating, details = (
        coordinator._gpu_online_risk_budget_group_plan(
            groups,
            required_units,
            lru_groups=lru,
            reuse_groups=reuse,
            copied_groups=(),
            copied_units=None,
            unique_groups=(),
            unique_units=None,
            request_id="small-oracle",
            fallback_cache=fallback_cache,
        )
    )
    assert recovery is not None and participating

    snapshots = {
        group.content_id: coordinator._expected_recovery_candidate_snapshot(
            content_id=group.content_id,
            keys=group.keys,
            release_units=group.release_units,
            lru_event=group.lru_order,
            tier="gpu",
            request_id="small-oracle",
            fallback_cache=fallback_cache,
            feature_mode="online",
        )
        for group in groups
    }
    planner = ExpectedRecoveryPlanner()
    budget = min(
        planner.risk(snapshots[group.content_id] for group in lru),
        planner.risk(snapshots[group.content_id] for group in reuse),
    ) + coordinator.expected_recovery_online_risk_budget * required_units
    feasible = tuple(
        plan
        for plan in combinations(groups, required_units)
        if planner.risk(snapshots[group.content_id] for group in plan)
        <= budget
    )
    oracle = min(
        feasible,
        key=lambda plan: (
            planner.loss(snapshots[group.content_id] for group in plan),
            planner.risk(snapshots[group.content_id] for group in plan),
            tuple(group.content_id for group in plan),
        ),
    )
    assert tuple(group.content_id for group in recovery) == tuple(
        group.content_id for group in oracle
    )
    assert details["risk"] <= details["budget"]

    repeated, repeated_participating, repeated_details = (
        coordinator._gpu_online_risk_budget_group_plan(
            groups,
            required_units,
            lru_groups=lru,
            reuse_groups=reuse,
            copied_groups=(),
            copied_units=None,
            unique_groups=(),
            unique_units=None,
            request_id="small-oracle",
            fallback_cache={},
        )
    )
    assert repeated is not None and repeated_participating
    assert tuple(group.content_id for group in repeated) == tuple(
        group.content_id for group in recovery
    )
    assert repeated_details == details


@pytest.mark.parametrize(
    ("features", "same_as"),
    (
        (((0, 0, 128), (1, 1, 64), (2, 2, 0)), "lru"),
        (((4, 4, 0), (1, 1, 0), (0, 2, 128)), "reuse"),
    ),
)
def test_gpu_risk_budget_equal_to_baseline_retains_two_expert_subset(
    features: tuple[tuple[int, int, int], ...],
    same_as: str,
) -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    keys = _seed_gpu_risk_budget_candidates(
        coordinator,
        features,
    )

    result = coordinator.select_regret2_eviction(
        keys,
        1,
        tier=Tier.GPU,
        request_id="erc-equals-lru",
    )

    assert result is not None
    opportunity = metrics.named("erc_decision_opportunity")[-1]
    assert opportunity[f"same_as_{same_as}"] is True
    assert opportunity["recovery_participating"] is False
    assert opportunity["fail_reason"] == "not_strict_new"


def test_gpu_risk_budget_mismatch_discards_regret_and_erc_application() -> None:
    metrics = _Metrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        expected_recovery_mode="online",
        expected_recovery_online_risk_budget=0.05,
        metrics=metrics,
    )
    keys = _seed_gpu_risk_budget_candidates(
        coordinator,
        (
            (4, 4, 0),
            (5, 5, 128),
            (3, 5, 96),
            (0, 0, 0),
            (1, 1, 0),
        ),
    )
    result = None
    for ordinal in range(3):
        result = coordinator.select_regret2_eviction(
            keys,
            2,
            tier=Tier.GPU,
            request_id=f"mismatch-{ordinal}",
        )
        assert result is not None
        if ordinal < 2:
            assert coordinator.discard_regret2_selection(result[1])
    assert result is not None and result[1] is not None
    selected = tuple(
        (index, index, key) for index, key in enumerate(result[0])
    )
    applied = selected[:1]

    coordinator.close_native_victims(
        "mismatch-2", result[1], selected, applied
    )

    assert coordinator._expected_recovery_pending_decisions == {}
    assert metrics.named("erc_decision_applied")[-1]["success"] is False
    assert coordinator.regret2_engine is not None
    assert coordinator.regret2_engine.state_summary()["selected_pending"] == 0
    assert coordinator.regret2_engine.state_summary()["provisional_actions"] == 0
