"""Registry-owned policy arms for the business benchmark.

Benchmark orchestration selects an arm by ID.  It never reconstructs an arm
from free-form native arguments, because a nominal two-expert run with an
overridden loss or recovery mode is not the original Regret2 baseline.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

ARM_SCHEMA_VERSION = "saver.benchmark-arm.v1"


@dataclass(frozen=True)
class BenchmarkArm:
    arm_id: str
    display_name: str
    policy: str
    request_preemption_policy: str
    regret2_selection_semantics: str
    regret2_loss_semantics: str
    regret2_third_expert_prior: float
    expected_recovery_mode: str
    expected_recovery_direct_tiers: tuple[str, ...]
    expected_recovery_direct_pareto: bool
    expected_recovery_online_risk_budget: float
    expected_recovery_online_planner: str
    expert_roster: tuple[str, ...]
    prefix_closure_mode: str = "off"
    schema_version: str = ARM_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != ARM_SCHEMA_VERSION or not self.arm_id:
            raise ValueError("benchmark arm identity is invalid")
        if self.policy not in {"lru", "regret2"}:
            raise ValueError("benchmark arm policy is invalid")
        if self.request_preemption_policy not in {"native", "sql", "preemption"}:
            raise ValueError("benchmark arm request-preemption policy is invalid")
        if self.regret2_selection_semantics != "v2":
            raise ValueError("business benchmark requires Regret2 selection v2")
        if self.regret2_loss_semantics not in {
            "recovery_cost_v2",
            "physical_hit_cost_v3",
            "continuous_prefix_v1",
        }:
            raise ValueError("benchmark arm loss semantics are invalid")
        if (
            isinstance(self.regret2_third_expert_prior, bool)
            or not math.isfinite(self.regret2_third_expert_prior)
            or self.regret2_third_expert_prior < 0.0
        ):
            raise ValueError("benchmark arm third-expert prior is invalid")
        if self.expected_recovery_mode not in {"off", "shadow", "online"}:
            raise ValueError("benchmark arm recovery mode is invalid")
        if any(
            tier not in {"gpu", "cpu", "ssd"}
            for tier in self.expected_recovery_direct_tiers
        ):
            raise ValueError("benchmark arm direct tier is invalid")
        if len(set(self.expected_recovery_direct_tiers)) != len(
            self.expected_recovery_direct_tiers
        ):
            raise ValueError("benchmark arm direct tiers must be unique")
        if (
            isinstance(self.expected_recovery_online_risk_budget, bool)
            or not math.isfinite(self.expected_recovery_online_risk_budget)
            or not 0.0 <= self.expected_recovery_online_risk_budget <= 0.25
        ):
            raise ValueError("benchmark arm risk budget is invalid")
        if self.expected_recovery_online_planner not in {"exact", "greedy"}:
            raise ValueError("benchmark arm online planner is invalid")
        if len(set(self.expert_roster)) != len(self.expert_roster):
            raise ValueError("benchmark arm expert roster must be unique")
        if self.prefix_closure_mode not in {"off", "shadow", "online"}:
            raise ValueError("benchmark arm prefix-closure mode is invalid")

        signature = (
            self.display_name,
            self.policy,
            self.request_preemption_policy,
            self.regret2_selection_semantics,
            self.regret2_loss_semantics,
            self.regret2_third_expert_prior,
            self.expected_recovery_mode,
            self.expected_recovery_direct_tiers,
            self.expected_recovery_direct_pareto,
            self.expected_recovery_online_risk_budget,
            self.expected_recovery_online_planner,
            self.expert_roster,
            self.prefix_closure_mode,
        )
        expected = {
            "lru": (
                "Common last-copy LRU",
                "lru",
                "sql",
                "v2",
                "recovery_cost_v2",
                0.0,
                "off",
                (),
                False,
                0.0,
                "exact",
                (),
                "off",
            ),
            "regret2_two": (
                "Adaptive two-expert Regret2",
                "regret2",
                "sql",
                "v2",
                "continuous_prefix_v1",
                0.0,
                "off",
                (),
                False,
                0.0,
                "exact",
                ("lru", "reuse_prefix"),
                "online",
            ),
            "regret2_preemption": (
                "Adaptive two-expert Regret2",
                "regret2",
                "preemption",
                "v2",
                "continuous_prefix_v1",
                0.0,
                "off",
                (),
                False,
                0.0,
                "exact",
                ("lru", "reuse_prefix"),
                "online",
            ),
        }.get(self.arm_id)
        if signature != expected:
            raise ValueError(
                "benchmark arm differs from its unique registered contract"
            )

    def contract(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["expected_recovery_direct_tiers"] = list(
            self.expected_recovery_direct_tiers
        )
        payload["expert_roster"] = list(self.expert_roster)
        return payload

_ARMS = {
    "lru": BenchmarkArm(
        arm_id="lru",
        display_name="Common last-copy LRU",
        policy="lru",
        request_preemption_policy="sql",
        regret2_selection_semantics="v2",
        regret2_loss_semantics="recovery_cost_v2",
        regret2_third_expert_prior=0.0,
        expected_recovery_mode="off",
        expected_recovery_direct_tiers=(),
        expected_recovery_direct_pareto=False,
        expected_recovery_online_risk_budget=0.0,
        expected_recovery_online_planner="exact",
        expert_roster=(),
    ),
    "regret2_two": BenchmarkArm(
        arm_id="regret2_two",
        display_name="Adaptive two-expert Regret2",
        policy="regret2",
        request_preemption_policy="sql",
        regret2_selection_semantics="v2",
        regret2_loss_semantics="continuous_prefix_v1",
        regret2_third_expert_prior=0.0,
        expected_recovery_mode="off",
        expected_recovery_direct_tiers=(),
        expected_recovery_direct_pareto=False,
        expected_recovery_online_risk_budget=0.0,
        expected_recovery_online_planner="exact",
        expert_roster=("lru", "reuse_prefix"),
        prefix_closure_mode="online",
    ),
    "regret2_preemption": BenchmarkArm(
        arm_id="regret2_preemption",
        display_name="Adaptive two-expert Regret2",
        policy="regret2",
        request_preemption_policy="preemption",
        regret2_selection_semantics="v2",
        regret2_loss_semantics="continuous_prefix_v1",
        regret2_third_expert_prior=0.0,
        expected_recovery_mode="off",
        expected_recovery_direct_tiers=(),
        expected_recovery_direct_pareto=False,
        expected_recovery_online_risk_budget=0.0,
        expected_recovery_online_planner="exact",
        expert_roster=("lru", "reuse_prefix"),
        prefix_closure_mode="online",
    ),
}

for _arm in _ARMS.values():
    _arm.validate()

BENCHMARK_ARMS: Mapping[str, BenchmarkArm] = MappingProxyType(_ARMS)


ARM_RUN_FIELDS = (
    "policy",
    "request_preemption_policy",
    "regret2_selection_semantics",
    "regret2_loss_semantics",
    "regret2_third_expert_prior",
    "expected_recovery_mode",
    "expected_recovery_direct_tiers",
    "expected_recovery_direct_pareto",
    "expected_recovery_online_risk_budget",
    "expected_recovery_online_planner",
    "expert_roster",
    "prefix_closure_mode",
)


def arm_by_id(arm_id: str) -> BenchmarkArm:
    try:
        return BENCHMARK_ARMS[arm_id]
    except KeyError as exc:
        raise ValueError(f"unknown benchmark arm: {arm_id}") from exc


def validate_bound_arm(
    arm_id: str,
    run_contract: Mapping[str, Any],
) -> None:
    """Fail if native evidence does not contain the exact registered arm."""

    arm = arm_by_id(arm_id)
    expected = arm.contract()
    if run_contract.get("benchmark_arm_id") != arm.arm_id:
        raise ValueError("native run benchmark arm ID mismatch")
    if run_contract.get("benchmark_arm_contract") != arm.contract():
        raise ValueError("native run benchmark arm contract mismatch")
    for field in ARM_RUN_FIELDS:
        actual = run_contract.get(field)
        wanted = expected[field]
        if isinstance(wanted, tuple):
            actual = tuple(actual) if isinstance(actual, Sequence) else actual
        if actual != wanted:
            raise ValueError(f"native run arm field mismatch: {field}")


def benchmark_arm_registry_payload() -> list[dict[str, Any]]:
    """Return one JSON-native arm registry shared by workloads and runtime."""

    return [
        {
            "arm_id": arm.arm_id,
            "contract": json.loads(json.dumps(arm.contract(), sort_keys=True)),
        }
        for arm in BENCHMARK_ARMS.values()
    ]


def validate_benchmark_arm_registry(payload: Any) -> None:
    if payload != benchmark_arm_registry_payload():
        raise ValueError("workload benchmark-arm registry differs from runtime")


__all__ = [
    "ARM_RUN_FIELDS",
    "ARM_SCHEMA_VERSION",
    "BENCHMARK_ARMS",
    "BenchmarkArm",
    "arm_by_id",
    "benchmark_arm_registry_payload",
    "validate_benchmark_arm_registry",
    "validate_bound_arm",
]
