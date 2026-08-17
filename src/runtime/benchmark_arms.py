"""Registry-owned policy arms for the benchmark."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class BenchmarkArm:
    arm_id: str
    display_name: str
    policy: str
    request_preemption_policy: str
    expert_roster: tuple[str, ...]
    prefix_closure_mode: str = "off"

    def validate(self) -> None:
        if not self.arm_id:
            raise ValueError("benchmark arm identity is invalid")
        if self.policy not in {"lru", "regret2"}:
            raise ValueError("benchmark arm policy is invalid")
        if self.request_preemption_policy not in {
            "native",
            "sql",
            "preemption",
        }:
            raise ValueError("benchmark arm request-preemption policy is invalid")
        if len(set(self.expert_roster)) != len(self.expert_roster):
            raise ValueError("benchmark arm expert roster must be unique")
        if self.prefix_closure_mode not in {"off", "online"}:
            raise ValueError("benchmark arm prefix-closure mode is invalid")

        signature = (
            self.display_name,
            self.policy,
            self.request_preemption_policy,
            self.expert_roster,
            self.prefix_closure_mode,
        )
        expected = {
            "lru": (
                "Common last-copy LRU",
                "lru",
                "sql",
                (),
                "off",
            ),
            "regret2_two": (
                "Adaptive two-expert Regret2",
                "regret2",
                "sql",
                ("lru", "reuse_prefix"),
                "off",
            ),
            "regret2_preemption": (
                "Adaptive two-expert Regret2",
                "regret2",
                "preemption",
                ("lru", "reuse_prefix"),
                "off",
            ),
        }.get(self.arm_id)
        if signature != expected:
            raise ValueError(
                "benchmark arm differs from its unique registered contract"
            )

    def contract(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["expert_roster"] = list(self.expert_roster)
        return payload


_ARMS = {
    "lru": BenchmarkArm(
        arm_id="lru",
        display_name="Common last-copy LRU",
        policy="lru",
        request_preemption_policy="sql",
        expert_roster=(),
    ),
    "regret2_two": BenchmarkArm(
        arm_id="regret2_two",
        display_name="Adaptive two-expert Regret2",
        policy="regret2",
        request_preemption_policy="sql",
        expert_roster=("lru", "reuse_prefix"),
    ),
    "regret2_preemption": BenchmarkArm(
        arm_id="regret2_preemption",
        display_name="Adaptive two-expert Regret2",
        policy="regret2",
        request_preemption_policy="preemption",
        expert_roster=("lru", "reuse_prefix"),
    ),
}

for _arm in _ARMS.values():
    _arm.validate()

BENCHMARK_ARMS: Mapping[str, BenchmarkArm] = MappingProxyType(_ARMS)


ARM_RUN_FIELDS = (
    "policy",
    "request_preemption_policy",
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
    if run_contract.get("benchmark_arm_contract") != expected:
        raise ValueError("native run benchmark arm contract mismatch")
    for field in ARM_RUN_FIELDS:
        actual = run_contract.get(field)
        wanted = expected[field]
        if isinstance(wanted, (tuple, list)):
            actual = tuple(actual) if isinstance(actual, Sequence) else actual
            wanted = tuple(wanted)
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
    "BENCHMARK_ARMS",
    "BenchmarkArm",
    "arm_by_id",
    "benchmark_arm_registry_payload",
    "validate_benchmark_arm_registry",
    "validate_bound_arm",
]
