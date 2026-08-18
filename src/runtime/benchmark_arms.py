"""Exact system arms used by the cross-system business benchmark."""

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
    backend: str
    prefix_caching: bool
    policy: str
    request_preemption_policy: str
    expert_roster: tuple[str, ...]
    prefix_closure_mode: str = "off"

    def validate(self) -> None:
        signature = (
            self.display_name,
            self.backend,
            self.prefix_caching,
            self.policy,
            self.request_preemption_policy,
            self.expert_roster,
            self.prefix_closure_mode,
        )
        expected = {
            "native": (
                "Native vLLM without prefix cache",
                "native",
                False,
                "none",
                "native",
                (),
                "off",
            ),
            "vllm_apc": (
                "vLLM automatic prefix caching",
                "vllm_apc",
                True,
                "lru",
                "native",
                (),
                "off",
            ),
            "lmcache": (
                "LMCache CPU and local-disk offload",
                "lmcache",
                True,
                "lru",
                "native",
                (),
                "off",
            ),
            "saver": (
                "SAVER adaptive two-expert Regret2",
                "saver",
                True,
                "regret2",
                "preemption",
                ("lru", "reuse_prefix"),
                "off",
            ),
        }.get(self.arm_id)
        if signature != expected:
            raise ValueError("benchmark arm differs from its registered contract")

    def contract(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["expert_roster"] = list(self.expert_roster)
        return payload


_ARMS = {
    arm.arm_id: arm
    for arm in (
        BenchmarkArm(
            "native", "Native vLLM without prefix cache", "native", False,
            "none", "native", (),
        ),
        BenchmarkArm(
            "vllm_apc", "vLLM automatic prefix caching", "vllm_apc", True,
            "lru", "native", (),
        ),
        BenchmarkArm(
            "lmcache", "LMCache CPU and local-disk offload", "lmcache", True,
            "lru", "native", (),
        ),
        BenchmarkArm(
            "saver", "SAVER adaptive two-expert Regret2", "saver", True,
            "regret2", "preemption", ("lru", "reuse_prefix"),
        ),
    )
}
for _arm in _ARMS.values():
    _arm.validate()

BENCHMARK_ARMS: Mapping[str, BenchmarkArm] = MappingProxyType(_ARMS)
ARM_RUN_FIELDS = (
    "backend",
    "prefix_caching",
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


def validate_bound_arm(arm_id: str, run_contract: Mapping[str, Any]) -> None:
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
