from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from src.runtime.benchmark_arms import (
    ARM_RUN_FIELDS,
    BENCHMARK_ARMS,
    arm_by_id,
    benchmark_arm_registry_payload,
    validate_benchmark_arm_registry,
    validate_bound_arm,
)


def _bound_contract(arm_id: str) -> dict[str, object]:
    arm = arm_by_id(arm_id)
    contract = arm.contract()
    return {
        "benchmark_arm_id": arm.arm_id,
        "benchmark_arm_contract": contract,
        **{field: contract[field] for field in ARM_RUN_FIELDS},
    }


def test_registry_contains_four_systems() -> None:
    assert tuple(BENCHMARK_ARMS) == ("native", "vllm_apc", "lmcache", "saver")
    assert BENCHMARK_ARMS["native"].prefix_caching is False
    assert BENCHMARK_ARMS["vllm_apc"].prefix_caching is True
    assert BENCHMARK_ARMS["lmcache"].backend == "lmcache"
    assert BENCHMARK_ARMS["saver"].expert_roster == ("lru", "reuse_prefix")


def test_arm_contract_fields() -> None:
    expected = {
        "arm_id", "display_name", "backend", "prefix_caching", "policy",
        "request_preemption_policy", "expert_roster", "prefix_closure_mode",
    }
    assert all(set(arm.contract()) == expected for arm in BENCHMARK_ARMS.values())


def test_shared_registry_and_bound_contracts() -> None:
    payload = benchmark_arm_registry_payload()
    validate_benchmark_arm_registry(payload)
    assert [item["arm_id"] for item in payload] == list(BENCHMARK_ARMS)
    for arm_id in BENCHMARK_ARMS:
        validate_bound_arm(arm_id, _bound_contract(arm_id))

    tampered = copy.deepcopy(payload)
    tampered[1]["arm_id"] = "other"
    with pytest.raises(ValueError, match="differs from runtime"):
        validate_benchmark_arm_registry(tampered)


def test_system_result_cannot_inherit_another_contract() -> None:
    with pytest.raises(ValueError, match="arm ID mismatch"):
        validate_bound_arm("saver", _bound_contract("vllm_apc"))


@pytest.mark.parametrize(
    ("arm_id", "changes"),
    (
        ("native", {"prefix_caching": True}),
        ("vllm_apc", {"backend": "native"}),
        ("lmcache", {"expert_roster": ("lru",)}),
        ("saver", {"request_preemption_policy": "native"}),
    ),
)
def test_arm_id_has_one_registered_contract(arm_id: str, changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="registered contract"):
        replace(arm_by_id(arm_id), **changes).validate()
