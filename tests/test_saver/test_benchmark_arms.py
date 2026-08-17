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


def test_registry_contains_formal_arms() -> None:
    assert tuple(BENCHMARK_ARMS) == (
        "lru",
        "regret2_two",
        "regret2_preemption",
    )
    assert BENCHMARK_ARMS["lru"].expert_roster == ()
    assert BENCHMARK_ARMS["lru"].prefix_closure_mode == "off"
    assert BENCHMARK_ARMS["regret2_two"].expert_roster == (
        "lru",
        "reuse_prefix",
    )
    assert BENCHMARK_ARMS["regret2_two"].prefix_closure_mode == "off"
    assert BENCHMARK_ARMS["regret2_preemption"].request_preemption_policy == (
        "preemption"
    )
    assert BENCHMARK_ARMS["regret2_preemption"].expert_roster == (
        "lru",
        "reuse_prefix",
    )


def test_arm_contracts_have_only_formal_fields() -> None:
    expected_fields = {
        "arm_id",
        "display_name",
        "policy",
        "request_preemption_policy",
        "expert_roster",
        "prefix_closure_mode",
    }
    assert all(set(arm.contract()) == expected_fields for arm in BENCHMARK_ARMS.values())


def test_shared_arm_registry_has_full_contracts() -> None:
    payload = benchmark_arm_registry_payload()
    validate_benchmark_arm_registry(payload)
    assert [item["arm_id"] for item in payload] == list(BENCHMARK_ARMS)
    assert all(item["contract"]["arm_id"] == item["arm_id"] for item in payload)

    tampered = copy.deepcopy(payload)
    tampered[1]["arm_id"] = "regret2-two-expert"
    with pytest.raises(ValueError, match="differs from runtime"):
        validate_benchmark_arm_registry(tampered)


@pytest.mark.parametrize("arm_id", tuple(BENCHMARK_ARMS))
def test_bound_arm_accepts_only_exact_native_fields(arm_id: str) -> None:
    contract = _bound_contract(arm_id)
    validate_bound_arm(arm_id, contract)

    tampered = copy.deepcopy(contract)
    tampered["prefix_closure_mode"] = (
        "online" if contract["prefix_closure_mode"] == "off" else "off"
    )
    with pytest.raises(ValueError, match="arm field mismatch"):
        validate_bound_arm(arm_id, tampered)


def test_two_expert_arm_cannot_inherit_lru_result() -> None:
    with pytest.raises(ValueError, match="arm ID mismatch"):
        validate_bound_arm("regret2_two", _bound_contract("lru"))


def test_arm_contract_fields_are_compared_directly() -> None:
    contract = _bound_contract("regret2_two")
    contract["expert_roster"] = ["lru"]

    with pytest.raises(ValueError, match="arm field mismatch"):
        validate_bound_arm("regret2_two", contract)


def test_preemption_candidate_matches_regret2_two_except_policy() -> None:
    baseline = arm_by_id("regret2_two")
    candidate = arm_by_id("regret2_preemption")

    assert candidate.arm_id != baseline.arm_id
    assert candidate.request_preemption_policy == "preemption"
    assert candidate.policy == baseline.policy
    assert candidate.expert_roster == baseline.expert_roster
    assert candidate.prefix_closure_mode == baseline.prefix_closure_mode
    candidate.validate()


@pytest.mark.parametrize(
    ("arm_id", "changes"),
    (
        ("lru", {"expert_roster": ("lru",)}),
        ("regret2_two", {"prefix_closure_mode": "online"}),
        (
            "regret2_preemption",
            {"expert_roster": ("lru", "reuse_prefix", "closure")},
        ),
        ("regret2_two", {"request_preemption_policy": "native"}),
    ),
)
def test_arm_id_has_one_unique_registered_contract(
    arm_id: str,
    changes: dict[str, object],
) -> None:
    forged = replace(arm_by_id(arm_id), **changes)

    with pytest.raises(ValueError, match="unique registered contract"):
        forged.validate()
