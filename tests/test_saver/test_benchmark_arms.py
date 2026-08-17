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
        "benchmark_arm_contract": arm.contract(),
        **{field: contract[field] for field in ARM_RUN_FIELDS},
    }


def test_registry_contains_formal_arms() -> None:
    assert tuple(BENCHMARK_ARMS) == (
        "lru",
        "regret2_two",
        "regret2_preemption",
    )
    assert all(
        BENCHMARK_ARMS[arm_id].request_preemption_policy == "sql"
        for arm_id in ("lru", "regret2_two")
    )
    assert BENCHMARK_ARMS["lru"].expert_roster == ()
    assert BENCHMARK_ARMS["regret2_two"].expert_roster == (
        "lru",
        "reuse_prefix",
    )
    assert (
        BENCHMARK_ARMS["regret2_preemption"].request_preemption_policy
        == "preemption"
    )
    assert BENCHMARK_ARMS["regret2_preemption"].expert_roster == (
        "lru",
        "reuse_prefix",
    )
    assert (
        BENCHMARK_ARMS["regret2_two"].regret2_loss_semantics
        == "continuous_prefix_v1"
    )
    assert BENCHMARK_ARMS["regret2_two"].prefix_closure_mode == "online"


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
    tampered["regret2_loss_semantics"] = (
        "physical_hit_cost_v3"
        if contract["regret2_loss_semantics"] != "physical_hit_cost_v3"
        else "recovery_cost_v2"
    )
    with pytest.raises(ValueError, match="arm field mismatch"):
        validate_bound_arm(arm_id, tampered)


def test_two_expert_arm_cannot_inherit_lru_result() -> None:
    with pytest.raises(ValueError, match="arm ID mismatch"):
        validate_bound_arm("regret2_two", _bound_contract("lru"))


def test_arm_contract_fields_are_compared_directly() -> None:
    contract = _bound_contract("regret2_two")
    contract["expected_recovery_mode"] = "online"

    with pytest.raises(ValueError, match="expected_recovery_mode"):
        validate_bound_arm("regret2_two", contract)


def test_preemption_candidate_matches_regret2_two_except_policy() -> None:
    baseline = arm_by_id("regret2_two")
    candidate = arm_by_id("regret2_preemption")

    assert candidate.arm_id != baseline.arm_id
    assert candidate.request_preemption_policy == "preemption"
    assert candidate.policy == baseline.policy
    assert (
        candidate.regret2_selection_semantics
        == baseline.regret2_selection_semantics
    )
    assert candidate.regret2_loss_semantics == baseline.regret2_loss_semantics
    assert candidate.expert_roster == baseline.expert_roster
    assert candidate.expected_recovery_mode == baseline.expected_recovery_mode
    assert candidate.prefix_closure_mode == baseline.prefix_closure_mode
    candidate.validate()


@pytest.mark.parametrize(
    ("arm_id", "changes"),
    (
        ("lru", {"regret2_loss_semantics": "physical_hit_cost_v3"}),
        ("regret2_two", {"expected_recovery_online_planner": "greedy"}),
        ("regret2_two", {"regret2_third_expert_prior": 0.01}),
        ("regret2_two", {"expected_recovery_online_risk_budget": 0.20}),
        ("regret2_two", {"prefix_closure_mode": "shadow"}),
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
