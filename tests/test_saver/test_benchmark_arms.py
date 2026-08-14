from __future__ import annotations

import copy
import re
from dataclasses import replace

import pytest

from src.runtime.benchmark_arms import (
    ARM_RUN_FIELDS,
    BENCHMARK_ARMS,
    arm_by_id,
    reject_free_form_server_args,
    validate_bound_arm,
)


def _bound_contract(arm_id: str) -> dict[str, object]:
    arm = arm_by_id(arm_id)
    contract = arm.contract()
    return {
        "benchmark_arm_id": arm.arm_id,
        "benchmark_arm_digest": arm.digest,
        **{field: contract[field] for field in ARM_RUN_FIELDS},
    }


def test_registry_contains_exact_three_formal_arms() -> None:
    assert tuple(BENCHMARK_ARMS) == ("lru", "regret2_two", "regret2_three")
    assert BENCHMARK_ARMS["lru"].expert_roster == ()
    assert BENCHMARK_ARMS["regret2_two"].expert_roster == (
        "lru",
        "reuse_prefix",
    )
    assert BENCHMARK_ARMS["regret2_three"].expert_roster[-1] == (
        "expected_recovery_cost"
    )


@pytest.mark.parametrize("arm_id", tuple(BENCHMARK_ARMS))
def test_arm_digest_and_native_arguments_are_complete(arm_id: str) -> None:
    arm = arm_by_id(arm_id)

    assert re.fullmatch(r"[0-9a-f]{64}", arm.digest)
    arguments = arm.native_arguments()
    assert arguments[arguments.index("--policy") + 1] == arm.policy
    assert (
        arguments[arguments.index("--prefix-closure-mode") + 1]
        == arm.prefix_closure_mode
    )


@pytest.mark.parametrize("arm_id", tuple(BENCHMARK_ARMS))
def test_bound_arm_accepts_only_exact_native_evidence(arm_id: str) -> None:
    contract = _bound_contract(arm_id)
    validate_bound_arm(arm_id, contract)

    tampered = copy.deepcopy(contract)
    tampered["regret2_loss_semantics"] = "physical_hit_cost_v3"
    if arm_id == "regret2_three":
        tampered["regret2_loss_semantics"] = "recovery_cost_v2"
    with pytest.raises(ValueError, match="arm field mismatch"):
        validate_bound_arm(arm_id, tampered)


def test_nominal_two_expert_cannot_inherit_three_expert_result() -> None:
    with pytest.raises(ValueError, match="arm ID mismatch"):
        validate_bound_arm("regret2_two", _bound_contract("regret2_three"))


def test_arm_digest_is_not_a_substitute_for_actual_field_validation() -> None:
    contract = _bound_contract("regret2_two")
    contract["expected_recovery_mode"] = "online"

    with pytest.raises(ValueError, match="expected_recovery_mode"):
        validate_bound_arm("regret2_two", contract)


def test_business_benchmark_rejects_all_free_form_server_args() -> None:
    reject_free_form_server_args(())
    with pytest.raises(ValueError, match="forbids free-form"):
        reject_free_form_server_args(("--kv-transfer-config={}",))


@pytest.mark.parametrize(
    ("arm_id", "changes"),
    (
        ("lru", {"regret2_loss_semantics": "physical_hit_cost_v3"}),
        ("regret2_two", {"expected_recovery_online_planner": "greedy"}),
        ("regret2_three", {"regret2_third_expert_prior": 0.01}),
        ("regret2_three", {"expected_recovery_online_risk_budget": 0.20}),
        ("regret2_three", {"prefix_closure_mode": "off"}),
    ),
)
def test_arm_id_has_one_unique_registered_contract(
    arm_id: str,
    changes: dict[str, object],
) -> None:
    forged = replace(arm_by_id(arm_id), **changes)

    with pytest.raises(ValueError, match="unique registered contract"):
        forged.validate()
