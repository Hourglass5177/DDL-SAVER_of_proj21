"""Registered 8+2 native matrix planning and direct resume validation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from experiments.workload_generation import (
    BUSINESS_GUARDRAIL_IDS,
    BUSINESS_SCENARIO_IDS,
    BUSINESS_WORKLOAD_CATALOG,
    TIER_PROFILE_REGISTRY,
    WORKING_SET_SWEEP_REGISTRY,
    build_business_workload,
)

from .benchmark_arms import BENCHMARK_ARMS, validate_bound_arm
from .scenario_scorecard import NativeResult

MATRIX_PLAN_SCHEMA_VERSION = "saver.business-matrix-plan.v3"
MATRIX_SCENARIOS = (*BUSINESS_SCENARIO_IDS, *BUSINESS_GUARDRAIL_IDS)
MATRIX_ARMS = ("lru", "regret2_two", "regret2_three")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _working_set_sweep(tier_profile_id: str) -> tuple[int, ...]:
    values = tuple(
        point.working_set_blocks
        for point in WORKING_SET_SWEEP_REGISTRY.values()
        if point.tier_profile_id == tier_profile_id
    )
    if len(values) != 10 or values != tuple(sorted(set(values))):
        raise ValueError("registered matrix requires one ordered ten-point sweep")
    return values


def _select_working_set_sweep(
    registered_sweep: tuple[int, ...],
    working_set_blocks: Sequence[int] | None,
) -> tuple[int, ...]:
    if working_set_blocks is None:
        return registered_sweep
    requested = tuple(working_set_blocks)
    if (
        not requested
        or len(requested) != len(set(requested))
        or any(value not in registered_sweep for value in requested)
    ):
        raise ValueError(
            "working-set blocks must be a unique non-empty subset of the "
            "registered ten-point sweep"
        )
    return tuple(value for value in registered_sweep if value in requested)


def build_business_matrix_plan(
    *,
    tier_profile_id: str,
    context_limit: int,
    trace_request_count: int,
    pressure_intensity: float,
    runtime_contract: Mapping[str, Any],
    scenario_ids: Sequence[str] = MATRIX_SCENARIOS,
    arm_ids: Sequence[str] = MATRIX_ARMS,
    working_set_blocks: Sequence[int] | None = None,
) -> dict[str, Any]:
    scenarios = tuple(scenario_ids)
    arms = tuple(arm_ids)
    if (
        not scenarios
        or len(scenarios) != len(set(scenarios))
        or any(scenario not in BUSINESS_WORKLOAD_CATALOG for scenario in scenarios)
    ):
        raise ValueError("matrix scenarios must be unique registered workloads")
    if (
        not arms
        or len(arms) != len(set(arms))
        or any(arm not in BENCHMARK_ARMS for arm in arms)
        or arms[0] != "lru"
    ):
        raise ValueError("matrix arms must be registered with LRU first")
    if tier_profile_id not in TIER_PROFILE_REGISTRY:
        raise ValueError("matrix tier profile is not registered")
    runtime = dict(runtime_contract)
    if not runtime:
        raise ValueError("matrix runtime contract is required")
    registered_sweep = _working_set_sweep(tier_profile_id)
    sweep = _select_working_set_sweep(registered_sweep, working_set_blocks)
    runs: list[dict[str, Any]] = []
    for scenario_id in scenarios:
        for selected_blocks in sweep:
            point = build_business_workload(
                scenario_id,
                tier_profile_id=tier_profile_id,
                working_set_blocks=selected_blocks,
                context_limit=context_limit,
                trace_request_count=trace_request_count,
                pressure_intensity=pressure_intensity,
            )
            selection = point.business_workload.selection
            selection_payload = {
                "tier_profile_id": selection.tier_profile_id,
                "working_set_blocks": selection.working_set_blocks,
                "context_limit": selection.context_limit,
                "trace_request_count": selection.trace_request_count,
                "pressure_intensity": selection.pressure_intensity,
            }
            for arm_id in arms:
                runs.append(
                    {
                        "scenario_id": scenario_id,
                        "point_id": point.point_id,
                        "arm_id": arm_id,
                        "axis_selection": selection_payload,
                        "result_relative_path": (
                            f"results/{scenario_id}/{point.point_id}/{arm_id}/result.json"
                        ),
                    }
                )
    return {
        "schema_version": MATRIX_PLAN_SCHEMA_VERSION,
        "suite_id": "ddl-saver-business-workloads-8-plus-2.v3",
        "scenario_order": list(scenarios),
        "arm_order": list(arms),
        "selection_dimensions": {
            "tier_profile_id": tier_profile_id,
            "context_limit": context_limit,
            "trace_request_count": trace_request_count,
            "pressure_intensity": pressure_intensity,
        },
        "runtime_contract": runtime,
        "working_set_sweep": list(sweep),
        "reportable": trace_request_count >= 800,
        "complete_scorecard_matrix": (
            scenarios == MATRIX_SCENARIOS
            and arms == MATRIX_ARMS
            and sweep == registered_sweep
            and trace_request_count >= 800
        ),
        "runs": runs,
    }


def write_or_validate_matrix_plan(path: Path, plan: Mapping[str, Any]) -> None:
    if path.exists():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed != plan:
            raise ValueError("existing matrix plan differs from the requested plan")
        return
    _atomic_json(path, plan)


def validate_matrix_run(
    *,
    root: Path,
    run: Mapping[str, Any],
    runtime_contract: Mapping[str, Any],
) -> NativeResult:
    result_path = root / str(run["result_relative_path"])
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise TypeError("native matrix result is invalid")
    run_contract = result.get("run_contract")
    workload = result.get("workload_contract")
    registered = result.get("registered_workload")
    run_profile = result.get("run_profile")
    if (
        not isinstance(run_contract, Mapping)
        or not isinstance(workload, Mapping)
        or not isinstance(registered, Mapping)
        or not isinstance(run_profile, Mapping)
        or result.get("arm_id") != run.get("arm_id")
        or run_contract.get("benchmark_arm_id") != run.get("arm_id")
        or run_contract.get("scenario_id") != run.get("scenario_id")
        or run_contract.get("point_id") != run.get("point_id")
        or run_contract.get("axis_selection") != run.get("axis_selection")
        or workload.get("catalog_id") != run.get("scenario_id")
        or workload.get("axis_selection") != run.get("axis_selection")
        or registered.get("scenario_id") != run.get("scenario_id")
        or registered.get("point_id") != run.get("point_id")
        or any(
            run_profile.get(field) != value
            for field, value in runtime_contract.items()
        )
    ):
        raise ValueError("native matrix result fields differ from the plan")
    validate_bound_arm(str(run["arm_id"]), run_contract)
    if (
        result.get("requests", {}).get("failed") != 0
        or result.get("event_barrier", {}).get("valid") is not True
        or result.get("server_process_identity", {}).get("valid") is not True
    ):
        raise ValueError("native matrix result did not complete successfully")
    return NativeResult(result_path)


__all__ = [
    "MATRIX_ARMS",
    "MATRIX_PLAN_SCHEMA_VERSION",
    "MATRIX_SCENARIOS",
    "build_business_matrix_plan",
    "validate_matrix_run",
    "write_or_validate_matrix_plan",
]
