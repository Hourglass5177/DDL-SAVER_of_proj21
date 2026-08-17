from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.run_business_benchmark import (
    _execute_run,
    _native_command,
    parse_args,
)
from experiments.run_business_benchmark import (
    main as matrix_main,
)
from src.runtime.business_matrix import (
    MATRIX_ARMS,
    MATRIX_SCENARIOS,
    build_business_matrix_plan,
    write_or_validate_matrix_plan,
)

_RUNTIME_CONTRACT = {"logical_block_bytes": 256, "git_commit": "fixture"}


def test_full_registered_plan_is_exactly_ten_scenarios_by_ten_points_by_two_arms():
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=800,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
    )

    assert plan["scenario_order"] == list(MATRIX_SCENARIOS)
    assert plan["arm_order"] == list(MATRIX_ARMS)
    assert plan["reportable"] is True
    assert plan["complete_scorecard_matrix"] is True
    assert len(plan["working_set_sweep"]) == 10
    assert len(plan["runs"]) == 10 * 10 * 2
    assert len(
        {
            (run["scenario_id"], run["point_id"], run["arm_id"])
            for run in plan["runs"]
        }
    ) == len(plan["runs"])
    first_two = plan["runs"][:2]
    assert [run["arm_id"] for run in first_two] == list(MATRIX_ARMS)
    assert len({run["point_id"] for run in first_two}) == 1


def test_candidate_subset_requires_lru_first_and_smoke_is_not_reportable():
    with pytest.raises(ValueError, match="LRU first"):
        build_business_matrix_plan(
            tier_profile_id="tier-b16-g160-c192-s224",
            context_limit=8192,
            trace_request_count=800,
            pressure_intensity=1.0,
            runtime_contract=_RUNTIME_CONTRACT,
            scenario_ids=("longdoc",),
            arm_ids=("regret2_two",),
        )
    with pytest.raises(ValueError, match="LRU first"):
        build_business_matrix_plan(
            tier_profile_id="tier-b16-g160-c192-s224",
            context_limit=8192,
            trace_request_count=800,
            pressure_intensity=1.0,
            runtime_contract=_RUNTIME_CONTRACT,
            scenario_ids=("longdoc",),
            arm_ids=("regret2_two", "lru"),
        )

    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=160,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=("lru", "regret2_two"),
    )
    assert plan["reportable"] is False
    assert plan["complete_scorecard_matrix"] is False
    assert len(plan["runs"]) == 20


def test_preemption_candidate_is_opt_in_and_outside_formal_matrix(tmp_path: Path):
    assert MATRIX_ARMS == ("lru", "regret2_two")

    common = [
        "--model-path",
        str(tmp_path / "model"),
        "--output-root",
        str(tmp_path / "matrix"),
        "--tier-profile",
        "tier-b16-g160-c192-s224",
        "--context-limit",
        "8192",
        "--trace-request-count",
        "160",
        "--pressure-intensity",
        "1.0",
        "--logical-block-bytes",
        "256",
    ]
    default_args = parse_args(common)
    assert default_args.arms == MATRIX_ARMS

    candidate_args = parse_args(
        [
            *common,
            "--arm",
            "lru",
            "--arm",
            "regret2_preemption",
        ]
    )
    assert candidate_args.arms == ("lru", "regret2_preemption")

    plan = build_business_matrix_plan(
        tier_profile_id=candidate_args.tier_profile,
        context_limit=candidate_args.context_limit,
        trace_request_count=candidate_args.trace_request_count,
        pressure_intensity=candidate_args.pressure_intensity,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=candidate_args.arms,
    )
    assert plan["arm_order"] == ["lru", "regret2_preemption"]
    assert plan["complete_scorecard_matrix"] is False


def test_single_working_set_point_keeps_two_arms_but_is_not_a_scorecard():
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=800,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
        working_set_blocks=(160,),
    )

    assert plan["working_set_sweep"] == [160]
    assert plan["arm_order"] == list(MATRIX_ARMS)
    assert plan["complete_scorecard_matrix"] is False
    assert len(plan["runs"]) == len(MATRIX_SCENARIOS) * 2


def test_working_set_point_must_be_registered_for_the_tier():
    with pytest.raises(ValueError, match="registered ten-point sweep"):
        build_business_matrix_plan(
            tier_profile_id="tier-b16-g160-c192-s224",
            context_limit=8192,
            trace_request_count=160,
            pressure_intensity=1.0,
            runtime_contract=_RUNTIME_CONTRACT,
            working_set_blocks=(999,),
        )


def test_matrix_plan_is_immutable_on_resume(tmp_path: Path):
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=160,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=("lru",),
    )
    path = tmp_path / "matrix-plan.json"
    write_or_validate_matrix_plan(path, plan)
    write_or_validate_matrix_plan(path, plan)
    changed = json.loads(json.dumps(plan))
    changed["working_set_sweep"] = [352]
    changed["runtime_contract"]["logical_block_bytes"] = 512
    with pytest.raises(ValueError, match="differs"):
        write_or_validate_matrix_plan(path, changed)


def test_plan_only_cli_writes_no_execution_artifacts(tmp_path: Path, capsys):
    output = tmp_path / "matrix"
    assert matrix_main(
        [
            "--model-path",
            str(tmp_path / "unused-model"),
            "--output-root",
            str(output),
            "--catalog",
            "longdoc",
            "--arm",
            "lru",
            "--tier-profile",
            "tier-b16-g160-c192-s224",
            "--context-limit",
            "8192",
            "--trace-request-count",
            "160",
            "--pressure-intensity",
            "1.0",
            "--logical-block-bytes",
            "256",
            "--working-set-blocks",
            "160",
            "--working-set-blocks",
            "352",
            "--plan-only",
        ]
    ) == 0
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["complete_scorecard_matrix"] is False
    assert emitted["working_set_sweep"] == [160, 352]
    assert (output / "matrix-plan.json").is_file()
    assert not (output / "results").exists()
    assert not (output / ".scratch").exists()


def test_native_command_exposes_only_registered_runtime_controls(tmp_path: Path):
    args = parse_args(
        [
            "--model-path",
            str(tmp_path / "model"),
            "--output-root",
            str(tmp_path / "matrix"),
            "--tier-profile",
            "tier-b16-g160-c192-s224",
            "--context-limit",
            "8192",
            "--trace-request-count",
            "800",
            "--pressure-intensity",
            "1.0",
            "--logical-block-bytes",
            "256",
        ]
    )
    command = _native_command(
        args,
        trace_path=tmp_path / "trace.jsonl",
        manifest_path=tmp_path / "manifest.json",
        event_path=tmp_path / "events.jsonl",
        output_dir=tmp_path / "result",
        arm_id="regret2_two",
        reference_result=tmp_path / "lru" / "result.json",
    )

    assert command[1:3] == ["-m", "src.runtime.native_runner"]
    assert command[command.index("--arm") + 1] == "regret2_two"
    assert "--reference-result" in command
    assert "--policy" not in command
    assert "--request-rate" not in command
    assert "--server-arg" not in command


def test_unqualified_native_result_is_retained_as_last_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "matrix"
    scratch = root / ".scratch"
    scratch.mkdir(parents=True)
    run = {
        "scenario_id": "longdoc",
        "point_id": "point-1",
        "arm_id": "lru",
        "result_relative_path": "results/longdoc/point-1/lru/result.json",
    }

    def fake_run(command, **_kwargs):
        output = Path(command[command.index("--output-dir") + 1])
        (output / "result.json").write_text(
            json.dumps({"requests": {"failed": 1}}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("experiments.run_business_benchmark.subprocess.run", fake_run)
    args = SimpleNamespace(
        model_path=tmp_path / "model",
        logical_block_bytes=256,
        host="127.0.0.1",
        port=8000,
        served_model_name="saver-model",
        gpu_memory_utilization=0.9,
        startup_timeout=300.0,
    )
    with pytest.raises(RuntimeError, match="diagnostics retained"):
        _execute_run(
            args,
            root=root,
            scratch=scratch,
            run=run,
            trace_path=tmp_path / "trace.jsonl",
            manifest_path=tmp_path / "manifest.json",
            event_path=tmp_path / "events.jsonl",
            runtime_contract={},
        )

    failures = list((root / "failures").iterdir())
    assert len(failures) == 1
    assert json.loads((failures[0] / "result.json").read_text())["requests"][
        "failed"
    ] == 1
