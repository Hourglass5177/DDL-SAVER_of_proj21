from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.run_business_benchmark import (
    _execute_run,
    _native_command,
    _print_live_result,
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


def test_live_result_is_printed_as_readable_chinese_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = {
        "requests": {"successful": 160, "total": 160, "duration_s": 12.5},
        "scored_requests": {"total_token_throughput": 4321.0},
        "scored_physical_prefix_reuse": {
            "continuous_reuse_rate": 0.75,
            "continuous_reused_tokens": 750,
            "eligible_tokens": 1000,
        },
        "request_performance": {"ttft_s": {"mean": 0.0123}},
        "resources": {
            "process_tree": {"cpu_cores_mean": 1.5, "rss_peak_bytes": 2 * 1024**3},
            "gpu_process_memory": {"memory_peak_bytes": 8 * 1024**3},
            "storage_footprint": {"allocated_peak_bytes": 512 * 1024**2},
        },
    }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result), encoding="utf-8")

    _print_live_result(path)

    output = capsys.readouterr().out
    assert "SAVER 演示结果" in output
    assert "连续物理命中率    75.00%" in output
    assert "计分区间吞吐量    4321.0 词元/秒" in output
    assert "平均首词元延迟    12.30 毫秒" in output


def test_full_registered_plan_is_ten_progressive_scenarios_by_four_systems():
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
    assert plan["capacity_axis"] == "progressive_scored_windows"
    assert plan["maximum_working_set_blocks"] == 704
    assert len(plan["runs"]) == 10 * 4
    assert len(
        {
            (run["scenario_id"], run["point_id"], run["arm_id"])
            for run in plan["runs"]
        }
    ) == len(plan["runs"])
    first_four = plan["runs"][:4]
    assert [run["arm_id"] for run in first_four] == list(MATRIX_ARMS)
    assert len({run["point_id"] for run in first_four}) == 1


def test_subset_preserves_requested_order_and_smoke_is_not_reportable():
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=160,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=("saver", "native"),
    )
    assert plan["reportable"] is False
    assert plan["complete_scorecard_matrix"] is False
    assert plan["arm_order"] == ["saver", "native"]
    assert len(plan["runs"]) == 2


def test_formal_matrix_uses_four_systems(tmp_path: Path):
    assert MATRIX_ARMS == ("saver", "lmcache", "native", "vllm_apc")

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
            "native",
            "--arm",
            "saver",
        ]
    )
    assert candidate_args.arms == ("native", "saver")

    plan = build_business_matrix_plan(
        tier_profile_id=candidate_args.tier_profile,
        context_limit=candidate_args.context_limit,
        trace_request_count=candidate_args.trace_request_count,
        pressure_intensity=candidate_args.pressure_intensity,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=candidate_args.arms,
    )
    assert plan["arm_order"] == ["native", "saver"]
    assert plan["complete_scorecard_matrix"] is False


def test_progressive_plan_has_one_run_per_system():
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=800,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
    )

    assert plan["maximum_working_set_blocks"] == 704
    assert plan["arm_order"] == list(MATRIX_ARMS)
    assert plan["complete_scorecard_matrix"] is True
    assert len(plan["runs"]) == len(MATRIX_SCENARIOS) * 4


def test_matrix_plan_is_immutable_on_resume(tmp_path: Path):
    plan = build_business_matrix_plan(
        tier_profile_id="tier-b16-g160-c192-s224",
        context_limit=8192,
        trace_request_count=160,
        pressure_intensity=1.0,
        runtime_contract=_RUNTIME_CONTRACT,
        scenario_ids=("longdoc",),
        arm_ids=("native",),
    )
    path = tmp_path / "matrix-plan.json"
    write_or_validate_matrix_plan(path, plan)
    write_or_validate_matrix_plan(path, plan)
    changed = json.loads(json.dumps(plan))
    changed["maximum_working_set_blocks"] = 592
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
            "native",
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
            "--plan-only",
        ]
    ) == 0
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["complete_scorecard_matrix"] is False
    assert emitted["capacity_axis"] == "progressive_scored_windows"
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
        arm_id="saver",
        reference_result=tmp_path / "native" / "result.json",
    )

    assert command[1:3] == ["-m", "src.runtime.native_runner"]
    assert command[command.index("--arm") + 1] == "saver"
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
        "arm_id": "native",
        "result_relative_path": "results/longdoc/point-1/native/result.json",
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
        live_progress=False,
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
