from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import demo_cli
from src.runtime.result_display import render_result


def test_plan_uses_requested_count_and_forwards_registered_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo_cli.main([
        "plan", "--model-path", str(tmp_path / "model"),
        "--output-root", str(tmp_path / "runs"),
        "--catalog", "multi-doc-rag", "--arm", "vllm_apc",
        "--trace-request-count", "800",
    ]) == 0
    output = capsys.readouterr().out
    assert "800 请求，正式可报告规模" in output
    assert "--catalog multi-doc-rag --arm vllm_apc" in output
    assert "--trace-request-count 800" in output
    assert "--plan-only" in output


def test_run_forwards_status_and_live_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def fake_call(command: list[str]) -> int:
        seen.append(command)
        return 17

    monkeypatch.setattr(demo_cli.subprocess, "call", fake_call)
    assert demo_cli.main([
        "run", "--model-path", str(tmp_path / "model"),
        "--output-root", str(tmp_path / "runs"),
        "--max-runs", "2",
    ]) == 17
    assert seen[0][1:3] == ["-m", "experiments.run_business_benchmark"]
    assert seen[0][-3:] == ["--max-runs", "2", "--live-progress"]


def test_report_result_handles_undefined_hit_and_unavailable_resources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run"
    path.mkdir()
    (path / "result.json").write_text(json.dumps({
        "requests": {"successful": 800, "total": 800, "duration_s": 12},
        "scored_requests": {"total_token_throughput": 252.1},
        "scored_physical_prefix_reuse": {
            "continuous_reuse_rate": None, "eligible_tokens": 0,
            "continuous_reused_tokens": 0,
        },
        "request_performance": {"ttft_s": {"mean": 0.01457}},
        "resources": {"process_tree": {"cpu_cores_mean": None,
                                     "rss_peak_bytes": None},
                      "gpu_process_memory": {"memory_peak_bytes": None},
                      "storage_footprint": {"allocated_peak_bytes": 0}},
    }), encoding="utf-8")
    assert demo_cli.main(["report", "--result", str(path)]) == 0
    output = capsys.readouterr().out
    assert "连续物理命中率    N/A" in output
    assert "峰值显存          N/A" in output
    assert "峰值固态硬盘占用  0.00 GiB" in output
    assert "252.1 词元/秒（成功请求）" in output
    assert "14.57 毫秒（全部正式请求" in output
    assert render_result(path / "result.json") == render_result(path)


def test_report_summary_filters_scene_and_keeps_all_four_na(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({
        "scenario_order": ["longdoc", "long-chat"],
        "guardrail_order": [],
        "scenarios": {
            "longdoc": {"short_label": "LongDoc", "systems": {}},
            "long-chat": {"short_label": "Long chat", "systems": {
                "saver": {"status": "qualified", "successful_requests": 800,
                          "scored_requests": 560, "cache_hit_rate": .44,
                          "throughput_tokens_per_second": 8000,
                          "mean_ttft_ms": 8177, "effective_context_factor": .932},
                "lmcache": {"status": "N/A"},
                "native": {"status": "qualified", "cache_hit_rate": 0},
                "vllm_apc": {"status": "qualified", "cache_hit_rate": .59},
            }},
        },
    }), encoding="utf-8")
    assert demo_cli.main(["report", "--summary", str(path), "--catalog", "long-chat"]) == 0
    output = capsys.readouterr().out
    assert "Long chat（long-chat）" in output
    assert "LongDoc" not in output
    assert all(arm in output for arm in ("saver", "lmcache", "native", "vllm_apc"))
    assert "lmcache    N/A" in output
    assert "0.00%" in output
    assert "无跨场景平均" in output


def test_report_errors_without_model_or_gpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        demo_cli._parser().parse_args(["report"])
    assert error.value.code == 2
    assert demo_cli.main(["report", "--summary", str(tmp_path / "missing.json")]) == 2
    assert "无法读取结果文件" in capsys.readouterr().err
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"scenarios": {"longdoc": {"systems": {}}}}), encoding="utf-8")
    assert demo_cli.main(["report", "--summary", str(path), "--catalog", "unknown"]) == 2
    assert "可选：longdoc" in capsys.readouterr().err
