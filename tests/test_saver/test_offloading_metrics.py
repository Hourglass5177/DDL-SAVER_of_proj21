import json

from src.integration.vllm.offloading.metrics import OffloadMetrics, aggregate_metrics


def test_aggregate_metrics_is_run_scoped_and_counts_success_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SAVER_GIT_COMMIT", "abc123")
    monkeypatch.setenv("SAVER_GIT_DIRTY", "0")
    monkeypatch.setenv("SAVER_MODEL_ID", "model/unit")
    monkeypatch.setenv("SAVER_SERVER_PORT", "18910")
    current = OffloadMetrics(str(tmp_path), "run-current", "worker-r0")
    current.record(
        "cpu_to_gpu_complete", success=True, blocks=2, tokens=32, bytes=4096
    )
    current.record(
        "cpu_to_gpu_complete", success=False, blocks=3, tokens=48, bytes=6144
    )
    current.record("admission", accepted=True)
    current.record("external_lookup", ready=True, blocks=1, tokens=16)
    stale = OffloadMetrics(str(tmp_path), "run-stale", "worker-r0")
    stale.record(
        "cpu_to_gpu_complete", success=True, blocks=9, tokens=144, bytes=9999
    )

    result = aggregate_metrics(tmp_path, "run-current")

    assert result["load_count"] == 2
    assert result["external_hit_tokens"] == 32
    assert result["load_errors"] == 1
    assert result["external_ready_count"] == 1
    assert result["external_ready_tokens"] == 16
    assert result["external_lookup_count"] == 1
    assert result["external_lookup_positive_count"] == 1
    assert result["admission_accepts"] == 1
    assert result["metrics_git_commit"] == "abc123"
    assert result["metrics_git_dirty"] is False
    assert result["metrics_model_id"] == "model/unit"
    assert result["metrics_server_port"] == 18910


def test_aggregate_metrics_ignores_invalid_and_wrong_run_lines(tmp_path):
    path = tmp_path / "run-a.scheduler.p1.jsonl"
    path.write_text(
        "not-json\n"
        + json.dumps({"run_id": "run-b", "event": "external_lookup", "blocks": 8})
        + "\n",
        encoding="utf-8",
    )

    result = aggregate_metrics(tmp_path, "run-a")

    assert result["external_ready_count"] == 0
