import json
import os

from src.integration.vllm.metrics import SAVERMetricsCollector
from src.runtime.saver_bench import _collect_saver_internals, _collect_system_metrics
from src.saver.telemetry.metrics_collector import SAVERMetrics


def test_internal_metrics_dump_is_run_scoped_and_atomic(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "metrics.json"
    monkeypatch.setenv("SAVER_RUN_ID", "run-current")
    monkeypatch.setenv("SAVER_METRICS_PATH", str(path))
    monkeypatch.setenv("SAVER_GIT_COMMIT", "abc123")
    monkeypatch.setenv("SAVER_GIT_DIRTY", "0")
    monkeypatch.setenv("SAVER_MODEL_ID", "model-under-test")
    monkeypatch.setenv("SAVER_SERVER_PORT", "18910")
    SAVERMetrics.reset()
    SAVERMetrics.record_external_hit(16)

    assert SAVERMetrics.dump_to_file()
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "saver.internal_metrics.v2"
    assert payload["run_id"] == "run-current"
    assert payload["writer_pid"] == os.getpid()
    assert payload["git_commit"] == "abc123"
    assert payload["git_dirty"] is False
    assert payload["model_id"] == "model-under-test"
    assert payload["server_port"] == 18910
    assert SAVERMetrics.load_from_file(expected_run_id="run-current") == payload
    assert SAVERMetrics.load_from_file(expected_run_id="stale-run") == {}
    assert list(path.parent.glob("*.tmp.*")) == []


def test_benchmark_reader_does_not_fallback_to_wrong_run(tmp_path, monkeypatch):
    path = tmp_path / "metrics.json"
    monkeypatch.setenv("SAVER_RUN_ID", "old-run")
    SAVERMetrics.reset()
    SAVERMetrics.record_save("k0", "layer.0", 8)
    assert SAVERMetrics.dump_to_file(str(path))

    metrics = _collect_saver_internals(str(path), "new-run")

    assert metrics["save_count"] == 0
    assert metrics["metrics_run_id"] == ""


def test_latency_difference_is_not_reported_as_physical_cache_hit(tmp_path):
    collector = SAVERMetricsCollector(tmp_path, max_gpu_tokens=100)
    collector.record_request("cold", 100, 10, 0, 1.0, 1.2, is_warm=False)
    collector.record_request("warm", 100, 10, 0, 0.1, 0.2, is_warm=True)

    report = collector.compute()

    assert report.cache_hit_rate == 0
    assert report.cache_hit_rate_warm == 0
    assert report.cache_hit_metric_source == "api_cached_tokens"
    assert report.context_extension_factor is None


def test_system_metrics_cover_current_process_tree():
    metrics = _collect_system_metrics(os.getpid())

    assert metrics["cpu_rss_mb"] > 0
    assert metrics["sampled_process_count"] >= 1
    assert metrics["process_read_bytes"] >= 0
    assert metrics["process_write_bytes"] >= 0
