import json
import os
import time

import pytest

from src.integration.vllm.metrics import SAVERMetricsCollector
from src.runtime.saver_bench import (
    _combine_lmcache_snapshots,
    _collect_saver_internals,
    _collect_system_metrics,
    _SystemMetricsSampler,
    _delta_lmcache_metrics,
    _merge_all_metrics,
    _parse_lmcache_prometheus,
)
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
    collector.record_request(
        "cold", 100, 10, 0, 1.0, 1.2, is_warm=False, metric_role="cold"
    )
    collector.record_request(
        "warm", 100, 10, 0, 0.1, 0.2,
        is_warm=True, metric_role="recovery",
    )

    report = collector.compute()

    assert report.cache_hit_rate == 0
    assert report.cache_hit_rate_warm == 0
    assert report.cache_hit_metric_source == "api_cached_tokens"
    assert report.context_extension_factor is None


def test_missing_latency_and_cache_denominator_are_null_not_zero(tmp_path):
    report = SAVERMetricsCollector(tmp_path).compute()

    assert report.cache_hit_rate is None
    assert report.cache_hit_valid is False
    assert report.avg_ttft_cold_ms is None
    assert report.avg_ttft_warm_ms is None
    assert report.avg_ttft_ratio is None


def test_throughput_window_counts_reference_but_latency_roles_stay_separate(tmp_path):
    collector = SAVERMetricsCollector(tmp_path)
    collector.record_request(
        "cold", 100, 10, 0, 0.10, 0.20, phase="warmup", metric_role="cold"
    )
    collector.record_request(
        "ref", 100, 10, 100, 0.01, 0.02,
        phase="reference", metric_role="gpu_reference",
    )
    collector.record_request(
        "recovery", 100, 10, 0, 0.03, 0.04, is_warm=True,
        phase="recovery", metric_role="recovery",
    )
    collector._start_ns = 1_000_000_000
    collector._stop_ns = 2_000_000_000

    report = collector.compute()

    assert report.total_prompt_tokens == 300
    assert report.total_completion_tokens == 30
    assert report.throughput_tok_s == 330.0
    assert report.output_throughput_tok_s == 30.0
    assert report.request_throughput_rps == 3.0
    assert report.throughput_ratio is None
    assert report.avg_ttft_cold_ms == 100.0
    assert report.avg_ttft_warm_ms == 30.0
    assert report.latency_by_phase["reference"]["metric_role"] == "gpu_reference"


def test_external_hit_rate_rejects_bad_denominator_and_warm_attribution(tmp_path):
    collector = SAVERMetricsCollector(tmp_path)
    collector.record_request(
        "recovery", 16, 1, 0, 0.01, 0.02,
        is_warm=True, phase="recovery", metric_role="recovery",
    )
    report = collector.compute()
    saver = {
        "metrics_schema_version": 3,
        "external_hit_tokens": 32,
        "tier_latency_us": {"cpu_to_gpu_complete": {"mean": 100.0}},
        "ssd_phase_latency_us": {
            "ssd_store_complete": {"write_us": {"mean": 50.0}}
        },
        "ssd_durability_counts": {"run": 2},
    }

    merged = _merge_all_metrics(
        report, {}, {}, saver, {}, 0.0, num_success=1, num_errors=0
    )

    assert merged.cache_hit_metric_source == "saver_external_hit_tokens"
    assert merged.cache_hit_tokens == 32
    assert merged.cache_eligible_tokens == 16
    assert merged.cache_hit_rate is None
    assert merged.cache_hit_rate_warm is None
    assert merged.cache_hit_valid is False
    assert "exceeds" in merged.cache_hit_invalid_reason
    assert merged.saver_tier_latency_us == saver["tier_latency_us"]
    assert merged.saver_ssd_phase_latency_us == saver["ssd_phase_latency_us"]
    assert merged.saver_ssd_durability_counts == saver["ssd_durability_counts"]


def test_lmcache_hit_rate_is_unavailable_without_physical_counter(tmp_path):
    collector = SAVERMetricsCollector(tmp_path)
    collector.record_request(
        "recovery", 64, 1, 0, 0.01, 0.02,
        is_warm=True, phase="recovery", metric_role="recovery",
    )

    merged = _merge_all_metrics(
        collector.compute(), {}, {}, {}, {}, 0.0,
        num_success=1, num_errors=0, connector_mode="lmcache-cpu",
    )

    assert merged.cache_hit_rate is None
    assert merged.cache_hit_rate_warm is None
    assert merged.cache_hit_valid is False
    assert merged.cache_hit_metric_source == (
        "unavailable_lmcache_physical_token_counter"
    )


def test_lmcache_prometheus_delta_provides_physical_hit_rate(tmp_path):
    before = _parse_lmcache_prometheus(
        """
# TYPE lmcache:num_hit_tokens counter
lmcache:num_hit_tokens_total{worker=\"0\"} 64
lmcache:num_requested_tokens_total{worker=\"0\"} 128
lmcache:time_to_retrieve_count{worker=\"0\"} 2
lmcache:time_to_retrieve_sum{worker=\"0\"} 0.02
"""
    )
    after = _parse_lmcache_prometheus(
        """
# TYPE lmcache:num_hit_tokens counter
lmcache:num_hit_tokens_total{worker=\"0\"} 160
lmcache:num_requested_tokens_total{worker=\"0\"} 256
lmcache:time_to_retrieve_count{worker=\"0\"} 5
lmcache:time_to_retrieve_sum{worker=\"0\"} 0.05
"""
    )
    delta = _delta_lmcache_metrics(before, after)
    assert delta["available"] is True
    assert delta["hit_tokens"] == 96
    assert delta["requested_tokens"] == 128
    assert delta["retrieve_count"] == 3
    assert delta["retrieve_mean_latency_us"] == pytest.approx(10_000)

    collector = SAVERMetricsCollector(tmp_path)
    collector.record_request(
        "recovery", 192, 1, 0, 0.01, 0.02,
        is_warm=True, metric_role="recovery",
    )
    merged = _merge_all_metrics(
        collector.compute(), {}, {}, {}, {}, 0.0,
        num_success=1, num_errors=0, connector_mode="lmcache-cpu",
        lmcache_int=delta,
    )
    assert merged.cache_hit_metric_source == "lmcache_physical_retrieved_tokens"
    assert merged.cache_hit_tokens == 96
    assert merged.cache_hit_rate == 0.5
    assert merged.cache_hit_valid is True


def test_lmcache_role_registries_use_fieldwise_max_without_double_counting():
    scheduler = {
        "available": True,
        "port": 19910,
        "hit_tokens": 64.0,
        "retrieve_count": 0.0,
    }
    worker = {
        "available": True,
        "port": 19911,
        "hit_tokens": 0.0,
        "retrieve_count": 2.0,
    }

    combined = _combine_lmcache_snapshots([scheduler, worker], [])

    assert combined["selected_port"] is None
    assert combined["available_ports"] == [19910, 19911]
    assert combined["hit_tokens"] == 64.0
    assert combined["retrieve_count"] == 2.0
    assert combined["field_ports"]["hit_tokens"] == 19910
    assert combined["field_ports"]["retrieve_count"] == 19911


def test_system_metrics_cover_current_process_tree():
    metrics = _collect_system_metrics(os.getpid())

    assert metrics["cpu_rss_mb"] > 0
    assert metrics["sampled_process_count"] >= 1
    assert metrics["process_read_bytes"] >= 0
    assert metrics["process_write_bytes"] >= 0
    assert metrics["cpu_capacity_cores"] > 0


def test_system_metrics_sampler_reports_distribution_and_normalized_cpu(monkeypatch):
    counter = {"value": 0}

    def sample(_pid):
        counter["value"] += 1
        value = counter["value"]
        return {
            "cpu_rss_mb": 100 + value,
            "cpu_time_s": value * 0.01,
            "process_read_bytes": value * 100,
            "process_write_bytes": value * 50,
            "sampled_process_count": 2,
            "cpu_capacity_cores": 2.0,
            "gpu_allocated_mb": 200 + value,
            "gpu_metric_source": "nvml-process-tree",
        }

    monkeypatch.setattr("src.runtime.saver_bench._collect_system_metrics", sample)
    sampler = _SystemMetricsSampler(os.getpid(), interval_s=0.002)
    sampler.start()
    time.sleep(0.012)
    result = sampler.stop()

    assert result["valid"] is True
    assert result["sample_count"] >= 3
    assert result["cpu_core_seconds"] > 0
    assert result["cpu_pct_p50"] is not None
    assert result["cpu_pct_p95"] is not None
    assert result["cpu_capacity_cores"] == 2.0
    assert result["cpu_pct_normalized"] >= 0
    assert result["cpu_rss_delta_mb"] > 0
    assert result["gpu_mem_delta_mb"] > 0
    assert result["sampler_collection_time_s"] >= 0
    assert 0 <= result["sampler_duty_fraction"] <= 1
