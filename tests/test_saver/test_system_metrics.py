from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from src.runtime import system_metrics
from src.runtime.competition_metrics import fixed_point_summary


def test_sampler_measures_live_process_tree_without_model(monkeypatch) -> None:
    monkeypatch.setattr(
        system_metrics,
        "_gpu_memory_snapshot",
        lambda _pids: {
            "available": False,
            "source": "unavailable",
            "memory_bytes": None,
            "process_count": 0,
        },
    )
    child_code = (
        "import time\n"
        "payload = bytearray(8 * 1024 * 1024)\n"
        "end = time.monotonic() + 2\n"
        "while time.monotonic() < end:\n"
        "    sum(range(10000))\n"
    )
    owner_code = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        "time.sleep(2)\n"
        "child.wait()\n"
    )
    process = subprocess.Popen([sys.executable, "-c", owner_code])
    try:
        time.sleep(0.1)
        sampler = system_metrics.SystemMetricsSampler(process.pid, interval_s=0.05)
        sampler.start()
        time.sleep(0.3)
        resources = sampler.stop()
    finally:
        process.terminate()
        process.wait(timeout=5)

    tree = resources["process_tree"]
    assert resources["sample_count"] >= 2
    assert tree["available"] is True
    assert tree["process_count_peak"] >= 2
    assert tree["cpu_time_s"] > 0
    assert tree["rss_peak_bytes"] >= tree["rss_start_bytes"]
    assert tree["rss_peak_bytes"] > 8 * 1024 * 1024
    assert tree["read_bytes"] >= 0
    assert tree["write_bytes"] >= 0
    assert resources["gpu_process_memory"]["available"] is False


def test_sampler_reports_real_storage_footprint_without_following_links(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        system_metrics,
        "_gpu_memory_snapshot",
        lambda _pids: {
            "available": False,
            "source": "unavailable",
            "memory_bytes": None,
            "process_count": 0,
        },
    )
    storage = tmp_path / "ssd"
    storage.mkdir()
    (storage / "initial.bin").write_bytes(b"a" * 4096)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x" * (1024 * 1024))
    (storage / "outside-link").symlink_to(outside)

    sampler = system_metrics.SystemMetricsSampler(
        os.getpid(), interval_s=0.01, storage_root=storage
    )
    sampler.start()
    (storage / "grown.bin").write_bytes(b"b" * 8192)
    time.sleep(0.04)
    resources = sampler.stop()

    footprint = resources["storage_footprint"]
    assert resources["schema_version"] == "saver.system-resources.v2"
    assert footprint["available"] is True
    assert footprint["measurement_complete"] is True
    assert footprint["source"] == "recursive-lstat-st_blocks"
    assert footprint["peak_kind"] == "sampled"
    assert footprint["allocated_peak_bytes"] >= footprint["allocated_start_bytes"]
    assert footprint["apparent_peak_bytes"] >= 4096 + 8192
    assert footprint["file_count_peak"] == 2
    assert footprint["symlink_count_peak"] == 1
    assert footprint["mount_point"]


def test_fixed_point_summary_reports_resource_deltas() -> None:
    def result(cpu: float, rss: int, gpu: int) -> dict:
        return {
            "requests": {
                "failed": 0,
                "request_throughput": 3.0,
                "total_token_throughput": 100.0,
            },
            "physical_prefix_reuse": {
                "valid": True,
                "continuous_reused_tokens": 100,
                "continuous_reuse_rate": 0.5,
            },
            "output_comparison": {"all_match": True},
            "resources": {
                "process_tree": {
                    "cpu_time_s": cpu,
                    "cpu_cores_mean": cpu / 2,
                    "rss_peak_bytes": rss,
                    "read_bytes": 10,
                    "write_bytes": 20,
                },
                "gpu_process_memory": {"memory_peak_bytes": gpu},
            },
        }

    summary = fixed_point_summary(result(4.0, 100, 200), result(3.0, 110, 190))
    assert summary["resources"]["cpu_time_s"]["delta"] == -1.0
    assert summary["resources"]["rss_peak_bytes"]["delta"] == 10
    assert summary["resources"]["gpu_memory_peak_bytes"]["delta"] == -10
