"""Low-frequency Linux resource sampling for an owned server process tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


_CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def _process_snapshot(root_pid: int) -> dict[str, Any]:
    processes: dict[int, tuple[int, float, int, int, int]] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            pid = int(stat_path.parent.name)
            stat = stat_path.read_text(encoding="utf-8")
            fields = stat[stat.rfind(")") + 2 :].split()
            ppid = int(fields[1])
            cpu_time = (int(fields[11]) + int(fields[12])) / _CLOCK_TICKS
            rss_bytes = int(fields[21]) * _PAGE_SIZE
            io_fields: dict[str, int] = {}
            for line in (
                (stat_path.parent / "io").read_text(encoding="utf-8").splitlines()
            ):
                name, value = line.split(":", 1)
                if name in {"read_bytes", "write_bytes"}:
                    io_fields[name] = int(value)
            processes[pid] = (
                ppid,
                cpu_time,
                rss_bytes,
                io_fields.get("read_bytes", 0),
                io_fields.get("write_bytes", 0),
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
            continue

    tree = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, values in processes.items():
            if pid not in tree and values[0] in tree:
                tree.add(pid)
                changed = True
    sampled = [processes[pid] for pid in tree if pid in processes]
    return {
        "available": bool(sampled),
        "pids": sorted(pid for pid in tree if pid in processes),
        "process_count": len(sampled),
        "cpu_time_s": sum(row[1] for row in sampled),
        "rss_bytes": sum(row[2] for row in sampled),
        "read_bytes": sum(row[3] for row in sampled),
        "write_bytes": sum(row[4] for row in sampled),
    }


def _gpu_memory_snapshot(process_pids: set[int]) -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {
            "available": False,
            "source": "unavailable",
            "memory_bytes": None,
            "process_count": 0,
        }
    try:
        result = subprocess.run(
            [
                executable,
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {
            "available": False,
            "source": "unavailable",
            "memory_bytes": None,
            "process_count": 0,
        }
    if result.returncode != 0:
        return {
            "available": False,
            "source": "unavailable",
            "memory_bytes": None,
            "process_count": 0,
        }
    memory_mib = 0.0
    matched: set[int] = set()
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            pid = int(fields[0])
            used_mib = float(fields[1])
        except ValueError:
            continue
        if pid in process_pids:
            matched.add(pid)
            memory_mib += used_mib
    return {
        "available": True,
        "source": "nvidia-smi-process-tree",
        "memory_bytes": int(memory_mib * 1024 * 1024),
        "process_count": len(matched),
    }


def collect_resource_snapshot(root_pid: int) -> dict[str, Any]:
    """Collect one host-visible resource snapshot for ``root_pid`` and children."""
    started = time.monotonic()
    process_tree = _process_snapshot(root_pid)
    gpu = _gpu_memory_snapshot(set(process_tree.pop("pids")))
    finished = time.monotonic()
    return {
        "monotonic_s": finished,
        "collection_s": finished - started,
        "process_tree": process_tree,
        "gpu_process_memory": gpu,
    }


class SystemMetricsSampler:
    """Sample a live server process tree and summarize its measurement window."""

    def __init__(self, server_pid: int, interval_s: float = 1.0):
        if interval_s <= 0:
            raise ValueError("resource sample interval must be positive")
        self.server_pid = server_pid
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.samples.append(collect_resource_snapshot(self.server_pid))
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.samples.append(collect_resource_snapshot(self.server_pid))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join()
        self.samples.append(collect_resource_snapshot(self.server_pid))
        first = self.samples[0]
        window_s = max(
            float(self.samples[-1]["monotonic_s"]) - float(first["monotonic_s"]),
            1e-9,
        )
        process_samples = [sample["process_tree"] for sample in self.samples]
        gpu_samples = [sample["gpu_process_memory"] for sample in self.samples]
        first_process = process_samples[0]
        cpu_time_s = max(
            0.0,
            max(float(sample["cpu_time_s"]) for sample in process_samples)
            - float(first_process["cpu_time_s"]),
        )
        rss_start = int(first_process["rss_bytes"])
        rss_peak = max(int(sample["rss_bytes"]) for sample in process_samples)
        read_start = int(first_process["read_bytes"])
        write_start = int(first_process["write_bytes"])
        gpu_available = [sample for sample in gpu_samples if sample["available"]]
        gpu_memory = [int(sample["memory_bytes"]) for sample in gpu_available]
        return {
            "schema_version": "saver.system-resources.v1",
            "sample_interval_s": self.interval_s,
            "sample_count": len(self.samples),
            "window_s": window_s,
            "process_tree": {
                "available": any(sample["available"] for sample in process_samples),
                "process_count_peak": max(
                    int(sample["process_count"]) for sample in process_samples
                ),
                "cpu_time_s": cpu_time_s,
                "cpu_cores_mean": cpu_time_s / window_s,
                "rss_start_bytes": rss_start,
                "rss_peak_bytes": rss_peak,
                "rss_delta_bytes": max(0, rss_peak - rss_start),
                "read_bytes": max(
                    0,
                    max(int(sample["read_bytes"]) for sample in process_samples)
                    - read_start,
                ),
                "write_bytes": max(
                    0,
                    max(int(sample["write_bytes"]) for sample in process_samples)
                    - write_start,
                ),
            },
            "gpu_process_memory": {
                "available": bool(gpu_available),
                "source": (
                    gpu_available[-1]["source"] if gpu_available else "unavailable"
                ),
                "process_count_peak": max(
                    (int(sample["process_count"]) for sample in gpu_available),
                    default=0,
                ),
                "memory_start_bytes": gpu_memory[0] if gpu_memory else None,
                "memory_peak_bytes": max(gpu_memory) if gpu_memory else None,
                "memory_delta_bytes": (
                    max(0, max(gpu_memory) - gpu_memory[0]) if gpu_memory else None
                ),
            },
            "sampler_collection_s": sum(
                float(sample["collection_s"]) for sample in self.samples
            ),
        }


__all__ = ["SystemMetricsSampler", "collect_resource_snapshot"]
