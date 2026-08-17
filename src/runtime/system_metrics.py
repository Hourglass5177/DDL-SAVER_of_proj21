"""Low-frequency Linux resource sampling for an owned server process tree."""

from __future__ import annotations

import math
import os
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

_CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def _unescape_mount_field(value: str) -> str:
    for encoded, decoded in (
        ("\\040", " "),
        ("\\011", "\t"),
        ("\\012", "\n"),
        ("\\134", "\\"),
    ):
        value = value.replace(encoded, decoded)
    return value


def _mount_identity(path: Path) -> dict[str, Any]:
    absolute = Path(os.path.abspath(path))
    existing = absolute
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    try:
        filesystem = os.statvfs(existing)
        device_id = os.stat(existing, follow_symlinks=False).st_dev
    except OSError:
        return {
            "device_id": None,
            "mount_point": None,
            "filesystem_type": None,
            "filesystem_source": None,
            "filesystem_block_size": None,
        }
    best: tuple[int, dict[str, Any]] | None = None
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        fields = line.split()
        try:
            separator = fields.index("-")
            mount_point = Path(_unescape_mount_field(fields[4]))
            if absolute != mount_point and mount_point not in absolute.parents:
                continue
            candidate = {
                "device_id": int(device_id),
                "mount_point": str(mount_point),
                "filesystem_type": fields[separator + 1],
                "filesystem_source": _unescape_mount_field(fields[separator + 2]),
                "filesystem_block_size": int(filesystem.f_frsize),
            }
            depth = len(mount_point.parts)
            if best is None or depth > best[0]:
                best = (depth, candidate)
        except (IndexError, ValueError):
            continue
    return (
        best[1]
        if best is not None
        else {
            "device_id": int(device_id),
            "mount_point": None,
            "filesystem_type": None,
            "filesystem_source": None,
            "filesystem_block_size": int(filesystem.f_frsize),
        }
    )


def storage_mount_identity(path: Path) -> dict[str, Any]:
    """Return the stable filesystem fields used by formal run profiles."""

    return _mount_identity(path)


def _storage_snapshot(root: Path | None) -> dict[str, Any]:
    """Measure allocated and apparent bytes without following links."""

    if root is None:
        return {
            "available": False,
            "complete": False,
            "root": None,
            "source": "unconfigured",
        }
    absolute = Path(os.path.abspath(root))
    identity = _mount_identity(absolute)
    try:
        root_stat = os.lstat(absolute)
    except FileNotFoundError:
        return {
            "available": True,
            "complete": True,
            "root": str(absolute),
            "root_exists": False,
            "source": "recursive-lstat-st_blocks",
            "allocated_bytes": 0,
            "apparent_bytes": 0,
            "file_count": 0,
            "directory_count": 0,
            "symlink_count": 0,
            "error_count": 0,
            **identity,
        }
    except OSError:
        return {
            "available": False,
            "complete": False,
            "root": str(absolute),
            "source": "recursive-lstat-st_blocks",
            **identity,
        }
    if stat.S_ISLNK(root_stat.st_mode):
        return {
            "available": False,
            "complete": False,
            "root": str(absolute),
            "root_exists": True,
            "source": "recursive-lstat-st_blocks",
            "reason": "storage_root_is_symlink",
            **identity,
        }

    allocated = int(root_stat.st_blocks) * 512
    apparent = int(root_stat.st_size)
    files = int(stat.S_ISREG(root_stat.st_mode))
    directories = int(stat.S_ISDIR(root_stat.st_mode))
    symlinks = 0
    errors = 0
    stack = [absolute] if directories else []
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        item = entry.stat(follow_symlinks=False)
                    except OSError:
                        errors += 1
                        continue
                    allocated += int(item.st_blocks) * 512
                    apparent += int(item.st_size)
                    if stat.S_ISLNK(item.st_mode):
                        symlinks += 1
                    elif stat.S_ISDIR(item.st_mode):
                        directories += 1
                        stack.append(Path(entry.path))
                    elif stat.S_ISREG(item.st_mode):
                        files += 1
        except OSError:
            errors += 1
    return {
        "available": True,
        "complete": errors == 0,
        "root": str(absolute),
        "root_exists": True,
        "source": "recursive-lstat-st_blocks",
        "allocated_bytes": allocated,
        "apparent_bytes": apparent,
        "file_count": files,
        "directory_count": directories,
        "symlink_count": symlinks,
        "error_count": errors,
        **identity,
    }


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
        if pid in process_pids and math.isfinite(used_mib) and used_mib >= 0.0:
            matched.add(pid)
            memory_mib += used_mib
    return {
        "available": bool(matched),
        "source": (
            "nvidia-smi-process-tree" if matched else "no-matching-gpu-process"
        ),
        "memory_bytes": int(memory_mib * 1024 * 1024) if matched else None,
        "process_count": len(matched),
    }


def collect_resource_snapshot(
    root_pid: int, *, storage_root: Path | None = None
) -> dict[str, Any]:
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
        "storage_footprint": _storage_snapshot(storage_root),
    }


def _finite_nonnegative(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def summarize_resource_samples(
    samples: Sequence[Mapping[str, Any]], *, interval_s: float
) -> dict[str, Any]:
    """Recompute the formal resource summary from raw samples."""

    if not _finite_nonnegative(interval_s) or float(interval_s) <= 0.0:
        raise ValueError("resource sample interval must be positive and finite")
    if not samples:
        raise ValueError("resource samples must not be empty")
    required_sections = (
        "process_tree",
        "gpu_process_memory",
        "storage_footprint",
    )
    for sample in samples:
        if (
            not isinstance(sample, Mapping)
            or not _finite_nonnegative(sample.get("monotonic_s"))
            or not _finite_nonnegative(sample.get("collection_s"))
            or any(not isinstance(sample.get(name), Mapping) for name in required_sections)
        ):
            raise ValueError("resource sample is malformed")
    monotonic = [float(sample["monotonic_s"]) for sample in samples]
    if any(current < previous for previous, current in pairwise(monotonic)):
        raise ValueError("resource sample timestamps are not monotonic")

    process_samples = [sample["process_tree"] for sample in samples]
    gpu_samples = [sample["gpu_process_memory"] for sample in samples]
    storage_samples = [sample["storage_footprint"] for sample in samples]
    process_fields = (
        "process_count",
        "cpu_time_s",
        "rss_bytes",
        "read_bytes",
        "write_bytes",
    )
    if any(
        not isinstance(sample.get("available"), bool)
        or any(not _finite_nonnegative(sample.get(field)) for field in process_fields)
        for sample in process_samples
    ):
        raise ValueError("process-tree resource sample is malformed")
    if any(
        not isinstance(sample.get("available"), bool)
        or not isinstance(sample.get("source"), str)
        or not _finite_nonnegative(sample.get("process_count"))
        or (
            sample.get("memory_bytes") is not None
            and not _finite_nonnegative(sample.get("memory_bytes"))
        )
        for sample in gpu_samples
    ):
        raise ValueError("GPU resource sample is malformed")
    storage_available = [sample for sample in storage_samples if sample.get("available")]
    if any(
        not isinstance(sample.get("available"), bool)
        or not isinstance(sample.get("complete"), bool)
        or not isinstance(sample.get("source"), str)
        for sample in storage_samples
    ) or any(
        any(
            not _finite_nonnegative(sample.get(field))
            for field in (
                "allocated_bytes",
                "apparent_bytes",
                "file_count",
                "directory_count",
                "symlink_count",
                "error_count",
            )
        )
        for sample in storage_available
    ):
        raise ValueError("storage resource sample is malformed")

    window_s = max(monotonic[-1] - monotonic[0], 1e-9)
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
    allocated = [int(sample["allocated_bytes"]) for sample in storage_available]
    apparent = [int(sample["apparent_bytes"]) for sample in storage_available]
    storage_last = storage_available[-1] if storage_available else {}
    return {
        "schema_version": "saver.system-resources.v2",
        "sample_interval_s": float(interval_s),
        "sample_count": len(samples),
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
            "source": gpu_available[-1]["source"] if gpu_available else "unavailable",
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
        "storage_footprint": {
            "available": bool(storage_available),
            "measurement_complete": bool(storage_available)
            and all(bool(sample["complete"]) for sample in storage_available),
            "source": storage_last.get("source", "unconfigured"),
            "root": storage_last.get("root"),
            "mount_point": storage_last.get("mount_point"),
            "filesystem_type": storage_last.get("filesystem_type"),
            "filesystem_source": storage_last.get("filesystem_source"),
            "device_id": storage_last.get("device_id"),
            "filesystem_block_size": storage_last.get("filesystem_block_size"),
            "peak_kind": "sampled",
            "sample_count": len(storage_available),
            "allocated_start_bytes": allocated[0] if allocated else None,
            "allocated_peak_bytes": max(allocated) if allocated else None,
            "allocated_delta_bytes": max(allocated) - allocated[0] if allocated else None,
            "apparent_start_bytes": apparent[0] if apparent else None,
            "apparent_peak_bytes": max(apparent) if apparent else None,
            "apparent_delta_bytes": max(apparent) - apparent[0] if apparent else None,
            "file_count_peak": max(
                (int(sample["file_count"]) for sample in storage_available),
                default=0,
            ),
            "directory_count_peak": max(
                (int(sample["directory_count"]) for sample in storage_available),
                default=0,
            ),
            "symlink_count_peak": max(
                (int(sample["symlink_count"]) for sample in storage_available),
                default=0,
            ),
        },
        "sampler_collection_s": sum(float(sample["collection_s"]) for sample in samples),
    }


class SystemMetricsSampler:
    """Sample a live server process tree and summarize its measurement window."""

    def __init__(
        self,
        server_pid: int,
        interval_s: float = 1.0,
        *,
        storage_root: Path | None = None,
    ):
        if interval_s <= 0:
            raise ValueError("resource sample interval must be positive")
        self.server_pid = server_pid
        self.interval_s = interval_s
        self.storage_root = storage_root
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.samples.append(
            collect_resource_snapshot(self.server_pid, storage_root=self.storage_root)
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.samples.append(
                collect_resource_snapshot(
                    self.server_pid, storage_root=self.storage_root
                )
            )

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join()
        self.samples.append(
            collect_resource_snapshot(self.server_pid, storage_root=self.storage_root)
        )
        return summarize_resource_samples(self.samples, interval_s=self.interval_s)


__all__ = [
    "SystemMetricsSampler",
    "collect_resource_snapshot",
    "storage_mount_identity",
    "summarize_resource_samples",
]
