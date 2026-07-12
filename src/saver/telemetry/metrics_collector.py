"""SAVER metrics collector — thread-safe singleton for performance observability.

Tracks contest-relevant metrics: cache hit rates, tier migration counts,
ghost feedback signals, GPU/CPU/SSD usage, and per-request latencies.

Usage::

    from src.saver.telemetry.metrics_collector import SAVERMetrics

    SAVERMetrics.record_save(storage_key, layer_name, size_bytes)
    SAVERMetrics.record_load(storage_key, layer_name, size_bytes, latency_us, hit=True)
    SAVERMetrics.record_ghost_hit(dimension)
    ...
    stats = SAVERMetrics.dump()
"""

from __future__ import annotations

import threading
import time
import os
from pathlib import Path
from typing import Any


class SAVERMetrics:
    """Process-wide singleton metrics collector.

    All counters are monotonic (only increase).  Gauges track current
    state.  ``dump()`` returns a snapshot dict suitable for JSON export.
    """

    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    # ── Counters (monotonic) ──
    _save_count: int = 0
    _save_bytes: int = 0
    _save_errors: int = 0
    _load_count: int = 0
    _load_bytes: int = 0
    _load_errors: int = 0
    _load_hit_count: int = 0        # cache HIT on load
    _load_miss_count: int = 0       # cache MISS on load
    _external_hit_tokens: int = 0   # prompt tokens served from CPU/SSD (not GPU)
    _external_lookup_count: int = 0
    _external_lookup_positive_count: int = 0
    _load_metadata_enqueued_count: int = 0
    _load_metadata_received_count: int = 0
    _load_handler_call_count: int = 0
    _load_block_attempt_count: int = 0
    _load_total_latency_us: int = 0
    _demote_count: int = 0          # CPU → SSD migrations
    _demote_bytes: int = 0
    _promote_count: int = 0         # SSD → CPU migrations
    _promote_bytes: int = 0
    _eviction_count: int = 0        # total evictions
    _forced_eviction_count: int = 0
    _ghost_hits: dict[str, int] = {}  # per-dimension ghost counts
    _ftrl_updates: int = 0
    _admission_rejects: int = 0
    _admission_accepts: int = 0

    # ── Gauges (current state) ──
    _current_cpu_usage_bytes: int = 0
    _current_gpu_usage_bytes: int = 0
    _current_ssd_usage_bytes: int = 0
    _pinned_blocks: int = 0

    # ── Timing ──
    _start_time: float = 0.0
    _run_id: str = ""

    # ── Request-level ──
    _request_ttft_us: list[float] = []
    _request_e2e_us: list[float] = []

    @classmethod
    def _ensure_init(cls) -> None:
        if not cls._initialized:
            with cls._lock:
                if not cls._initialized:
                    cls._start_time = time.time()
                    cls._run_id = os.environ.get("SAVER_RUN_ID", "")
                    cls._ghost_hits = {
                        "shared": 0, "complete": 0, "chain": 0,
                        "recency": 0, "frequency": 0, "cost": 0,
                        "phase": 0, "size": 0,
                    }
                    cls._initialized = True

    # ── Record helpers ──

    @classmethod
    def record_save(cls, storage_key: str, layer_name: str, size_bytes: int) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._save_count += 1
            cls._save_bytes += size_bytes

    @classmethod
    def record_save_error(cls) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._save_errors += 1

    @classmethod
    def record_load(cls, storage_key: str, layer_name: str,
                    size_bytes: int, latency_us: float, hit: bool) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._load_count += 1
            cls._load_bytes += size_bytes
            cls._load_total_latency_us += int(latency_us)
            if hit:
                cls._load_hit_count += 1
            else:
                cls._load_miss_count += 1

    @classmethod
    def record_load_error(cls) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._load_errors += 1

    @classmethod
    def record_external_hit(cls, num_tokens: int) -> None:
        """Record prompt tokens served from CPU/SSD (external to GPU).

        Called by the connector when KV blocks are loaded from CPU or SSD
        back into GPU.  This is the direct metric for three-tier cache hits
        — it doesn't depend on vLLM's cached_tokens reporting.
        """
        cls._ensure_init()
        with cls._lock:
            cls._external_hit_tokens += num_tokens

    @classmethod
    def record_external_lookup(cls, positive: bool) -> None:
        """Record scheduler-side external-prefix lookup outcomes."""
        cls._ensure_init()
        with cls._lock:
            cls._external_lookup_count += 1
            if positive:
                cls._external_lookup_positive_count += 1

    @classmethod
    def record_load_metadata(cls, *, received: bool) -> None:
        """Record scheduler-to-worker load metadata delivery."""
        cls._ensure_init()
        with cls._lock:
            if received:
                cls._load_metadata_received_count += 1
            else:
                cls._load_metadata_enqueued_count += 1

    @classmethod
    def record_load_handler_attempt(cls, block_count: int) -> None:
        """Record worker entry into the concrete external-KV load path."""
        cls._ensure_init()
        with cls._lock:
            cls._load_handler_call_count += 1
            cls._load_block_attempt_count += max(0, int(block_count))

    @classmethod
    def record_demote(cls, source_tier: str, size_bytes: int) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._demote_count += 1
            cls._demote_bytes += size_bytes

    @classmethod
    def record_promote(cls, target_tier: str, size_bytes: int) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._promote_count += 1
            cls._promote_bytes += size_bytes

    @classmethod
    def record_eviction(cls, block_id: Any, forced: bool = False) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._eviction_count += 1
            if forced:
                cls._forced_eviction_count += 1

    @classmethod
    def record_ghost_hit(cls, dimension: str) -> None:
        cls._ensure_init()
        with cls._lock:
            if dimension in cls._ghost_hits:
                cls._ghost_hits[dimension] += 1

    @classmethod
    def record_ftrl_update(cls) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._ftrl_updates += 1

    @classmethod
    def record_admission(cls, accepted: bool) -> None:
        cls._ensure_init()
        with cls._lock:
            if accepted:
                cls._admission_accepts += 1
            else:
                cls._admission_rejects += 1

    @classmethod
    def record_request(cls, ttft_us: float, e2e_us: float) -> None:
        cls._ensure_init()
        with cls._lock:
            cls._request_ttft_us.append(ttft_us)
            cls._request_e2e_us.append(e2e_us)

    @classmethod
    def update_usage(cls, cpu_bytes: int = 0, gpu_bytes: int = 0,
                     ssd_bytes: int = 0, pinned_blocks: int = 0) -> None:
        cls._ensure_init()
        with cls._lock:
            if cpu_bytes >= 0:
                cls._current_cpu_usage_bytes = cpu_bytes
            if gpu_bytes >= 0:
                cls._current_gpu_usage_bytes = gpu_bytes
            if ssd_bytes >= 0:
                cls._current_ssd_usage_bytes = ssd_bytes
            if pinned_blocks >= 0:
                cls._pinned_blocks = pinned_blocks

    # ── Snapshot ──

    @classmethod
    def dump(cls) -> dict[str, Any]:
        """Return a snapshot of all metrics (thread-safe)."""
        cls._ensure_init()
        with cls._lock:
            elapsed_s = time.time() - cls._start_time
            warm_ttfts = sorted(cls._request_ttft_us)
            cold_ttft = warm_ttfts[0] if warm_ttfts else 0.0
            warm_ttft = (sum(warm_ttfts[1:]) / max(1, len(warm_ttfts) - 1)
                         if len(warm_ttfts) > 1 else 0.0)

            return {
                "schema_version": "saver.internal_metrics.v2",
                "run_id": cls._run_id,
                "writer_pid": os.getpid(),
                "snapshot_unix_ns": time.time_ns(),
                "git_commit": os.environ.get("SAVER_GIT_COMMIT", ""),
                "git_dirty": os.environ.get("SAVER_GIT_DIRTY", "") == "1",
                "model_id": os.environ.get("SAVER_MODEL_ID", ""),
                "server_port": int(os.environ.get("SAVER_SERVER_PORT", "0") or 0),
                # ── Counters ──
                "save_count": cls._save_count,
                "save_bytes": cls._save_bytes,
                "save_errors": cls._save_errors,
                "load_count": cls._load_count,
                "load_bytes": cls._load_bytes,
                "load_errors": cls._load_errors,
                "load_hit_count": cls._load_hit_count,
                "load_miss_count": cls._load_miss_count,
                "external_hit_tokens": cls._external_hit_tokens,
                "external_lookup_count": cls._external_lookup_count,
                "external_lookup_positive_count": cls._external_lookup_positive_count,
                "load_metadata_enqueued_count": cls._load_metadata_enqueued_count,
                "load_metadata_received_count": cls._load_metadata_received_count,
                "load_handler_call_count": cls._load_handler_call_count,
                "load_block_attempt_count": cls._load_block_attempt_count,
                "load_hit_rate": (
                    cls._load_hit_count / max(1, cls._load_hit_count + cls._load_miss_count)
                ),
                "load_avg_latency_us": (
                    cls._load_total_latency_us / max(1, cls._load_count)
                ),
                "demote_count": cls._demote_count,
                "demote_bytes": cls._demote_bytes,
                "promote_count": cls._promote_count,
                "promote_bytes": cls._promote_bytes,
                "eviction_count": cls._eviction_count,
                "forced_eviction_count": cls._forced_eviction_count,
                "ghost_hits": dict(cls._ghost_hits),
                "ftrl_updates": cls._ftrl_updates,
                "admission_rejects": cls._admission_rejects,
                "admission_accepts": cls._admission_accepts,
                # ── Gauges ──
                "cpu_usage_mb": cls._current_cpu_usage_bytes / (1024 * 1024),
                "gpu_usage_mb": cls._current_gpu_usage_bytes / (1024 * 1024),
                "ssd_usage_mb": cls._current_ssd_usage_bytes / (1024 * 1024),
                "pinned_blocks": cls._pinned_blocks,
                # ── Request-level ──
                "num_requests": len(cls._request_ttft_us),
                "ttft_cold_us": cold_ttft,
                "ttft_warm_us": warm_ttft,
                "ttft_ratio": warm_ttft / max(1.0, cold_ttft),
                # ── System ──
                "elapsed_s": elapsed_s,
            }

    # ── Cross-process persistence ──

    _DUMP_PATH = "tmp/saver_metrics.json"

    @classmethod
    def dump_to_file(cls, path: str = "") -> bool:
        """Write current metrics to a JSON file (for cross-process access).

        The vLLM worker process calls this to expose SAVERMetrics to the
        benchmark process which cannot access the worker's memory space.
        """
        import json as _json
        out = Path(path or os.environ.get("SAVER_METRICS_PATH", cls._DUMP_PATH))
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            temp = out.with_name(
                f"{out.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            with temp.open("w", encoding="utf-8") as metrics_file:
                _json.dump(cls.dump(), metrics_file, indent=2)
                metrics_file.flush()
                os.fsync(metrics_file.fileno())
            os.replace(temp, out)
            return True
        except Exception:
            return False

    @classmethod
    def load_from_file(cls, path: str = "", expected_run_id: str = "") -> dict:
        """Read metrics dumped by another process.

        Returns empty dict if the dump file doesn't exist (metrics
        haven't been written yet).
        """
        import json as _json
        src = Path(path or os.environ.get("SAVER_METRICS_PATH", cls._DUMP_PATH))
        if not src.exists():
            return {}
        try:
            payload = _json.loads(src.read_text(encoding="utf-8"))
            if expected_run_id and payload.get("run_id") != expected_run_id:
                return {}
            return payload
        except Exception:
            return {}

    @classmethod
    def reset(cls) -> None:
        """Reset all counters (for testing)."""
        with cls._lock:
            cls._save_count = 0
            cls._save_bytes = 0
            cls._save_errors = 0
            cls._load_count = 0
            cls._load_bytes = 0
            cls._load_errors = 0
            cls._load_hit_count = 0
            cls._load_miss_count = 0
            cls._external_hit_tokens = 0
            cls._external_lookup_count = 0
            cls._external_lookup_positive_count = 0
            cls._load_metadata_enqueued_count = 0
            cls._load_metadata_received_count = 0
            cls._load_handler_call_count = 0
            cls._load_block_attempt_count = 0
            cls._load_total_latency_us = 0
            cls._demote_count = 0
            cls._demote_bytes = 0
            cls._promote_count = 0
            cls._promote_bytes = 0
            cls._eviction_count = 0
            cls._forced_eviction_count = 0
            cls._ftrl_updates = 0
            cls._admission_rejects = 0
            cls._admission_accepts = 0
            cls._request_ttft_us.clear()
            cls._request_e2e_us.clear()
            cls._initialized = False
