"""Competition metric collection for SAVERConnector.

Monitors the four required proj21 evaluation dimensions:

1. **KV 缓存命中率** — ``external_cached_tokens / total_prompt_tokens``
2. **平均访问延迟** — phase TTFT/E2E plus tier transfer distributions
3. **有效上下文长度扩展倍数** — reusable working set / GPU-only APC
4. **吞吐率提升幅度** — SLO-constrained goodput vs. a paired baseline

Usage (benchmark harness)::

    collector = SAVERMetricsCollector(output_dir)
    # ... run benchmark requests ...
    collector.record_request(rid, prompt_tokens, cached_tokens, ttft_s, e2el_s)
    collector.write_report()
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any


@dataclass
class RequestSample:
    """Single-request metric snapshot."""
    rid: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    ttft_s: float = 0.0       # time-to-first-token
    e2el_s: float = 0.0        # end-to-end latency
    is_warm: bool = False      # whether this request could benefit from cache
    phase: str = ""
    metric_role: str = "pressure"


@dataclass
class MetricsReport:
    """Aggregated competition metrics covering all 5 scoring dimensions."""

    # ── 1. KV cache hit rate (0.0 – 1.0) ──
    cache_hit_rate: float | None = None
    cache_hit_rate_warm: float | None = None  # warm-requests only
    cache_hit_metric_source: str = "api_cached_tokens"
    cache_hit_tokens: int = 0
    cache_eligible_tokens: int = 0
    cache_hit_valid: bool = False
    cache_hit_invalid_reason: str = "no measured prompt tokens"
    api_cache_hit_tokens: int = 0
    api_cache_hit_rate: float | None = None
    external_cache_hit_tokens: int = 0
    external_cache_hit_rate: float | None = None

    # ── 2. Average access latency (ms) ──
    avg_ttft_cold_ms: float | None = None      # cold-prefill TTFT
    avg_ttft_warm_ms: float | None = None      # externally-cached TTFT
    avg_ttft_ratio: float | None = None        # warm / cold (lower = better)
    avg_e2e_cold_ms: float | None = None
    avg_e2e_warm_ms: float | None = None
    latency_by_phase: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ── 3. Effective context length extension ──
    context_extension_factor: float | None = None

    # ── 4. Throughput (tokens/s) ──
    total_prompt_tokens: int = 0
    total_warm_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_elapsed_s: float = 0.0
    throughput_tok_s: float = 0.0
    output_throughput_tok_s: float = 0.0
    request_throughput_rps: float = 0.0
    throughput_ratio: float | None = None  # with_saver / paired baseline
    throughput_measurement_scope: str = "workload_wall_clock"

    # ── 5. System overhead (competition 20% weight) ──
    cpu_rss_idle_mb: float = 0.0       # idle CPU RSS before benchmark
    cpu_rss_peak_mb: float = 0.0       # peak CPU RSS during benchmark
    cpu_pct_mean: float = 0.0          # mean CPU utilisation
    gpu_mem_idle_mb: float = 0.0       # idle GPU memory
    gpu_mem_peak_mb: float = 0.0       # peak GPU memory during benchmark
    gpu_mem_delta_mb: float = 0.0      # additional GPU memory used
    ssd_read_bytes: int = 0
    ssd_write_bytes: int = 0
    server_startup_s: float = 0.0      # time to server ready

    # ── SAVER internal (competition 15% innovation weight) ──
    saver_ghost_hits: int = 0
    saver_ftrl_updates: int = 0
    saver_eviction_count: int = 0
    saver_forced_eviction_count: int = 0
    saver_demote_count: int = 0
    saver_promote_count: int = 0
    saver_admission_accepts: int = 0
    saver_admission_rejects: int = 0
    saver_load_avg_latency_us: float | None = None
    saver_tier_latency_us: dict[str, dict[str, Any]] = field(default_factory=dict)
    saver_ssd_phase_latency_us: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )
    saver_ssd_durability_counts: dict[str, int] = field(default_factory=dict)
    pt_files_added: int = 0
    payload_mb_added: float = 0.0

    # ── Metadata ──
    num_requests: int = 0
    num_warm_requests: int = 0
    baseline_throughput_tok_s: float = 0.0
    num_success: int = 0
    num_errors: int = 0


class SAVERMetricsCollector:
    """Accumulates per-request samples and produces a competition report."""

    def __init__(self, output_dir: str | Path = "tmp/saver_metrics",
                 baseline_throughput_tok_s: float = 0.0,
                 max_gpu_tokens: int = 0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.samples: list[RequestSample] = []
        self.baseline_throughput_tok_s = baseline_throughput_tok_s
        self.max_gpu_tokens = max_gpu_tokens
        self._start_ns = time.monotonic_ns()
        self._stop_ns: int | None = None

    def start_measurement(self) -> None:
        """Start the workload-only throughput window."""
        self._start_ns = time.monotonic_ns()
        self._stop_ns = None

    def stop_measurement(self) -> None:
        """Stop the workload-only throughput window."""
        self._stop_ns = time.monotonic_ns()

    def record_request(
        self,
        rid: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        ttft_s: float,
        e2el_s: float,
        is_warm: bool = False,
        phase: str = "",
        metric_role: str = "pressure",
    ) -> None:
        """Record a single-request metric snapshot."""
        self.samples.append(RequestSample(
            rid=rid,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            ttft_s=ttft_s,
            e2el_s=e2el_s,
            is_warm=is_warm,
            phase=phase,
            metric_role=metric_role,
        ))

    @staticmethod
    def _distribution(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
            }
        ordered = sorted(values)

        def percentile(q: float) -> float:
            if len(ordered) == 1:
                return ordered[0]
            position = (len(ordered) - 1) * q
            lower = int(position)
            upper = min(lower + 1, len(ordered) - 1)
            fraction = position - lower
            return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

        return {
            "count": len(ordered),
            "mean": mean(ordered),
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
            "max": ordered[-1],
        }

    def compute(self) -> MetricsReport:
        """Aggregate all collected samples into a competition report."""
        report = MetricsReport()
        report.num_requests = len(self.samples)
        if not self.samples:
            return report

        warm = [s for s in self.samples if s.metric_role == "recovery"]
        cold = [s for s in self.samples if s.metric_role == "cold"]
        report.num_warm_requests = len(warm)

        # 1. Cache hit rate. Only physical token counters are accepted here;
        # latency differences are outcomes, not proof of a cache hit.
        total_prompt = sum(s.prompt_tokens for s in self.samples)
        total_cached = sum(s.cached_tokens for s in self.samples)
        report.cache_hit_tokens = total_cached
        report.cache_eligible_tokens = total_prompt
        report.cache_hit_valid = total_prompt > 0
        report.cache_hit_invalid_reason = (
            "" if total_prompt > 0 else "no measured prompt tokens"
        )
        report.cache_hit_rate = (
            total_cached / total_prompt if total_prompt > 0 else None
        )
        report.api_cache_hit_tokens = total_cached
        report.api_cache_hit_rate = report.cache_hit_rate
        if warm:
            warm_prompt = sum(s.prompt_tokens for s in warm)
            warm_cached = sum(s.cached_tokens for s in warm)
            report.cache_hit_rate_warm = (
                warm_cached / warm_prompt if warm_prompt > 0 else None
            )

        # 2. Average access latency
        if cold:
            report.avg_ttft_cold_ms = mean(s.ttft_s for s in cold) * 1000.0
        if warm:
            report.avg_ttft_warm_ms = mean(s.ttft_s for s in warm) * 1000.0
        if (
            report.avg_ttft_cold_ms is not None
            and report.avg_ttft_cold_ms > 0
            and report.avg_ttft_warm_ms is not None
        ):
            report.avg_ttft_ratio = (
                report.avg_ttft_warm_ms / report.avg_ttft_cold_ms
            )
        for phase in sorted({sample.phase for sample in self.samples if sample.phase}):
            phase_samples = [sample for sample in self.samples if sample.phase == phase]
            report.latency_by_phase[phase] = {
                "metric_role": phase_samples[0].metric_role,
                "ttft_ms": self._distribution(
                    [sample.ttft_s * 1000.0 for sample in phase_samples]
                ),
                "e2e_ms": self._distribution(
                    [sample.e2el_s * 1000.0 for sample in phase_samples]
                ),
            }

        # 3. Context extension is intentionally not inferred from aggregate
        # workload tokens. The dedicated orchestrator searches a physically
        # reusable working-set boundary at a fixed per-request context length.

        # 4. Throughput
        report.total_prompt_tokens = total_prompt
        report.total_warm_prompt_tokens = sum(s.prompt_tokens for s in warm)
        report.total_completion_tokens = sum(s.completion_tokens for s in self.samples)
        stop_ns = self._stop_ns or time.monotonic_ns()
        elapsed_s = (stop_ns - self._start_ns) / 1e9
        report.total_elapsed_s = max(elapsed_s, 0.001)
        total_tok = report.total_prompt_tokens + report.total_completion_tokens
        report.throughput_tok_s = total_tok / report.total_elapsed_s
        report.output_throughput_tok_s = (
            report.total_completion_tokens / report.total_elapsed_s
        )
        report.request_throughput_rps = len(self.samples) / report.total_elapsed_s

        if self.baseline_throughput_tok_s > 0:
            report.throughput_ratio = report.throughput_tok_s / self.baseline_throughput_tok_s

        # 5. E2E latency
        if cold:
            report.avg_e2e_cold_ms = mean(s.e2el_s for s in cold) * 1000.0
        if warm:
            report.avg_e2e_warm_ms = mean(s.e2el_s for s in warm) * 1000.0

        return report

    def write_report(self, report: MetricsReport | None = None) -> Path:
        """Compute (if needed) and persist the report as JSON."""
        if report is None:
            report = self.compute()
        path = self.output_dir / "metrics_report.json"
        data: dict[str, Any] = {
            "schema_version": "saver.metrics.v3",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            # Performance (30%)
            "cache_hit_rate": (
                round(report.cache_hit_rate, 4)
                if report.cache_hit_rate is not None else None
            ),
            "cache_hit_rate_warm": (
                round(report.cache_hit_rate_warm, 4)
                if report.cache_hit_rate_warm is not None else None
            ),
            "cache_hit_tokens": report.cache_hit_tokens,
            "cache_eligible_tokens": report.cache_eligible_tokens,
            "cache_hit_valid": report.cache_hit_valid,
            "cache_hit_invalid_reason": report.cache_hit_invalid_reason,
            "api_cache_hit_tokens": report.api_cache_hit_tokens,
            "api_cache_hit_rate": (
                round(report.api_cache_hit_rate, 4)
                if report.api_cache_hit_rate is not None else None
            ),
            "external_cache_hit_tokens": report.external_cache_hit_tokens,
            "external_cache_hit_rate": (
                round(report.external_cache_hit_rate, 4)
                if report.external_cache_hit_rate is not None else None
            ),
            "avg_ttft_cold_ms": (
                round(report.avg_ttft_cold_ms, 2)
                if report.avg_ttft_cold_ms is not None else None
            ),
            "avg_ttft_warm_ms": (
                round(report.avg_ttft_warm_ms, 2)
                if report.avg_ttft_warm_ms is not None else None
            ),
            "avg_ttft_ratio": (
                round(report.avg_ttft_ratio, 4)
                if report.avg_ttft_ratio is not None else None
            ),
            "avg_e2e_cold_ms": (
                round(report.avg_e2e_cold_ms, 2)
                if report.avg_e2e_cold_ms is not None else None
            ),
            "avg_e2e_warm_ms": (
                round(report.avg_e2e_warm_ms, 2)
                if report.avg_e2e_warm_ms is not None else None
            ),
            "cache_hit_metric_source": report.cache_hit_metric_source,
            "latency_by_phase": report.latency_by_phase,
            "context_extension_factor": (
                round(report.context_extension_factor, 2)
                if report.context_extension_factor is not None else None
            ),
            "throughput_tok_s": round(report.throughput_tok_s, 2),
            "output_throughput_tok_s": round(report.output_throughput_tok_s, 2),
            "request_throughput_rps": round(report.request_throughput_rps, 4),
            "throughput_ratio": (
                round(report.throughput_ratio, 4)
                if report.throughput_ratio is not None else None
            ),
            "throughput_measurement_scope": report.throughput_measurement_scope,
            # System overhead (20%)
            "cpu_rss_idle_mb": round(report.cpu_rss_idle_mb, 1),
            "cpu_rss_peak_mb": round(report.cpu_rss_peak_mb, 1),
            "cpu_pct_mean": round(report.cpu_pct_mean, 1),
            "gpu_mem_idle_mb": round(report.gpu_mem_idle_mb, 1),
            "gpu_mem_peak_mb": round(report.gpu_mem_peak_mb, 1),
            "gpu_mem_delta_mb": round(report.gpu_mem_delta_mb, 1),
            "ssd_read_bytes": report.ssd_read_bytes,
            "ssd_write_bytes": report.ssd_write_bytes,
            "server_startup_s": round(report.server_startup_s, 1),
            # SAVER internals — innovation (15%)
            "saver_ghost_hits": report.saver_ghost_hits,
            "saver_ftrl_updates": report.saver_ftrl_updates,
            "saver_eviction_count": report.saver_eviction_count,
            "saver_forced_eviction_count": report.saver_forced_eviction_count,
            "saver_demote_count": report.saver_demote_count,
            "saver_promote_count": report.saver_promote_count,
            "saver_admission_accepts": report.saver_admission_accepts,
            "saver_admission_rejects": report.saver_admission_rejects,
            "saver_load_avg_latency_us": (
                round(report.saver_load_avg_latency_us, 1)
                if report.saver_load_avg_latency_us is not None else None
            ),
            "saver_tier_latency_us": report.saver_tier_latency_us,
            "saver_ssd_phase_latency_us": report.saver_ssd_phase_latency_us,
            "saver_ssd_durability_counts": report.saver_ssd_durability_counts,
            "pt_files_added": report.pt_files_added,
            "payload_mb_added": round(report.payload_mb_added, 2),
            # Metadata
            "num_requests": report.num_requests,
            "num_warm_requests": report.num_warm_requests,
            "num_success": report.num_success,
            "num_errors": report.num_errors,
            "total_prompt_tokens": report.total_prompt_tokens,
            "total_warm_prompt_tokens": report.total_warm_prompt_tokens,
            "total_completion_tokens": report.total_completion_tokens,
            "total_elapsed_s": round(report.total_elapsed_s, 3),
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def write_samples(self) -> Path:
        """Persist per-request raw samples for later analysis."""
        path = self.output_dir / "request_samples.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for s in self.samples:
                f.write(json.dumps({
                    "rid": s.rid,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "cached_tokens": s.cached_tokens,
                    "ttft_s": round(s.ttft_s, 4),
                    "e2el_s": round(s.e2el_s, 4),
                    "is_warm": s.is_warm,
                    "phase": s.phase,
                    "metric_role": s.metric_role,
                }, ensure_ascii=False) + "\n")
        return path
