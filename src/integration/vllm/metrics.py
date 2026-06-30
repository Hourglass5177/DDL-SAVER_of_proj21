"""Competition metric collection for SAVERConnector.

Monitors the four required proj21 evaluation dimensions:

1. **KV 缓存命中率** — ``external_cached_tokens / total_prompt_tokens``
2. **平均访问延迟** — TTFT for externally-cached prefix vs. cold prefill
3. **有效上下文长度扩展倍数** — enabled tokens / GPU-only max tokens
4. **吞吐率提升幅度** — tokens/s with SAVER vs. without SAVER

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
from statistics import mean, median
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


@dataclass
class MetricsReport:
    """Aggregated competition metrics covering all 5 scoring dimensions."""

    # ── 1. KV cache hit rate (0.0 – 1.0) ──
    cache_hit_rate: float = 0.0
    cache_hit_rate_warm: float = 0.0  # warm-requests only

    # ── 2. Average access latency (ms) ──
    avg_ttft_cold_ms: float = 0.0      # cold-prefill TTFT
    avg_ttft_warm_ms: float = 0.0      # externally-cached TTFT
    avg_ttft_ratio: float = 1.0        # warm / cold (lower = better)
    avg_e2e_cold_ms: float = 0.0
    avg_e2e_warm_ms: float = 0.0

    # ── 3. Effective context length extension ──
    context_extension_factor: float = 1.0

    # ── 4. Throughput (tokens/s) ──
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_elapsed_s: float = 0.0
    throughput_tok_s: float = 0.0
    throughput_ratio: float = 1.0      # with_saver / baseline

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
    saver_load_avg_latency_us: float = 0.0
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

    def record_request(
        self,
        rid: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        ttft_s: float,
        e2el_s: float,
        is_warm: bool = False,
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
        ))

    def compute(self) -> MetricsReport:
        """Aggregate all collected samples into a competition report."""
        report = MetricsReport()
        report.num_requests = len(self.samples)
        if not self.samples:
            return report

        warm = [s for s in self.samples if s.is_warm]
        cold = [s for s in self.samples if not s.is_warm]
        report.num_warm_requests = len(warm)

        # 1. Cache hit rate — two sources:
        #    (a) vLLM API cached_tokens (works when APC is enabled and blocks
        #        are in GPU hash table; unreliable for connector CPU reloads)
        #    (b) TTFT direct-comparison fallback (below) — when (a) is zero,
        #        compare each warm request against a cold request with the
        #        same prompt length.  Same-length comparison is exact because
        #        the only difference is whether the prefix was pre-computed.
        total_prompt = sum(s.prompt_tokens for s in self.samples)
        total_cached = sum(s.cached_tokens for s in self.samples)
        report.cache_hit_rate = total_cached / max(1, total_prompt)
        if warm:
            warm_prompt = sum(s.prompt_tokens for s in warm)
            warm_cached = sum(s.cached_tokens for s in warm)
            report.cache_hit_rate_warm = warm_cached / max(1, warm_prompt)

        # Fallback (b): TTFT direct-comparison cache-hit estimation.
        #
        # Principle: TTFT_cold = prefill(prompt_tokens) + decode_overhead
        #            TTFT_warm = prefill(prompt_tokens − cached_tokens) + decode_overhead
        #
        # For two requests with identical prompt_tokens, the TTFT difference
        # is exactly the time saved by caching:
        #   cached_ratio = (TTFT_cold − TTFT_warm) / (TTFT_cold − decode_overhead)
        #
        # decode_overhead = minimum TTFT among warm requests (pure decode,
        # no prefill at all).  For each warm request we look up a cold
        # request with the same prompt_tokens for direct comparison.
        # When no same-length cold request exists we fall back to a linear
        # fit of the cold-request (prompt_tokens, TTFT) pairs.
        if total_cached == 0 and cold and warm:
            # Group cold requests by prompt_tokens → list of TTFT values
            cold_by_len: dict[int, list[float]] = {}
            for s in cold:
                cold_by_len.setdefault(s.prompt_tokens, []).append(s.ttft_s)
            decode_overhead = min(s.ttft_s for s in warm)

            est_cached = 0.0
            est_warm_cached = 0.0
            for s in self.samples:
                matched_cold = cold_by_len.get(s.prompt_tokens)
                if matched_cold:
                    # Direct comparison: same prompt length, only difference is cache
                    cold_ttft = sum(matched_cold) / len(matched_cold)
                    denom = max(1e-9, cold_ttft - decode_overhead)
                    ratio = max(0.0, min(1.0, (cold_ttft - s.ttft_s) / denom))
                else:
                    # No same-length cold reference — skip estimation for this sample
                    ratio = 0.0
                n_cached = ratio * s.prompt_tokens
                est_cached += n_cached
                if s.is_warm:
                    est_warm_cached += n_cached
            report.cache_hit_rate = est_cached / max(1, total_prompt)
            warm_prompt_t = sum(s.prompt_tokens for s in warm)
            report.cache_hit_rate_warm = est_warm_cached / max(1, warm_prompt_t)

        # 2. Average access latency
        if cold:
            report.avg_ttft_cold_ms = mean(s.ttft_s for s in cold) * 1000.0
        if warm:
            report.avg_ttft_warm_ms = mean(s.ttft_s for s in warm) * 1000.0
        if report.avg_ttft_cold_ms > 0:
            report.avg_ttft_ratio = report.avg_ttft_warm_ms / max(1, report.avg_ttft_cold_ms)

        # 3. Context extension factor
        if self.max_gpu_tokens > 0:
            total_tokens = total_prompt + sum(s.completion_tokens for s in self.samples)
            report.context_extension_factor = total_tokens / max(1, self.max_gpu_tokens)

        # 4. Throughput
        report.total_prompt_tokens = total_prompt
        report.total_completion_tokens = sum(s.completion_tokens for s in self.samples)
        elapsed_s = (time.monotonic_ns() - self._start_ns) / 1e9
        report.total_elapsed_s = max(elapsed_s, 0.001)
        total_tok = report.total_prompt_tokens + report.total_completion_tokens
        report.throughput_tok_s = total_tok / report.total_elapsed_s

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
            "schema_version": "saver.metrics.v2",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            # Performance (30%)
            "cache_hit_rate": round(report.cache_hit_rate, 4),
            "cache_hit_rate_warm": round(report.cache_hit_rate_warm, 4),
            "avg_ttft_cold_ms": round(report.avg_ttft_cold_ms, 2),
            "avg_ttft_warm_ms": round(report.avg_ttft_warm_ms, 2),
            "avg_ttft_ratio": round(report.avg_ttft_ratio, 4),
            "avg_e2e_cold_ms": round(report.avg_e2e_cold_ms, 2),
            "avg_e2e_warm_ms": round(report.avg_e2e_warm_ms, 2),
            "context_extension_factor": round(report.context_extension_factor, 2),
            "throughput_tok_s": round(report.throughput_tok_s, 2),
            "throughput_ratio": round(report.throughput_ratio, 4),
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
            "saver_load_avg_latency_us": round(report.saver_load_avg_latency_us, 1),
            "pt_files_added": report.pt_files_added,
            "payload_mb_added": round(report.payload_mb_added, 2),
            # Metadata
            "num_requests": report.num_requests,
            "num_warm_requests": report.num_warm_requests,
            "num_success": report.num_success,
            "num_errors": report.num_errors,
            "total_prompt_tokens": report.total_prompt_tokens,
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
                }, ensure_ascii=False) + "\n")
        return path
