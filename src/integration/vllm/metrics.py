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
    """Aggregated competition metrics."""

    # 1. KV cache hit rate (0.0 – 1.0)
    cache_hit_rate: float = 0.0
    cache_hit_rate_warm: float = 0.0  # warm-requests only

    # 2. Average access latency (ms)
    avg_ttft_cold_ms: float = 0.0      # cold-prefill TTFT
    avg_ttft_warm_ms: float = 0.0      # externally-cached TTFT
    avg_ttft_ratio: float = 1.0        # warm / cold (lower = better)

    # 3. Effective context length extension
    context_extension_factor: float = 1.0

    # 4. Throughput (tokens/s)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_elapsed_s: float = 0.0
    throughput_tok_s: float = 0.0

    # Metadata
    num_requests: int = 0
    num_warm_requests: int = 0
    baseline_throughput_tok_s: float = 0.0
    throughput_ratio: float = 1.0      # with_saver / baseline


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

        # 1. Cache hit rate
        total_prompt = sum(s.prompt_tokens for s in self.samples)
        total_cached = sum(s.cached_tokens for s in self.samples)
        report.cache_hit_rate = total_cached / max(1, total_prompt)
        if warm:
            warm_prompt = sum(s.prompt_tokens for s in warm)
            warm_cached = sum(s.cached_tokens for s in warm)
            report.cache_hit_rate_warm = warm_cached / max(1, warm_prompt)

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

        return report

    def write_report(self, report: MetricsReport | None = None) -> Path:
        """Compute (if needed) and persist the report as JSON."""
        if report is None:
            report = self.compute()
        path = self.output_dir / "metrics_report.json"
        data: dict[str, Any] = {
            "schema_version": "saver.metrics.v1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "num_requests": report.num_requests,
            "num_warm_requests": report.num_warm_requests,
            "cache_hit_rate": round(report.cache_hit_rate, 4),
            "cache_hit_rate_warm": round(report.cache_hit_rate_warm, 4),
            "avg_ttft_cold_ms": round(report.avg_ttft_cold_ms, 2),
            "avg_ttft_warm_ms": round(report.avg_ttft_warm_ms, 2),
            "avg_ttft_ratio": round(report.avg_ttft_ratio, 4),
            "context_extension_factor": round(report.context_extension_factor, 2),
            "total_prompt_tokens": report.total_prompt_tokens,
            "total_completion_tokens": report.total_completion_tokens,
            "total_elapsed_s": round(report.total_elapsed_s, 3),
            "throughput_tok_s": round(report.throughput_tok_s, 2),
            "baseline_throughput_tok_s": round(self.baseline_throughput_tok_s, 2),
            "throughput_ratio": round(report.throughput_ratio, 4),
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
