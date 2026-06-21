"""Event-driven metrics collector for the KV Cache simulator.

Tracks per-step and aggregate statistics: hit rates, latency,
migration costs, and context extension effectiveness.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class StepRecord:
    """Metrics for a single simulation step."""
    step: int = 0
    gpu_hits: int = 0
    cpu_hits: int = 0
    nvme_hits: int = 0
    misses: int = 0
    total_accesses: int = 0
    latency_us: float = 0.0
    migrations_up: int = 0     # promotions (CPU→GPU, NVMe→CPU)
    migrations_down: int = 0   # demotions (GPU→CPU, CPU→NVMe)
    migration_bytes: int = 0
    final_evictions: int = 0   # blocks lost from NVMe
    prefetch_issued: int = 0
    prefetch_used: int = 0     # prefetched blocks that were later accessed
    active_requests: int = 0
    gpu_used: int = 0
    cpu_used: int = 0
    nvme_used: int = 0
    recomputes: int = 0        # blocks recomputed instead of loaded
    recompute_latency_us: float = 0.0  # total recompute time


@dataclass
class RequestMetrics:
    """Per-request metrics."""
    request_id: str = ""
    prompt_len: int = 0
    output_len: int = 0
    arrival_step: int = 0
    finished_step: int = -1
    total_accesses: int = 0
    gpu_hits: int = 0
    cpu_hits: int = 0
    nvme_hits: int = 0
    misses: int = 0
    avg_latency_us: float = 0.0


class MetricsCollector:
    """Collect simulation metrics with per-step granularity.

    Usage::

        collector = MetricsCollector()
        collector.start_step(step)
        collector.record_hit("gpu", latency_us=1.0)
        collector.record_migration(up=True, bytes_transferred=8_000_000)
        collector.end_step(hierarchy, active_count)
        # ...
        summary = collector.summary()
    """

    def __init__(self) -> None:
        # Aggregate counters
        self.hits: Dict[str, int] = {"gpu": 0, "cpu": 0, "nvme": 0}
        self.misses: int = 0
        self.total_accesses: int = 0
        self.total_latency_us: float = 0.0
        self.migrations_up: int = 0
        self.migrations_down: int = 0
        self.migration_bytes: int = 0
        self.final_evictions: int = 0
        self.prefetch_issued: int = 0
        self.prefetch_used: int = 0

        # Recompute (load-vs-recompute policy) metrics
        self.recomputes: int = 0
        self.recompute_total_latency_us: float = 0.0
        self.recompute_total_bytes: int = 0
        self.recompute_by_source: Dict[str, int] = {}  # source tier → count

        # Prefix cache (chunk-hash based) metrics
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0

        # Per-step timeline
        self.timeline: List[StepRecord] = []
        self._current_step: Optional[StepRecord] = None

        # Per-request metrics
        self.requests: Dict[str, RequestMetrics] = {}

        # KV event counts
        self.event_counts: Dict[str, int] = {}

        # Compression metrics (simulation-level)
        self.compressions: int = 0          # total compress operations
        self.decompressions: int = 0        # total decompress operations
        self.compression_latency_us: float = 0.0  # total compression time
        self.decompression_latency_us: float = 0.0  # total decompression time
        self.compression_bytes_saved: int = 0  # total bytes saved by compression
        self.compression_original_bytes: int = 0  # total original bytes before compression
        self.compression_by_method: Dict[str, int] = {}  # method → count
        self.compression_by_bits: Dict[int, int] = {}    # bits → count

        # Prefetch tracking: block_ids that were prefetched but not yet accessed
        self._prefetched_blocks: Dict[int, int] = {}  # block_id → prefetch_step

        # Request tracking
        self._prefill_count: int = 0
        self._total_prefill_blocks: int = 0
        self._prefill_total_latency_us: float = 0.0

    # ---- step lifecycle ----

    def start_step(self, step: int, gpu_used: int, cpu_used: int, nvme_used: int,
                   active_requests: int) -> None:
        """Begin recording metrics for a new simulation step."""
        self._current_step = StepRecord(
            step=step,
            active_requests=active_requests,
            gpu_used=gpu_used,
            cpu_used=cpu_used,
            nvme_used=nvme_used,
        )

    def end_step(self) -> None:
        """Finalize the current step and append to timeline."""
        if self._current_step is not None:
            self.timeline.append(self._current_step)
            self._current_step = None

    # ---- access recording ----

    def record_recompute_penalty(self, penalty_us: float) -> None:
        """Add recompute GPU time penalty to total latency."""
        self.total_latency_us += penalty_us
        if self._current_step:
            self._current_step.latency_us += penalty_us

    def record_hit(self, tier_name: str, latency_us: float = 0.0) -> None:
        """Record a cache hit in the given tier."""
        self.hits.setdefault(tier_name, 0)
        self.hits[tier_name] += 1
        self.total_accesses += 1
        self.total_latency_us += latency_us

        if self._current_step:
            self._current_step.total_accesses += 1
            self._current_step.latency_us += latency_us
            if tier_name == "gpu":
                self._current_step.gpu_hits += 1
            elif tier_name == "cpu":
                self._current_step.cpu_hits += 1
            elif tier_name == "nvme":
                self._current_step.nvme_hits += 1

    def record_miss(self, latency_us: float = 1000.0) -> None:
        """Record a cache miss (block not in hierarchy)."""
        self.misses += 1
        self.total_accesses += 1
        self.total_latency_us += latency_us

        if self._current_step:
            self._current_step.misses += 1
            self._current_step.total_accesses += 1
            self._current_step.latency_us += latency_us

    # ---- prefix cache recording ----

    def record_prefix_hits(self, count: int) -> None:
        """Record prefix cache hits (chunk hashes that matched existing blocks)."""
        self.prefix_hits += count

    def record_prefix_misses(self, count: int) -> None:
        """Record prefix cache misses (chunk hashes that required new blocks)."""
        self.prefix_misses += count

    # ---- migration recording ----

    def record_migration(self, *, up: bool, size_bytes: int) -> None:
        """Record a block migration between tiers."""
        if up:
            self.migrations_up += 1
            if self._current_step:
                self._current_step.migrations_up += 1
        else:
            self.migrations_down += 1
            if self._current_step:
                self._current_step.migrations_down += 1

        self.migration_bytes += size_bytes
        if self._current_step:
            self._current_step.migration_bytes += size_bytes

    def record_final_eviction(self) -> None:
        """Record a block being evicted from NVMe (lost entirely)."""
        self.final_evictions += 1
        if self._current_step:
            self._current_step.final_evictions += 1

    def record_recompute(self, *, count: int, recompute_us: float,
                         size_bytes: int, source_tier: str = "unknown") -> None:
        """Record a block being recomputed on GPU instead of loaded.

        Args:
            count: Number of blocks recomputed.
            recompute_us: Total recompute time in microseconds.
            size_bytes: Total bytes recomputed.
            source_tier: Name of the tier the block was in before recompute.
        """
        self.recomputes += count
        self.recompute_total_latency_us += recompute_us
        self.recompute_total_bytes += size_bytes
        self.recompute_by_source[source_tier] = \
            self.recompute_by_source.get(source_tier, 0) + count

        if self._current_step:
            self._current_step.recomputes += count
            self._current_step.recompute_latency_us += recompute_us

    def record_event(self, event_type: str) -> None:
        """Record a KV event emission (BlockStored / BlockRemoved / etc.)."""
        self.event_counts[event_type] = self.event_counts.get(event_type, 0) + 1

    # ---- compression recording ----

    def record_compression(
        self,
        method: str,
        bits: int,
        original_bytes: int,
        compressed_bytes: int,
        latency_us: float = 0.0,
    ) -> None:
        """Record a compression operation.

        Args:
            method: Compression method name (e.g. "per_tensor").
            bits: Bit width used.
            original_bytes: Size before compression.
            compressed_bytes: Size after compression.
            latency_us: Compression time in microseconds.
        """
        self.compressions += 1
        self.compression_latency_us += latency_us
        self.compression_original_bytes += original_bytes
        self.compression_bytes_saved += max(0, original_bytes - compressed_bytes)
        self.compression_by_method[method] = \
            self.compression_by_method.get(method, 0) + 1
        self.compression_by_bits[bits] = \
            self.compression_by_bits.get(bits, 0) + 1

    def record_decompression(
        self,
        method: str,
        bits: int,
        latency_us: float = 0.0,
    ) -> None:
        """Record a decompression operation.

        Args:
            method: Compression method name.
            bits: Bit width used.
            latency_us: Decompression time in microseconds.
        """
        self.decompressions += 1
        self.decompression_latency_us += latency_us

    # ---- prefetch recording ----

    def record_prefetch_issued(self, block_ids: List[int], step: int) -> None:
        """Record prefetch requests being issued."""
        self.prefetch_issued += len(block_ids)
        if self._current_step:
            self._current_step.prefetch_issued += len(block_ids)
        for bid in block_ids:
            self._prefetched_blocks[bid] = step

    def record_access_to_prefetched(self, block_id: int) -> None:
        """Record that a previously prefetched block was accessed."""
        if block_id in self._prefetched_blocks:
            self.prefetch_used += 1
            if self._current_step:
                self._current_step.prefetch_used += 1
            del self._prefetched_blocks[block_id]

    # ---- request tracking ----

    def record_prefill(self, request_id: str, num_blocks: int, prompt_len: int,
                       output_len: int, arrival_step: int, latency_us: float = 0.0) -> None:
        """Record a prefill event for a request."""
        self._prefill_count += 1
        self._total_prefill_blocks += num_blocks
        self._prefill_total_latency_us += latency_us
        self.requests[request_id] = RequestMetrics(
            request_id=request_id,
            prompt_len=prompt_len,
            output_len=output_len,
            arrival_step=arrival_step,
        )

    def record_request_access(self, request_id: str, tier_name: str,
                              latency_us: float) -> None:
        """Record an access attributed to a specific request."""
        if request_id in self.requests:
            req = self.requests[request_id]
            req.total_accesses += 1
            if tier_name == "gpu":
                req.gpu_hits += 1
            elif tier_name == "cpu":
                req.cpu_hits += 1
            elif tier_name == "nvme":
                req.nvme_hits += 1
            else:
                req.misses += 1
            # Update running average
            n = req.total_accesses
            req.avg_latency_us = (req.avg_latency_us * (n - 1) + latency_us) / n

    def record_request_finish(self, request_id: str, finished_step: int) -> None:
        """Record that a request has completed."""
        if request_id in self.requests:
            self.requests[request_id].finished_step = finished_step

    # ---- summary ----

    def summary(self) -> dict:
        """Return an aggregate summary of all collected metrics."""
        total = self.total_accesses or 1
        return {
            "accesses": self.total_accesses,
            "hit_counts": dict(self.hits),
            "misses": self.misses,
            "hit_rates": {
                name: round(self.hits.get(name, 0) / total, 4)
                for name in ("gpu", "cpu", "nvme")
            },
            "miss_rate": round(self.misses / total, 4),
            "avg_latency_us": round(self.total_latency_us / total, 2),
            "migrations": {
                "up": self.migrations_up,
                "down": self.migrations_down,
                "total": self.migrations_up + self.migrations_down,
            },
            "migration_bytes_gb": round(self.migration_bytes / 1e9, 4),
            "final_evictions": self.final_evictions,
            "prefetch": {
                "issued": self.prefetch_issued,
                "used": self.prefetch_used,
                "accuracy": (
                    round(self.prefetch_used / self.prefetch_issued, 4)
                    if self.prefetch_issued else 0.0
                ),
            },
            "prefill": {
                "count": self._prefill_count,
                "total_blocks": self._total_prefill_blocks,
                "avg_latency_us": (
                    round(self._prefill_total_latency_us / self._prefill_count, 2)
                    if self._prefill_count else 0.0
                ),
            },
            "prefix_cache": {
                "hits": self.prefix_hits,
                "misses": self.prefix_misses,
                "total": self.prefix_hits + self.prefix_misses,
                "hit_rate": (
                    round(self.prefix_hits / max(1, self.prefix_hits + self.prefix_misses), 4)
                ),
            },
            "recompute": {
                "count": self.recomputes,
                "total_latency_us": round(self.recompute_total_latency_us, 2),
                "total_bytes_gb": round(self.recompute_total_bytes / 1e9, 4),
                "by_source": dict(self.recompute_by_source),
                "avg_latency_us": (
                    round(self.recompute_total_latency_us / self.recomputes, 2)
                    if self.recomputes else 0.0
                ),
            },
            "requests": {
                "total": len(self.requests),
                "completed": sum(1 for r in self.requests.values() if r.finished_step >= 0),
            },
            "kv_events": dict(self.event_counts),
            "compression": {
                "compressions": self.compressions,
                "decompressions": self.decompressions,
                "compression_latency_us": round(self.compression_latency_us, 2),
                "decompression_latency_us": round(self.decompression_latency_us, 2),
                "bytes_saved": self.compression_bytes_saved,
                "bytes_saved_gb": round(self.compression_bytes_saved / 1e9, 4),
                "original_bytes_gb": round(self.compression_original_bytes / 1e9, 4),
                "overall_ratio": (
                    round(self.compression_original_bytes / max(1, self.compression_original_bytes - self.compression_bytes_saved), 2)
                ),
                "by_method": dict(self.compression_by_method),
                "by_bits": {str(k): v for k, v in self.compression_by_bits.items()},
            },
        }

    def context_extension_factor(self, gpu_only_blocks: int) -> float:
        """Compute effective context length extension factor.

        Args:
            gpu_only_blocks: The max blocks GPU can hold without tiering.

        Returns:
            Ratio: (total blocks processed) / (gpu_only_blocks).
            > 1.0 means the tiered system handled more context than
            GPU-only could.
        """
        if gpu_only_blocks <= 0:
            return 1.0
        total_blocks = sum(len(t.blocks) for t in [])  # placeholder
        # Simplified: use total_accesses / expected GPU-only accesses
        # A better approach is tracked in the engine based on peak blocks
        return round(self.total_accesses / max(1, gpu_only_blocks * 10), 2)

    def reset(self) -> None:
        """Reset all metrics (for a new simulation run)."""
        self.__init__()
