"""Metrics reporter — format and output simulation results."""

from __future__ import annotations

import json
import sys
from typing import Optional, TextIO, TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.metrics.collector import MetricsCollector


class MetricsReporter:
    """Format and output simulation metrics in multiple formats.

    Usage::

        reporter = MetricsReporter(collector)
        reporter.print_console()
        reporter.write_json("results.json")
        reporter.write_csv("timeline.csv")
    """

    def __init__(self, collector: "MetricsCollector") -> None:
        self.collector = collector

    def print_console(self, file: Optional[TextIO] = None) -> None:
        """Pretty-print a summary table to the console."""
        out = file or sys.stdout
        s = self.collector.summary()

        print("", file=out)
        print("=" * 62, file=out)
        print("  KV Cache Simulator -- Results", file=out)
        print("=" * 62, file=out)

        # Hit rates
        print(f"\n  -- Cache Performance --", file=out)
        print(f"  Total accesses:        {s['accesses']:>10d}", file=out)
        print(f"  GPU hit rate:          {s['hit_rates']['gpu']:>10.2%}", file=out)
        print(f"  CPU hit rate:          {s['hit_rates']['cpu']:>10.2%}", file=out)
        print(f"  NVMe hit rate:         {s['hit_rates']['nvme']:>10.2%}", file=out)
        print(f"  Miss rate:             {s['miss_rate']:>10.2%}", file=out)
        print(f"  Avg access latency:    {s['avg_latency_us']:>10.2f} us", file=out)

        # Migrations
        print(f"\n  -- Data Movement --", file=out)
        print(f"  Promotions (up):       {s['migrations']['up']:>10d}", file=out)
        print(f"  Demotions (down):      {s['migrations']['down']:>10d}", file=out)
        print(f"  Total migrations:      {s['migrations']['total']:>10d}", file=out)
        print(f"  Data transferred:      {s['migration_bytes_gb']:>10.4f} GB", file=out)
        print(f"  Final evictions:       {s['final_evictions']:>10d}", file=out)

        # Prefetch
        if s['prefetch']['issued'] > 0:
            print(f"\n  -- Prefetch --", file=out)
            print(f"  Prefetch issued:       {s['prefetch']['issued']:>10d}", file=out)
            print(f"  Prefetch used:         {s['prefetch']['used']:>10d}", file=out)
            print(f"  Prefetch accuracy:     {s['prefetch']['accuracy']:>10.2%}", file=out)

        # Recompute
        rc = s.get("recompute", {})
        if rc.get("count", 0) > 0:
            print(f"\n  -- Recompute --", file=out)
            print(f"  Blocks recomputed:     {rc['count']:>10d}", file=out)
            print(f"  Recompute latency:     {rc['total_latency_us']:>10.2f} us", file=out)
            print(f"  Data recomputed:       {rc['total_bytes_gb']:>10.4f} GB", file=out)
            if rc.get("by_source"):
                for src, cnt in rc["by_source"].items():
                    print(f"    from {src}:           {cnt:>10d}", file=out)
            print(f"  Avg recompute time:    {rc['avg_latency_us']:>10.2f} us/block", file=out)

        # Requests
        print(f"\n  -- Requests --", file=out)
        print(f"  Total requests:        {s['requests']['total']:>10d}", file=out)
        print(f"  Completed requests:    {s['requests']['completed']:>10d}", file=out)
        print(f"  Prefill count:         {s['prefill']['count']:>10d}", file=out)

        print(f"\n{'=' * 62}\n", file=out)

    def to_dict(self) -> dict:
        """Return the full summary as a dictionary."""
        return self.collector.summary()

    def to_json(self, indent: int = 2) -> str:
        """Return the summary as a JSON string."""
        return json.dumps(self.collector.summary(), indent=indent, ensure_ascii=False)

    def write_json(self, path: str) -> None:
        """Write the summary to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json() + "\n")

    def timeline_to_csv(self) -> str:
        """Export the per-step timeline as CSV text."""
        timeline = self.collector.timeline
        if not timeline:
            return "step,gpu_hits,cpu_hits,nvme_hits,misses,total,latency_us,active_req,gpu_used,cpu_used,nvme_used,mig_up,mig_down,prefetch_issued,prefetch_used,final_evictions,recomputes,recompute_latency_us\n"

        header = ("step,gpu_hits,cpu_hits,nvme_hits,misses,total_accesses,"
                  "latency_us,active_requests,gpu_used,cpu_used,nvme_used,"
                  "migrations_up,migrations_down,prefetch_issued,prefetch_used,"
                  "final_evictions,recomputes,recompute_latency_us\n")
        rows = []
        for r in timeline:
            rows.append(
                f"{r.step},{r.gpu_hits},{r.cpu_hits},{r.nvme_hits},{r.misses},"
                f"{r.total_accesses},{r.latency_us:.1f},{r.active_requests},"
                f"{r.gpu_used},{r.cpu_used},{r.nvme_used},"
                f"{r.migrations_up},{r.migrations_down},"
                f"{r.prefetch_issued},{r.prefetch_used},{r.final_evictions},"
                f"{r.recomputes},{r.recompute_latency_us:.1f}"
            )
        return header + "\n".join(rows) + "\n"

    def write_csv(self, path: str) -> None:
        """Write the per-step timeline to a CSV file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.timeline_to_csv())
