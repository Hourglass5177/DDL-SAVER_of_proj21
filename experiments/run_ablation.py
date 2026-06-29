#!/usr/bin/env python3
"""Ablation experiment runner for KV Cache loading/eviction strategy comparison.

Runs a matrix of experiments across trace scenarios × eviction strategies ×
loading strategies, then reports comparative metrics.

Usage:
    # Run full ablation (all combinations)
    python experiments/run_ablation.py --all

    # Ablation groups (per the stage-3 plan)
    python experiments/run_ablation.py --group baseline
    python experiments/run_ablation.py --group eviction-only
    python experiments/run_ablation.py --group loading-only
    python experiments/run_ablation.py --group combined

    # Single configuration
    python experiments/run_ablation.py --trace multi_turn_dialogue \\
        --eviction lru --loading load-or-recompute

    # Export results
    python experiments/run_ablation.py --all --output results.json --csv timeline/

Output:
    - Console table with comparative metrics (GPU hit rate, avg latency,
      recompute count, migration volume)
    - Optional JSON summary and per-experiment CSV timelines.

Design (stage-3 plan, Li Jinxuan):
    ┌──────────────────────┬──────────────────────────────────────────┐
    │ Ablation group       │ Configurations                           │
    ├──────────────────────┼──────────────────────────────────────────┤
    │ baseline             │ LRU + FixedChunk (LMCache default)       │
    │ eviction-only        │ Vary eviction, fix FixedChunk loading    │
    │ loading-only         │ Vary loading, fix LRU eviction           │
    │ combined             │ Best eviction × best loading cross       │
    └──────────────────────┴──────────────────────────────────────────┘
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.simulator.core.engine import SimulationEngine
from src.simulator.memory.hierarchy import MemoryHierarchy, GPU, CPU, NVME
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config
from src.simulator.metrics.reporter import MetricsReporter
from src.simulator.workload.traces import (
    list_traces,
    generate_trace,
    records_to_requests,
)
from src.simulator.policy.eviction import (
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
    SharedAwareEviction,
    CompletionAwareEviction,
    PrefixChainEviction,
    HybridEviction,
    CLOCKEviction,
    SIEVEviction,
    HyperbolicEviction,
    GDSFEviction,
    LRU2Eviction,
    SLRUEviction,
    CacheLib2QEviction,
    ARCEviction,
    MQEviction,
    AdaptiveHybridEviction,
)
from src.simulator.policy.placement import AlwaysGPUPlacement
from src.simulator.policy.migration import PromoteOnAccess
from src.simulator.policy.prefetch import (
    NoPrefetch,
    SequentialPrefetch,
    NextTokenPrefetch,
    PriorityAwarePrefetch,
    PredictivePrefetch,
    HistoryPatternPrefetch,
    BudgetAwarePrefetch,
    EvictionCoordinatedPrefetch,
    CompletionAwarePrefetch,
    LookaheadPrefetch,
    HybridPrefetch,
    AdaptivePrefetch,
)
from src.simulator.policy.loading import (
    FixedChunkLoading,
    AdaptiveChunkLoading,
    LoadOrRecompute,
    EvictionAwareLoading,
    PriorityChunkLoading,
    PrefetchCoordinatedLoading,
    BandwidthAdaptiveLoading,
    TierAwareLoading,
    CompletionAwareLoading,
    CostBenefitLoading,
    HybridLoading,
    AdaptiveLoadOrRecompute,
)

# ── Policy registries (extend when new strategies are added) ──────────

EVICTION_POLICIES: Dict[str, type] = {
    "lru": LRUEviction,
    "lfu": LFUEviction,
    "fifo": FIFOEviction,
    "greedy": GreedyEviction,
    "shared-aware": SharedAwareEviction,
    "completion-aware": CompletionAwareEviction,
    "prefix-chain": PrefixChainEviction,
    "hybrid": HybridEviction,
    "clock": CLOCKEviction,
    "sieve": SIEVEviction,
    "hyperbolic": HyperbolicEviction,
    "gdsf": GDSFEviction,
    "lru-2": LRU2Eviction,
    "slru": SLRUEviction,
    "cachelib-2q": CacheLib2QEviction,
    "arc": ARCEviction,
    "mq": MQEviction,
    "adaptive-hybrid": AdaptiveHybridEviction,
}

LOADING_POLICIES: Dict[str, type] = {
    "fixed-chunk": FixedChunkLoading,
    "adaptive-chunk": AdaptiveChunkLoading,
    "load-or-recompute": LoadOrRecompute,
    "eviction-aware": EvictionAwareLoading,
    "priority-chunk": PriorityChunkLoading,
    "prefetch-coordinated": PrefetchCoordinatedLoading,
    "bandwidth-adaptive": BandwidthAdaptiveLoading,
    "tier-aware": TierAwareLoading,
    "completion-aware": CompletionAwareLoading,
    "cost-benefit": CostBenefitLoading,
    "hybrid": HybridLoading,
    "adaptive-load-or-recompute": AdaptiveLoadOrRecompute,
}

PREFETCH_POLICIES: Dict[str, type] = {
    "none": NoPrefetch,
    "sequential": SequentialPrefetch,
    "next-token": NextTokenPrefetch,
    "priority-aware": PriorityAwarePrefetch,
    "predictive": PredictivePrefetch,
    "history-pattern": HistoryPatternPrefetch,
    "budget-aware": BudgetAwarePrefetch,
    "eviction-coordinated": EvictionCoordinatedPrefetch,
    "completion-aware": CompletionAwarePrefetch,
    "lookahead": LookaheadPrefetch,
    "hybrid": HybridPrefetch,
    "adaptive": AdaptivePrefetch,
}

# Trace scenarios (subset for ablation; add more as needed)
DEFAULT_TRACES = [
    "multi_turn_dialogue",
    "rag_long_doc",
    "agent_tool_call",
    "zipf_stress",
    "beam_search",
]

# ── Ablation groups ──────────────────────────────────────────────────

# Each group defines the (eviction, loading) pairs to test.
# The key is the group label; the value is a list of (eviction_key, loading_key).
ABLATION_GROUPS: Dict[str, List[tuple]] = {
    "baseline": [
        ("lru", "fixed-chunk"),
    ],
    "eviction-only": [
        ("lru", "fixed-chunk"),
        ("lfu", "fixed-chunk"),
        ("fifo", "fixed-chunk"),
        ("greedy", "fixed-chunk"),
        ("shared-aware", "fixed-chunk"),
        ("completion-aware", "fixed-chunk"),
        ("prefix-chain", "fixed-chunk"),
        ("hybrid", "fixed-chunk"),
        ("clock", "fixed-chunk"),
        ("sieve", "fixed-chunk"),
        ("hyperbolic", "fixed-chunk"),
        ("gdsf", "fixed-chunk"),
        ("lru-2", "fixed-chunk"),
    ],
    "loading-only": [
        ("lru", "fixed-chunk"),
        ("lru", "adaptive-chunk"),
        ("lru", "load-or-recompute"),
    ],
    "prefetch-only": [
        ("lru", "fixed-chunk"),
    ],
    "combined": [
        ("lru", "fixed-chunk"),
        ("lru", "adaptive-chunk"),
        ("lru", "load-or-recompute"),
        ("lfu", "fixed-chunk"),
        ("lfu", "adaptive-chunk"),
        ("lfu", "load-or-recompute"),
        ("greedy", "fixed-chunk"),
        ("greedy", "adaptive-chunk"),
        ("greedy", "load-or-recompute"),
        ("shared-aware", "fixed-chunk"),
        ("shared-aware", "adaptive-chunk"),
        ("shared-aware", "load-or-recompute"),
        ("completion-aware", "fixed-chunk"),
        ("completion-aware", "adaptive-chunk"),
        ("completion-aware", "load-or-recompute"),
        ("prefix-chain", "fixed-chunk"),
        ("hybrid", "fixed-chunk"),
        ("hybrid", "adaptive-chunk"),
        ("hybrid", "load-or-recompute"),
    ],
}

# ── Result dataclass ──────────────────────────────────────────────────

@dataclass
class ExperimentResult:
    """Aggregate metrics from one simulation run."""
    trace: str
    eviction: str
    loading: str
    model: str

    # Core metrics
    gpu_hit_rate: float = 0.0
    cpu_hit_rate: float = 0.0
    nvme_hit_rate: float = 0.0
    miss_rate: float = 0.0
    avg_latency_us: float = 0.0

    # Movement
    migrations_up: int = 0
    migrations_down: int = 0
    migration_bytes_gb: float = 0.0
    final_evictions: int = 0

    # Recompute
    recompute_count: int = 0
    recompute_latency_us: float = 0.0

    # Prefetch
    prefetch_accuracy: float = 0.0

    # Requests
    total_requests: int = 0
    completed_requests: int = 0
    total_steps: int = 0

    # Metadata
    wall_time_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "trace": self.trace,
            "eviction": self.eviction,
            "loading": self.loading,
            "model": self.model,
            "gpu_hit_rate": self.gpu_hit_rate,
            "cpu_hit_rate": self.cpu_hit_rate,
            "nvme_hit_rate": self.nvme_hit_rate,
            "miss_rate": self.miss_rate,
            "avg_latency_us": self.avg_latency_us,
            "migrations_up": self.migrations_up,
            "migrations_down": self.migrations_down,
            "migration_bytes_gb": self.migration_bytes_gb,
            "final_evictions": self.final_evictions,
            "recompute_count": self.recompute_count,
            "recompute_latency_us": self.recompute_latency_us,
            "prefetch_accuracy": self.prefetch_accuracy,
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "total_steps": self.total_steps,
            "wall_time_s": self.wall_time_s,
            "error": self.error,
        }


# ── Experiment runner ────────────────────────────────────────────────

def run_experiment(
    *,
    trace_type: str,
    eviction_key: str,
    loading_key: str,
    prefetch_key: str = "none",
    model_name: str = "qwen2.5-1.5b",
    gpu_blocks: int = 128,
    cpu_blocks: int = 512,
    nvme_blocks: int = 2048,
    seed: int = 42,
    trace_params: Optional[dict] = None,
    csv_dir: Optional[str] = None,
) -> ExperimentResult:
    """Run one simulation experiment and return aggregated metrics.

    Args:
        trace_type: Trace scenario name (e.g. 'multi_turn_dialogue').
        eviction_key: Eviction policy key (e.g. 'lru').
        loading_key: Loading policy key (e.g. 'fixed-chunk').
        model_name: Model preset key.
        gpu_blocks: GPU tier capacity in blocks.
        cpu_blocks: CPU tier capacity in blocks.
        nvme_blocks: NVMe tier capacity in blocks.
        seed: Random seed for reproducibility.
        trace_params: Override trace scenario parameters.
        csv_dir: If set, write per-step CSV to this directory.

    Returns:
        ExperimentResult with aggregated metrics.
    """
    label = f"{trace_type} | {eviction_key} | {loading_key}"
    t0 = time.perf_counter()

    try:
        # Build components
        model_cfg = get_model_config(model_name)
        hierarchy = MemoryHierarchy(tiers=[
            MemoryTier(name="gpu", capacity_blocks=gpu_blocks,
                       latency_us=1.0, read_bw_gbps=1500.0, write_bw_gbps=1500.0),
            MemoryTier(name="cpu", capacity_blocks=cpu_blocks,
                       latency_us=20.0, read_bw_gbps=16.0, write_bw_gbps=16.0),
            MemoryTier(name="nvme", capacity_blocks=nvme_blocks,
                       latency_us=200.0, read_bw_gbps=4.0, write_bw_gbps=3.0),
        ])

        placement = AlwaysGPUPlacement()
        eviction = EVICTION_POLICIES[eviction_key]()
        migration = PromoteOnAccess()
        prefetch = PREFETCH_POLICIES[prefetch_key]()
        loading = LOADING_POLICIES[loading_key]()

        # Generate trace workload
        params = trace_params or {}
        params.setdefault("block_size", model_cfg.block_size)
        if seed is not None:
            params.setdefault("seed", seed)
        trace_records = generate_trace(trace_type, **params)
        requests = records_to_requests(trace_records)

        # Create and run engine
        engine = SimulationEngine(
            model_cfg=model_cfg,
            hierarchy=hierarchy,
            placement=placement,
            eviction=eviction,
            migration=migration,
            prefetch=prefetch,
            loading=loading,
            block_size=model_cfg.block_size,
        )
        engine.submit_requests(requests)
        engine.run()

        # Collect results
        s = engine.metrics.summary()
        wall_time_s = time.perf_counter() - t0

        result = ExperimentResult(
            trace=trace_type,
            eviction=eviction_key,
            loading=loading_key,
            model=model_name,
            gpu_hit_rate=s["hit_rates"]["gpu"],
            cpu_hit_rate=s["hit_rates"]["cpu"],
            nvme_hit_rate=s["hit_rates"]["nvme"],
            miss_rate=s["miss_rate"],
            avg_latency_us=s["avg_latency_us"],
            migrations_up=s["migrations"]["up"],
            migrations_down=s["migrations"]["down"],
            migration_bytes_gb=s["migration_bytes_gb"],
            final_evictions=s["final_evictions"],
            recompute_count=s["recompute"]["count"],
            recompute_latency_us=s["recompute"]["total_latency_us"],
            prefetch_accuracy=s["prefetch"]["accuracy"],
            total_requests=s["requests"]["total"],
            completed_requests=s["requests"]["completed"],
            total_steps=engine.current_step,
            wall_time_s=wall_time_s,
        )

        # Optional CSV export
        if csv_dir:
            csv_path = Path(csv_dir) / f"{trace_type}_{eviction_key}_{loading_key}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            reporter = MetricsReporter(engine.metrics)
            reporter.write_csv(str(csv_path))

        return result

    except Exception as exc:
        wall_time_s = time.perf_counter() - t0
        return ExperimentResult(
            trace=trace_type,
            eviction=eviction_key,
            loading=loading_key,
            model=model_name,
            wall_time_s=wall_time_s,
            error=str(exc),
        )


def run_ablation(
    *,
    traces: List[str],
    eviction_keys: List[str],
    loading_keys: List[str],
    model_name: str = "qwen2.5-1.5b",
    gpu_blocks: int = 128,
    cpu_blocks: int = 512,
    nvme_blocks: int = 2048,
    seed: int = 42,
    csv_dir: Optional[str] = None,
) -> List[ExperimentResult]:
    """Run a full ablation matrix: traces × evictions × loadings.

    Returns a list of ExperimentResult, one per combination.
    """
    results: List[ExperimentResult] = []
    total = len(traces) * len(eviction_keys) * len(loading_keys)
    n = 0

    for trace in traces:
        for ev_key in eviction_keys:
            for ld_key in loading_keys:
                n += 1
                label = f"[{n}/{total}] {trace} | {ev_key} | {ld_key}"
                print(f"  {label} ...", end=" ", flush=True)
                result = run_experiment(
                    trace_type=trace,
                    eviction_key=ev_key,
                    loading_key=ld_key,
                    model_name=model_name,
                    gpu_blocks=gpu_blocks,
                    cpu_blocks=cpu_blocks,
                    nvme_blocks=nvme_blocks,
                    seed=seed,
                    csv_dir=csv_dir,
                )
                results.append(result)
                if result.error:
                    print(f"ERROR: {result.error}")
                else:
                    print(f"GPU={result.gpu_hit_rate:.2%} "
                          f"lat={result.avg_latency_us:.1f}us "
                          f"recomp={result.recompute_count} "
                          f"({result.wall_time_s:.1f}s)")

    return results


# ── Reporting ────────────────────────────────────────────────────────

def print_results_table(results: List[ExperimentResult]) -> None:
    """Print a formatted comparison table."""
    if not results:
        print("No results to display.")
        return

    # Filter out errors
    valid = [r for r in results if r.error is None]
    errors = [r for r in results if r.error is not None]

    if errors:
        print(f"\n  {len(errors)} experiment(s) failed:")
        for r in errors:
            print(f"    {r.trace}/{r.eviction}/{r.loading}: {r.error}")

    if not valid:
        return

    print(f"\n{'=' * 100}")
    print("  Ablation Experiment Results")
    print(f"{'=' * 100}")

    # Header
    print(f"\n{'Trace':<22s} {'Eviction':<12s} {'Loading':<18s} "
          f"{'GPU%':>7s} {'CPU%':>7s} {'NVMe%':>7s} {'Miss%':>7s} "
          f"{'AvgLat':>8s} {'MigUp':>6s} {'MigDn':>6s} {'Recomp':>6s} "
          f"{'Time':>6s}")
    print("-" * 100)

    for r in sorted(valid, key=lambda x: (x.trace, x.eviction, x.loading)):
        print(f"{r.trace:<22s} {r.eviction:<12s} {r.loading:<18s} "
              f"{r.gpu_hit_rate:>6.2%} {r.cpu_hit_rate:>6.2%} "
              f"{r.nvme_hit_rate:>6.2%} {r.miss_rate:>6.2%} "
              f"{r.avg_latency_us:>7.1f}us "
              f"{r.migrations_up:>6d} {r.migrations_down:>6d} "
              f"{r.recompute_count:>6d} "
              f"{r.wall_time_s:>5.1f}s")

    print("-" * 100)

    # Summary by loading strategy
    print(f"\n  -- Summary by Loading Strategy --")
    _print_grouped(valid, "loading", ["gpu_hit_rate", "avg_latency_us",
                   "recompute_count", "migrations_up"])

    # Summary by eviction strategy
    print(f"\n  -- Summary by Eviction Strategy --")
    _print_grouped(valid, "eviction", ["gpu_hit_rate", "avg_latency_us",
                   "final_evictions", "migrations_up"])

    # Ablation comparison
    _print_ablation_analysis(valid)

    print(f"\n{'=' * 100}\n")


def _print_grouped(results: List[ExperimentResult], group_by: str,
                   metrics: List[str]) -> None:
    """Print metric averages grouped by a field."""
    from collections import defaultdict
    groups: Dict[str, List[ExperimentResult]] = defaultdict(list)
    for r in results:
        key = getattr(r, group_by)
        groups[key].append(r)

    header = f"{'Strategy':<20s}"
    for m in metrics:
        header += f" {m:>12s}"
    print(header)
    print("-" * (20 + 13 * len(metrics)))

    for key in sorted(groups):
        items = groups[key]
        n = len(items)
        row = f"{key:<20s}"
        for m in metrics:
            vals = [getattr(r, m) for r in items]
            avg = sum(vals) / n
            if "rate" in m:
                row += f" {avg:>11.2%}"
            elif "latency" in m:
                row += f" {avg:>11.1f}us"
            else:
                row += f" {avg:>11.1f}"
        print(row)


def _print_ablation_analysis(results: List[ExperimentResult]) -> None:
    """Print ablation-specific analysis comparing groups."""
    print(f"\n  -- Ablation Analysis --")

    # Group results
    baseline = [r for r in results if r.eviction == "lru" and r.loading == "fixed-chunk"]
    eviction_varied = [r for r in results if r.loading == "fixed-chunk" and r.eviction != "lru"]
    loading_varied = [r for r in results if r.eviction == "lru" and r.loading != "fixed-chunk"]
    combined = [r for r in results if r.eviction != "lru" or r.loading != "fixed-chunk"]

    def _avg_lat(rs):
        return sum(r.avg_latency_us for r in rs) / len(rs) if rs else 0

    def _avg_gpu(rs):
        return sum(r.gpu_hit_rate for r in rs) / len(rs) if rs else 0

    if baseline:
        bl_lat = _avg_lat(baseline)
        bl_gpu = _avg_gpu(baseline)
        print(f"  Baseline (LRU + FixedChunk):         "
              f"GPU={bl_gpu:.2%}, latency={bl_lat:.1f}us")

    if eviction_varied:
        ev_lat = _avg_lat(eviction_varied)
        ev_gpu = _avg_gpu(eviction_varied)
        d_lat = ev_lat - _avg_lat(baseline) if baseline else 0
        d_gpu = ev_gpu - _avg_gpu(baseline) if baseline else 0
        print(f"  Eviction-only (vary eviction):       "
              f"GPU={ev_gpu:.2%} (Δ{+d_gpu:+.2%}), "
              f"latency={ev_lat:.1f}us (Δ{+d_lat:+.1f}us)")

    if loading_varied:
        ld_lat = _avg_lat(loading_varied)
        ld_gpu = _avg_gpu(loading_varied)
        d_lat = ld_lat - _avg_lat(baseline) if baseline else 0
        d_gpu = ld_gpu - _avg_gpu(baseline) if baseline else 0
        print(f"  Loading-only (vary loading):         "
              f"GPU={ld_gpu:.2%} (Δ{+d_gpu:+.2%}), "
              f"latency={ld_lat:.1f}us (Δ{+d_lat:+.1f}us)")

    # Best overall
    if results:
        best = min(results, key=lambda r: r.avg_latency_us)
        print(f"  Best overall: {best.trace}/{best.eviction}/{best.loading} "
              f"→ latency={best.avg_latency_us:.1f}us, GPU={best.gpu_hit_rate:.2%}")


# ── CLI ──────────────────────────────────────────────────────────────

def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="KV Cache loading/eviction ablation experiment runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/run_ablation.py --all
  python experiments/run_ablation.py --group baseline
  python experiments/run_ablation.py --group loading-only --trace rag_long_doc
  python experiments/run_ablation.py --trace multi_turn_dialogue --loading load-or-recompute
  python experiments/run_ablation.py --all --output results.json --csv-dir timelines/
        """,
    )

    # Experiment selection
    parser.add_argument("--all", action="store_true",
                        help="Run full matrix: all traces × all evictions × all loadings")
    parser.add_argument("--group", type=str, default=None,
                        choices=list(ABLATION_GROUPS),
                        help="Run a predefined ablation group")
    parser.add_argument("--trace", type=str, default=None,
                        choices=DEFAULT_TRACES,
                        help="Specific trace scenario (repeatable)")
    parser.add_argument("--eviction", type=str, default=None,
                        choices=list(EVICTION_POLICIES),
                        help="Specific eviction strategy")
    parser.add_argument("--loading", type=str, default=None,
                        choices=list(LOADING_POLICIES),
                        help="Specific loading strategy")

    # Hardware config
    parser.add_argument("--model", type=str, default="qwen2.5-1.5b",
                        help="Model preset (default: qwen2.5-1.5b)")
    parser.add_argument("--gpu-blocks", type=int, default=128,
                        help="GPU capacity in blocks (default: 128)")
    parser.add_argument("--cpu-blocks", type=int, default=512,
                        help="CPU capacity in blocks (default: 512)")
    parser.add_argument("--nvme-blocks", type=int, default=2048,
                        help="NVMe capacity in blocks (default: 2048)")

    # Output
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Write JSON results to file")
    parser.add_argument("--csv-dir", type=str, default=None,
                        help="Write per-experiment CSV timelines to directory")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")

    args = parser.parse_args(argv)

    # ── Determine experiment matrix ──
    traces: List[str] = []
    eviction_keys: List[str] = []
    loading_keys: List[str] = []

    if args.all:
        traces = DEFAULT_TRACES
        eviction_keys = list(EVICTION_POLICIES)
        loading_keys = list(LOADING_POLICIES)
    elif args.group:
        traces = [args.trace] if args.trace else DEFAULT_TRACES
        pairs = ABLATION_GROUPS[args.group]
        # Deduplicate
        eviction_keys = sorted(set(p[0] for p in pairs))
        loading_keys = sorted(set(p[1] for p in pairs))
    elif args.trace:
        traces = [args.trace]
        eviction_keys = [args.eviction] if args.eviction else ["lru"]
        loading_keys = [args.loading] if args.loading else ["fixed-chunk"]
    else:
        # Default: quick comparison across loading strategies
        traces = DEFAULT_TRACES[:2]  # first 2 traces for speed
        eviction_keys = ["lru"]
        loading_keys = list(LOADING_POLICIES)

    print(f"\nAblation Experiment Matrix:")
    print(f"  Traces:    {traces}")
    print(f"  Evictions: {eviction_keys}")
    print(f"  Loadings:  {loading_keys}")
    print(f"  Model:     {args.model}")
    print(f"  GPU/CPU/NVMe: {args.gpu_blocks}/{args.cpu_blocks}/{args.nvme_blocks} blocks")
    print(f"  Total experiments: {len(traces) * len(eviction_keys) * len(loading_keys)}")
    print()

    # ── Run experiments ──
    results = run_ablation(
        traces=traces,
        eviction_keys=eviction_keys,
        loading_keys=loading_keys,
        model_name=args.model,
        gpu_blocks=args.gpu_blocks,
        cpu_blocks=args.cpu_blocks,
        nvme_blocks=args.nvme_blocks,
        seed=args.seed,
        csv_dir=args.csv_dir,
    )

    # ── Report ──
    print_results_table(results)

    # ── Export ──
    if args.output:
        data = {
            "config": {
                "traces": traces,
                "evictions": eviction_keys,
                "loadings": loading_keys,
                "model": args.model,
                "gpu_blocks": args.gpu_blocks,
                "cpu_blocks": args.cpu_blocks,
                "nvme_blocks": args.nvme_blocks,
                "seed": args.seed,
            },
            "results": [r.to_dict() for r in results],
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Results written to {args.output}")

    # Return non-zero if any experiment failed
    failed = sum(1 for r in results if r.error is not None)
    return min(failed, 1)


if __name__ == "__main__":
    sys.exit(main())
