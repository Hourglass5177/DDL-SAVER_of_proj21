#!/usr/bin/env python3
"""Unified CLI for the KV Cache simulator.

Supports running simulations with configurable models, hierarchies,
policies, and workloads.  Results are printed to stdout and optionally
exported as JSON/CSV.

Usage:
    python -m src.simulator.cli --model llama-7b --steps 200
    python -m src.simulator.cli --config experiments/configs/baseline.yaml
    python -m src.simulator.cli --model qwen2.5-1.5b --policy lru --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

# Add repo root to path so imports work from any directory
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.simulator.core.engine import SimulationEngine
from src.simulator.memory.hierarchy import MemoryHierarchy, GPU, CPU, NVME
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config, list_models, ModelConfig
from src.simulator.metrics.collector import MetricsCollector
from src.simulator.metrics.reporter import MetricsReporter
from src.simulator.workload.generator import (
    WorkloadConfig,
    WorkloadGenerator,
    generate_simple_workload,
)
from src.simulator.policy.eviction import (
    LRUEviction,
    LFUEviction,
    FIFOEviction,
    GreedyEviction,
)
from src.simulator.policy.placement import (
    AlwaysGPUPlacement,
    AdaptivePlacement,
)
from src.simulator.policy.migration import (
    NoMigration,
    PromoteOnAccess,
    LazyDemotion,
)
from src.simulator.policy.prefetch import (
    NoPrefetch,
    SequentialPrefetch,
    NextTokenPrefetch,
)

# ---- policy registry ----

EVICTION_POLICIES: Dict[str, type] = {
    "lru": LRUEviction,
    "lfu": LFUEviction,
    "fifo": FIFOEviction,
    "greedy": GreedyEviction,
}

PLACEMENT_POLICIES: Dict[str, type] = {
    "always-gpu": AlwaysGPUPlacement,
    "adaptive": AdaptivePlacement,
}

MIGRATION_POLICIES: Dict[str, type] = {
    "none": NoMigration,
    "promote-on-access": PromoteOnAccess,
    "lazy-demotion": LazyDemotion,
}

PREFETCH_POLICIES: Dict[str, type] = {
    "none": NoPrefetch,
    "sequential": SequentialPrefetch,
    "next-token": NextTokenPrefetch,
}


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Three-tier KV Cache Simulator for LLM inference workloads",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick run with defaults
  python -m src.simulator.cli

  # Custom model and workload
  python -m src.simulator.cli --model llama-7b --num-requests 64 --steps 500

  # Compare policies
  python -m src.simulator.cli --eviction lru --prefetch sequential
  python -m src.simulator.cli --eviction lfu --prefetch none

  # Export results
  python -m src.simulator.cli --output results.json --csv timeline.csv
        """,
    )

    # Model
    parser.add_argument("--model", type=str, default="qwen2.5-1.5b",
                        help="Model preset (default: qwen2.5-1.5b)")
    parser.add_argument("--block-size", type=int, default=16,
                        help="Tokens per KV block (default: 16)")
    parser.add_argument("--list-models", action="store_true",
                        help="List available model presets and exit")

    # Hierarchy
    parser.add_argument("--gpu-blocks", type=int, default=128,
                        help="GPU tier capacity in blocks (default: 128)")
    parser.add_argument("--cpu-blocks", type=int, default=512,
                        help="CPU tier capacity in blocks (default: 512)")
    parser.add_argument("--nvme-blocks", type=int, default=2048,
                        help="NVMe tier capacity in blocks (default: 2048)")
    parser.add_argument("--gpu-latency", type=float, default=1.0,
                        help="GPU access latency in µs (default: 1.0)")
    parser.add_argument("--cpu-latency", type=float, default=20.0,
                        help="CPU access latency in µs (default: 20.0)")
    parser.add_argument("--nvme-latency", type=float, default=200.0,
                        help="NVMe access latency in µs (default: 200.0)")

    # Policies
    parser.add_argument("--eviction", type=str, default="lru",
                        choices=list(EVICTION_POLICIES),
                        help="Eviction policy (default: lru)")
    parser.add_argument("--placement", type=str, default="always-gpu",
                        choices=list(PLACEMENT_POLICIES),
                        help="Placement policy (default: always-gpu)")
    parser.add_argument("--migration", type=str, default="promote-on-access",
                        choices=list(MIGRATION_POLICIES),
                        help="Migration policy (default: promote-on-access)")
    parser.add_argument("--prefetch", type=str, default="none",
                        choices=list(PREFETCH_POLICIES),
                        help="Prefetch policy (default: none)")

    # Workload
    parser.add_argument("--num-requests", type=int, default=32,
                        help="Number of inference requests (default: 32)")
    parser.add_argument("--arrival-pattern", type=str, default="poisson",
                        choices=["poisson", "burst", "uniform"],
                        help="Request arrival pattern (default: poisson)")
    parser.add_argument("--arrival-rate", type=float, default=3.0,
                        help="Arrival interval for poisson (default: 3.0)")
    parser.add_argument("--prompt-len-min", type=int, default=128,
                        help="Minimum prompt length in tokens (default: 128)")
    parser.add_argument("--prompt-len-max", type=int, default=2048,
                        help="Maximum prompt length in tokens (default: 2048)")
    parser.add_argument("--output-len-min", type=int, default=64,
                        help="Minimum output length in tokens (default: 64)")
    parser.add_argument("--output-len-max", type=int, default=1024,
                        help="Maximum output length in tokens (default: 1024)")
    parser.add_argument("--prompt-len-dist", type=str, default="zipf",
                        choices=["uniform", "normal", "zipf", "fixed"],
                        help="Prompt length distribution (default: zipf)")
    parser.add_argument("--output-len-dist", type=str, default="zipf",
                        choices=["uniform", "normal", "zipf", "fixed"],
                        help="Output length distribution (default: zipf)")
    parser.add_argument("--prefix-share-ratio", type=float, default=0.0,
                        help="Fraction of requests sharing a prefix (default: 0.0)")

    # Simple workload mode (overrides distribution settings)
    parser.add_argument("--simple", action="store_true",
                        help="Use simple fixed-length workload")

    # Output
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Write JSON summary to file")
    parser.add_argument("--csv", type=str, default=None,
                        help="Write per-step timeline CSV to file")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose output")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")

    return parser.parse_args(argv)


def build_hierarchy(args: argparse.Namespace) -> MemoryHierarchy:
    """Build the memory hierarchy from CLI arguments."""
    return MemoryHierarchy(tiers=[
        MemoryTier(
            name="gpu",
            capacity_blocks=args.gpu_blocks,
            latency_us=args.gpu_latency,
            read_bw_gbps=1500.0,
            write_bw_gbps=1500.0,
        ),
        MemoryTier(
            name="cpu",
            capacity_blocks=args.cpu_blocks,
            latency_us=args.cpu_latency,
            read_bw_gbps=16.0,
            write_bw_gbps=16.0,
        ),
        MemoryTier(
            name="nvme",
            capacity_blocks=args.nvme_blocks,
            latency_us=args.nvme_latency,
            read_bw_gbps=4.0,
            write_bw_gbps=3.0,
        ),
    ])


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    # Special: list models and exit
    if args.list_models:
        print("Available model presets:")
        for key, name in list_models().items():
            cfg = get_model_config(key)
            bpk = cfg.bytes_per_block / (1024 * 1024)
            print(f"  {key:20s}  {name:20s}  {cfg.num_layers}L {cfg.num_kv_heads}KVH  "
                  f"{cfg.head_dim}D  ~{bpk:.1f} MB/block")
        return 0

    # Build components
    model_cfg = get_model_config(args.model)
    model_cfg.block_size = args.block_size
    hierarchy = build_hierarchy(args)

    placement = PLACEMENT_POLICIES[args.placement]()
    eviction = EVICTION_POLICIES[args.eviction]()
    migration = MIGRATION_POLICIES[args.migration]()
    prefetch = PREFETCH_POLICIES[args.prefetch]()

    # Generate workload
    if args.simple:
        requests = generate_simple_workload(
            num_requests=args.num_requests,
            prompt_len=args.prompt_len_max,
            output_len=args.output_len_max,
            arrival_interval=max(1, int(args.arrival_rate)),
            seed=args.seed,
        )
    else:
        workload_cfg = WorkloadConfig(
            num_requests=args.num_requests,
            arrival_pattern=args.arrival_pattern,
            arrival_rate=args.arrival_rate,
            prompt_len_dist=args.prompt_len_dist,
            prompt_len_min=args.prompt_len_min,
            prompt_len_max=args.prompt_len_max,
            output_len_dist=args.output_len_dist,
            output_len_min=args.output_len_min,
            output_len_max=args.output_len_max,
            prefix_share_ratio=args.prefix_share_ratio,
            seed=args.seed,
        )
        gen = WorkloadGenerator(seed=args.seed)
        requests = gen.generate(workload_cfg)

    # Create and run engine
    engine = SimulationEngine(
        model_cfg=model_cfg,
        hierarchy=hierarchy,
        placement=placement,
        eviction=eviction,
        migration=migration,
        prefetch=prefetch,
        block_size=args.block_size,
        seed=args.seed,
    )

    engine.submit_requests(requests)

    if args.verbose:
        print(f"Model: {model_cfg.name} ({model_cfg.num_layers}L, "
              f"{model_cfg.num_kv_heads}KVH, {model_cfg.head_dim}D)", file=sys.stderr)
        print(f"Block size: {args.block_size} tokens, "
              f"{model_cfg.bytes_per_block / (1024 * 1024):.1f} MB/block", file=sys.stderr)
        print(f"GPU: {args.gpu_blocks} blocks ≈ "
              f"{args.gpu_blocks * model_cfg.bytes_per_block / (1024**3):.1f} GB", file=sys.stderr)
        print(f"CPU: {args.cpu_blocks} blocks, NVMe: {args.nvme_blocks} blocks", file=sys.stderr)
        print(f"Policies: placement={args.placement}, eviction={args.eviction}, "
              f"migration={args.migration}, prefetch={args.prefetch}", file=sys.stderr)
        print(f"Requests: {args.num_requests}, seed={args.seed}", file=sys.stderr)
        print(f"Running simulation...", file=sys.stderr)

    engine.run()

    if args.verbose:
        print(f"Done. {engine._step} steps, {engine.finished_count}/{engine.total_requests} "
              f"requests completed.", file=sys.stderr)

    # Report
    reporter = MetricsReporter(engine.metrics)
    reporter.print_console()

    # Export
    if args.output:
        reporter.write_json(args.output)
        if args.verbose:
            print(f"JSON summary written to {args.output}", file=sys.stderr)

    if args.csv:
        reporter.write_csv(args.csv)
        if args.verbose:
            print(f"CSV timeline written to {args.csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
