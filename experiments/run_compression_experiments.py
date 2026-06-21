#!/usr/bin/env python3
"""Compression strategy experiment runner.

Runs the full experiment matrix comparing Direction A (quantization
methods) and Direction B (grading strategies) across multiple workload
scenarios.  Produces structured results for analysis and reporting.

Usage:
    python experiments/run_compression_experiments.py
    python experiments/run_compression_experiments.py --quick  # reduced matrix
    python experiments/run_compression_experiments.py --scenario rag_long_doc
    python experiments/run_compression_experiments.py --output results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.simulator.core.engine import SimulationEngine
from src.simulator.memory.hierarchy import MemoryHierarchy
from src.simulator.memory.tier import MemoryTier
from src.simulator.model.config import get_model_config
from src.simulator.policy.eviction import LRUEviction
from src.simulator.policy.placement import AlwaysGPUPlacement
from src.simulator.policy.migration import PromoteOnAccess
from src.simulator.policy.prefetch import NoPrefetch
from src.simulator.policy.compression import (
    NoCompression,
    UniformCompression,
    LRUGradedCompression,
    HeatThresholdFixed,
    HeatThresholdDynamic,
    TierBoundCompression,
    CompressionConfig,
    QuantMethod,
    compute_theoretical_compression_ratio,
    run_compression_benchmark,
    all_compression_configs,
)
from src.simulator.workload.traces import (
    generate_trace,
    records_to_requests,
)
from src.simulator.workload.generator import (
    WorkloadConfig,
    WorkloadGenerator,
)


# ═══════════════════════════════════════════════════════════════════
# Experiment Matrix Definition
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ExperimentEntry:
    """One experiment configuration in the matrix."""
    name: str                          # short label
    category: str                      # "baseline", "direction_a", "direction_b"
    compression_policy: Any            # policy instance or None
    description: str = ""


def build_experiment_matrix(quick: bool = False) -> Dict[str, List[ExperimentEntry]]:
    """Build a focused experiment matrix grouped by category.

    We intentionally test only 7-8 representative strategies (down from 18):
      - per_channel / per_token individual methods are predictable from
        precision benchmarks and don't need simulation coverage.
      - The key dimensions are: uniform vs heat-graded vs tier-bound,
        and the quantization method × bit-width trade-off.
      - int2 is included as an upper-bound reference for compression ratio
        (semantically unsafe, but useful to calibrate the byte-capacity model).

    Args:
        quick: If True, run only the most essential subset.

    Returns:
        Ordered dict mapping category → list of experiment entries.
    """
    matrix: Dict[str, List[ExperimentEntry]] = OrderedDict()

    # ── Baseline ──
    matrix["Baseline"] = [
        ExperimentEntry(
            name="baseline_none",
            category="Baseline",
            compression_policy=NoCompression(),
            description="No compression (original simulator behavior)",
        ),
    ]

    # ── Direction A: Uniform Quantization (3 strategies) ──
    # Focus on the quantization methods that differ meaningfully:
    #   per_tensor = simplest baseline
    #   kivi_asymmetric = best accuracy (K per-channel + V per-token)
    matrix["Direction A: Uniform"] = [
        ExperimentEntry(
            name="uniform_pt_int8",
            category="Direction A: Uniform",
            compression_policy=UniformCompression(method="per_tensor", bits=8),
            description="Uniform per-tensor int8 — safe, 2× compression",
        ),
        ExperimentEntry(
            name="uniform_kivi_int8",
            category="Direction A: Uniform",
            compression_policy=UniformCompression(method="kivi_asymmetric", bits=8),
            description="Uniform KIVI-asymmetric int8 — best accuracy at 2×",
        ),
        ExperimentEntry(
            name="uniform_pt_int4",
            category="Direction A: Uniform",
            compression_policy=UniformCompression(method="per_tensor", bits=4),
            description="Uniform per-tensor int4 — 4× compression, marginal safety",
        ),
    ]
    if not quick:
        matrix["Direction A: Uniform"].append(
            ExperimentEntry(
                name="uniform_pt_int2",
                category="Direction A: Uniform",
                compression_policy=UniformCompression(method="per_tensor", bits=2),
                description="Uniform per-tensor 2bit — upper bound reference (unsafe)",
            ),
        )

    # ── Direction B: Heat-Graded & Tier-Bound (4 strategies) ──
    matrix["Direction B: Graded"] = [
        ExperimentEntry(
            name="lru_graded",
            category="Direction B: Graded",
            compression_policy=LRUGradedCompression(),
            description="LRU grading baseline (heat tracking, no compression)",
        ),
        ExperimentEntry(
            name="heat_fixed_int8",
            category="Direction B: Graded",
            compression_policy=HeatThresholdFixed(method="kivi_asymmetric", bits=8),
            description="Heat-gated: hot→none, cold→kivi-int8",
        ),
        ExperimentEntry(
            name="heat_dynamic",
            category="Direction B: Graded",
            compression_policy=HeatThresholdDynamic(method="kivi_asymmetric"),
            description="Dynamic: hot→none, warm→int8, cold→int4",
        ),
        ExperimentEntry(
            name="tier_bound",
            category="Direction B: Graded",
            compression_policy=TierBoundCompression(method="kivi_asymmetric"),
            description="Tier-bound: GPU→none, CPU→int8, NVMe→int4",
        ),
    ]

    return matrix


# ═══════════════════════════════════════════════════════════════════
# Scenario Configuration
# ═══════════════════════════════════════════════════════════════════

def build_scenarios(quick: bool = False) -> Dict[str, dict]:
    """Build the workload scenarios for experiments.

    Returns dict mapping scenario name → workload generation kwargs.
    """
    scenarios: Dict[str, dict] = OrderedDict()

    # Scenario 1: Moderate load, moderate reuse
    scenarios["moderate_load"] = {
        "type": "synthetic",
        "num_requests": 32,
        "prompt_len_min": 128,
        "prompt_len_max": 512,
        "output_len_min": 64,
        "output_len_max": 256,
        "arrival_pattern": "poisson",
        "arrival_rate": 3.0,
        "prefix_share_ratio": 0.3,
        "seed": 42,
    }

    # Scenario 2: Heavy load, high contention
    scenarios["heavy_load"] = {
        "type": "synthetic",
        "num_requests": 64,
        "prompt_len_min": 256,
        "prompt_len_max": 1024,
        "output_len_min": 128,
        "output_len_max": 512,
        "arrival_pattern": "burst",
        "arrival_rate": 1.0,
        "prefix_share_ratio": 0.5,
        "seed": 123,
    }

    # Scenario 3: Multi-turn dialogue (high prefix reuse)
    scenarios["multi_turn_dialogue"] = {
        "type": "trace",
        "trace_type": "multi_turn_dialogue",
        "turns": 6,
        "num_sessions": 4,
        "seed": 42,
    }

    if not quick:
        # Scenario 4: RAG long document
        scenarios["rag_long_doc"] = {
            "type": "trace",
            "trace_type": "rag_long_doc",
            "doc_tokens": 4096,
            "num_queries": 8,
            "seed": 42,
        }

        # Scenario 5: Zipf stress test
        scenarios["zipf_stress"] = {
            "type": "trace",
            "trace_type": "zipf_stress",
            "alpha": 1.5,
            "num_requests": 100,
            "seed": 42,
        }

        # Scenario 6: Burst and idle
        scenarios["burst_and_idle"] = {
            "type": "trace",
            "trace_type": "burst_and_idle",
            "burst_size": 12,
            "num_bursts": 5,
            "idle_steps": 30,
            "seed": 42,
        }

    return scenarios


# ═══════════════════════════════════════════════════════════════════
# Simulation Harness
# ═══════════════════════════════════════════════════════════════════

def build_hierarchy(
    gpu_blocks: int = 128,
    cpu_blocks: int = 512,
    nvme_blocks: int = 2048,
    model_cfg: Any = None,
    use_byte_capacity: bool = True,
) -> MemoryHierarchy:
    """Build a standard three-tier hierarchy.

    When *use_byte_capacity* is True and *model_cfg* is provided, tiers
    are configured with capacity_bytes = capacity_blocks × bytes_per_block.
    This allows compressed blocks to occupy fewer bytes, improving
    effective capacity — the core benefit of KV cache compression.

    Args:
        gpu_blocks: Number of blocks in GPU tier (block-count mode fallback).
        cpu_blocks: Number of blocks in CPU tier.
        nvme_blocks: Number of blocks in NVMe tier.
        model_cfg: ModelConfig for byte-size calculation.
        use_byte_capacity: If True, set capacity_bytes on all tiers.
    """
    kwargs: Dict[str, Any] = {}
    if use_byte_capacity and model_cfg is not None:
        bpb = model_cfg.bytes_per_block
        kwargs["gpu_bytes"] = gpu_blocks * bpb
        kwargs["cpu_bytes"] = cpu_blocks * bpb
        kwargs["nvme_bytes"] = nvme_blocks * bpb

    return MemoryHierarchy(tiers=[
        MemoryTier(
            name="gpu",
            capacity_blocks=gpu_blocks,
            capacity_bytes=kwargs.get("gpu_bytes"),
            latency_us=1.0,
            read_bw_gbps=1500.0,
            write_bw_gbps=1500.0,
        ),
        MemoryTier(
            name="cpu",
            capacity_blocks=cpu_blocks,
            capacity_bytes=kwargs.get("cpu_bytes"),
            latency_us=20.0,
            read_bw_gbps=16.0,
            write_bw_gbps=16.0,
        ),
        MemoryTier(
            name="nvme",
            capacity_blocks=nvme_blocks,
            capacity_bytes=kwargs.get("nvme_bytes"),
            latency_us=200.0,
            read_bw_gbps=4.0,
            write_bw_gbps=3.0,
        ),
    ])


def generate_scenario_requests(scenario: dict) -> list:
    """Generate requests for a scenario config."""
    if scenario["type"] == "synthetic":
        cfg = WorkloadConfig(
            num_requests=scenario["num_requests"],
            arrival_pattern=scenario.get("arrival_pattern", "poisson"),
            arrival_rate=scenario.get("arrival_rate", 3.0),
            prompt_len_dist=scenario.get("prompt_len_dist", "zipf"),
            prompt_len_min=scenario.get("prompt_len_min", 128),
            prompt_len_max=scenario.get("prompt_len_max", 1024),
            output_len_dist=scenario.get("output_len_dist", "zipf"),
            output_len_min=scenario.get("output_len_min", 64),
            output_len_max=scenario.get("output_len_max", 512),
            prefix_share_ratio=scenario.get("prefix_share_ratio", 0.0),
            seed=scenario.get("seed", 42),
        )
        gen = WorkloadGenerator(seed=scenario.get("seed", 42))
        return gen.generate(cfg)
    elif scenario["type"] == "trace":
        trace_kwargs = {
            k: v for k, v in scenario.items()
            if k not in ("type", "trace_type")
        }
        records = generate_trace(scenario["trace_type"], **trace_kwargs)
        return records_to_requests(records)
    else:
        raise ValueError(f"Unknown scenario type: {scenario['type']}")


def run_single_experiment(
    entry: ExperimentEntry,
    scenario_name: str,
    scenario: dict,
    model_name: str = "qwen2.5-1.5b",
    gpu_blocks: int = 128,
    cpu_blocks: int = 512,
    nvme_blocks: int = 2048,
    use_byte_capacity: bool = True,
) -> Dict[str, Any]:
    """Run one experiment configuration and return metrics summary.

    Args:
        entry: Experiment entry with compression policy.
        scenario_name: Scenario label.
        scenario: Scenario config dict.
        model_name: Model preset name.
        gpu_blocks: GPU tier block count (or byte-equivalent).
        cpu_blocks: CPU tier block count.
        nvme_blocks: NVMe tier block count.
        use_byte_capacity: If True, tiers use byte-based capacity.

    Returns:
        Dict with metrics summary and metadata.
    """
    model_cfg = get_model_config(model_name)
    hierarchy = build_hierarchy(
        gpu_blocks, cpu_blocks, nvme_blocks,
        model_cfg=model_cfg,
        use_byte_capacity=use_byte_capacity,
    )

    requests = generate_scenario_requests(scenario)

    engine = SimulationEngine(
        model_cfg=model_cfg,
        hierarchy=hierarchy,
        placement=AlwaysGPUPlacement(),
        eviction=LRUEviction(),
        migration=PromoteOnAccess(),
        prefetch=NoPrefetch(),
        compression=entry.compression_policy,
        block_size=16,
        seed=scenario.get("seed", 42),
    )

    engine.submit_requests(requests)
    engine.run()

    summary = engine.summary()

    # Extract key metrics
    comp = summary.get("compression", {})
    sim = summary.get("simulation", {})
    return {
        "experiment": entry.name,
        "category": entry.category,
        "description": entry.description,
        "scenario": scenario_name,
        "model": model_name,
        "simulation_steps": sim.get("total_steps", 0),
        "total_requests": sim.get("total_requests", 0),
        "total_accesses": summary["accesses"],
        "gpu_hit_rate": summary["hit_rates"]["gpu"],
        "cpu_hit_rate": summary["hit_rates"]["cpu"],
        "nvme_hit_rate": summary["hit_rates"]["nvme"],
        "miss_rate": summary["miss_rate"],
        "avg_latency_us": summary["avg_latency_us"],
        "migrations_up": summary["migrations"]["up"],
        "migrations_down": summary["migrations"]["down"],
        "migration_bytes_gb": summary["migration_bytes_gb"],
        "final_evictions": summary["final_evictions"],
        # Compression-specific
        "compressions": comp.get("compressions", 0),
        "decompressions": comp.get("decompressions", 0),
        "compression_ratio": comp.get("overall_ratio", 0.0),
        "bytes_saved_gb": comp.get("bytes_saved_gb", 0.0),
        "compression_latency_us": comp.get("compression_latency_us", 0.0),
        "decompression_latency_us": comp.get("decompression_latency_us", 0.0),
        "compression_by_method": comp.get("by_method", {}),
        "compression_by_bits": comp.get("by_bits", {}),
        # Policy stats
        "policy_stats": entry.compression_policy.get_stats() if hasattr(entry.compression_policy, 'get_stats') else {},
    }


# ═══════════════════════════════════════════════════════════════════
# Precision Benchmark (offline, using compression.py directly)
# ═══════════════════════════════════════════════════════════════════

def run_precision_benchmarks(
    num_tokens: int = 16,
    num_kv_heads: int = 12,
    head_dim: int = 128,
) -> List[Dict[str, Any]]:
    """Run offline precision benchmarks for all compression configs.

    Returns a list of precision results for each config.
    """
    results = []
    for distribution in ("normal", "outlier"):
        benchmark = run_compression_benchmark(
            num_tokens=num_tokens,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            distribution=distribution,
        )
        for label, data in benchmark.items():
            loss = data["precision_loss"]
            results.append({
                "config": label,
                "distribution": distribution,
                "compression_ratio": data["compression_ratio"],
                "compress_latency_us": data["compress_latency_us"],
                "decompress_latency_us": data["decompress_latency_us"],
                **loss.summary(),
            })
    return results


# ═══════════════════════════════════════════════════════════════════
# Main Runner
# ═══════════════════════════════════════════════════════════════════

def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compression Strategy Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--quick", action="store_true",
                        help="Run reduced experiment matrix for fast iteration")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Run only a specific scenario")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Run only a specific experiment")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Write JSON results to file")
    parser.add_argument("--model", type=str, default="qwen2.5-1.5b",
                        help="Model preset (default: qwen2.5-1.5b)")
    parser.add_argument("--precision-only", action="store_true",
                        help="Run only precision benchmarks (no simulation)")
    parser.add_argument("--no-byte-capacity", action="store_true",
                        help="Use block-count mode instead of byte-capacity (for A/B comparison)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose output")
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    print("=" * 72)
    print("  KV Cache Compression Strategy Experiment Suite")
    print("=" * 72)
    print(f"  Model: {args.model}")
    print(f"  Mode: {'quick' if args.quick else 'full'}")
    print(f"  Capacity: {'block-count' if args.no_byte_capacity else 'byte-capacity'}")
    print()

    use_byte_capacity = not args.no_byte_capacity

    all_results: Dict[str, Any] = {
        "metadata": {
            "model": args.model,
            "mode": "quick" if args.quick else "full",
            "byte_capacity": use_byte_capacity,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "precision_benchmarks": [],
        "simulation_results": [],
    }

    # ── Phase 1: Precision Benchmarks ──
    print("── Phase 1: Precision Benchmarks ──")
    precision_results = run_precision_benchmarks(
        num_tokens=16,
        num_kv_heads=get_model_config(args.model).num_kv_heads,
        head_dim=get_model_config(args.model).head_dim,
    )
    all_results["precision_benchmarks"] = precision_results

    # Print precision summary — cosine similarity is the primary metric
    # (it directly measures attention-output preservation)
    print(f"  {'Config':<28s} {'Dist':>8s}  {'Ratio':>6s}  {'CosSim(K)':>10s}  {'CosSim(V)':>10s}  {'Safety':>8s}  {'Comp(us)':>9s}")
    print(f"  {'-'*28}  {'-'*8}  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*9}")
    for r in precision_results:
        k_cos = r['k_cosine_sim']
        v_cos = r['v_cosine_sim']
        avg_cos = (k_cos + v_cos) / 2
        if avg_cos > 0.995:
            safety = "SAFE"
        elif avg_cos > 0.95:
            safety = "MARGINAL"
        else:
            safety = "UNSAFE"
        print(f"  {r['config']:<28s} {r['distribution']:>8s}  {r['compression_ratio']:>5.1f}x  {k_cos:>10.4f}  {v_cos:>10.4f}  {safety:>8s}  {r['compress_latency_us']:>8.1f}us")

    if args.precision_only:
        if args.output:
            with open(args.output, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\nResults written to {args.output}")
        return 0

    # ── Phase 2: Simulation Experiments ──
    print()
    print("── Phase 2: Simulation Experiments ──")

    matrix = build_experiment_matrix(quick=args.quick)
    scenarios = build_scenarios(quick=args.quick)

    # Filter by scenario if specified
    if args.scenario:
        if args.scenario in scenarios:
            scenarios = {args.scenario: scenarios[args.scenario]}
        else:
            print(f"Unknown scenario: {args.scenario}")
            print(f"Available: {list(scenarios.keys())}")
            return 1

    total_experiments = sum(len(entries) for entries in matrix.values()) * len(scenarios)
    completed = 0

    for scenario_name, scenario in scenarios.items():
        print(f"\n  Scenario: {scenario_name} ({scenario['type']})")

        for category, entries in matrix.items():
            # Filter by experiment if specified
            filtered_entries = entries
            if args.experiment:
                filtered_entries = [e for e in entries if e.name == args.experiment]
                if not filtered_entries:
                    continue

            for entry in filtered_entries:
                completed += 1
                if args.verbose:
                    print(f"    [{completed}/{total_experiments}] {entry.name}...", end=" ", flush=True)

                try:
                    result = run_single_experiment(
                        entry, scenario_name, scenario,
                        model_name=args.model,
                        use_byte_capacity=use_byte_capacity,
                    )
                    all_results["simulation_results"].append(result)

                    if args.verbose:
                        hr = result["gpu_hit_rate"]
                        cr = result["compression_ratio"]
                        print(f"GPU_HR={hr:.3f} CR={cr:.1f}x")
                except Exception as exc:
                    print(f"\n    ERROR in {entry.name}: {exc}")
                    if args.verbose:
                        import traceback
                        traceback.print_exc()

    # ── Phase 3: Summary Report ──
    print()
    print("=" * 72)
    print("  Experiment Summary")
    print("=" * 72)

    _print_summary_table(all_results["simulation_results"])

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nFull results written to {args.output}")

    # Generate recommendation
    _print_recommendations(all_results)

    return 0


def _print_summary_table(results: List[Dict[str, Any]]) -> None:
    """Print a compact summary table of simulation results."""
    if not results:
        print("  No results to display.")
        return

    # Group by scenario
    by_scenario: Dict[str, List[Dict]] = OrderedDict()
    for r in results:
        by_scenario.setdefault(r["scenario"], []).append(r)

    for scenario, entries in by_scenario.items():
        print(f"\n  ── {scenario} ──")
        header = f"  {'Experiment':<30s} {'GPU_HR':>7s} {'Lat(us)':>8s} {'MigUp':>6s} {'Comp':>5s} {'Decomp':>6s} {'CR':>5s} {'SavedGB':>9s}"
        print(header)
        print(f"  {'-'*30}  {'-'*7}  {'-'*8}  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*5}  {'-'*9}")

        for e in entries:
            print(
                f"  {e['experiment']:<30s} "
                f"{e['gpu_hit_rate']:>7.3f} "
                f"{e['avg_latency_us']:>8.1f} "
                f"{e['migrations_up']:>6d} "
                f"{e['compressions']:>5d} "
                f"{e['decompressions']:>6d} "
                f"{e['compression_ratio']:>4.1f}x "
                f"{e['bytes_saved_gb']:>8.4f}"
            )


def _print_recommendations(all_results: Dict[str, Any]) -> None:
    """Generate and print strategy recommendations based on results."""
    sim_results = all_results.get("simulation_results", [])
    if not sim_results:
        return

    print()
    print("=" * 72)
    print("  Recommendations")
    print("=" * 72)

    # Find best for each optimization target
    # 1. Highest compression ratio
    best_compression = max(
        (r for r in sim_results if r["compression_ratio"] > 0),
        key=lambda r: r["compression_ratio"],
        default=None,
    )

    # 2. Lowest latency
    best_latency = min(
        sim_results,
        key=lambda r: r["avg_latency_us"],
        default=None,
    )

    # 3. Best GPU hit rate (proxy for minimal precision loss impact)
    best_hitrate = max(
        sim_results,
        key=lambda r: r["gpu_hit_rate"],
        default=None,
    )

    # 4. Best balance (high compression + high hit rate)
    def balance_score(r):
        cr = r.get("compression_ratio", 1.0)
        hr = r.get("gpu_hit_rate", 0.0)
        return cr * hr  # higher is better

    best_balanced = max(sim_results, key=balance_score, default=None)

    if best_compression:
        print(f"\n  🗜️  Best compression ratio: {best_compression['experiment']}")
        print(f"      Scenario: {best_compression['scenario']}")
        print(f"      Ratio: {best_compression['compression_ratio']:.1f}x")
        print(f"      Bytes saved: {best_compression['bytes_saved_gb']:.4f} GB")
        print(f"      GPU hit rate: {best_compression['gpu_hit_rate']:.3f}")

    if best_latency:
        print(f"\n  ⚡ Lowest latency: {best_latency['experiment']}")
        print(f"      Scenario: {best_latency['scenario']}")
        print(f"      Avg latency: {best_latency['avg_latency_us']:.1f} us")
        print(f"      GPU hit rate: {best_latency['gpu_hit_rate']:.3f}")

    if best_hitrate:
        print(f"\n  🎯 Best GPU hit rate (precision preservation): {best_hitrate['experiment']}")
        print(f"      Scenario: {best_hitrate['scenario']}")
        print(f"      GPU hit rate: {best_hitrate['gpu_hit_rate']:.3f}")
        print(f"      Compression ratio: {best_hitrate['compression_ratio']:.1f}x")

    if best_balanced:
        print(f"\n  ⚖️  Best balance (CR × HR): {best_balanced['experiment']}")
        print(f"      Scenario: {best_balanced['scenario']}")
        print(f"      Compression ratio: {best_balanced['compression_ratio']:.1f}x")
        print(f"      GPU hit rate: {best_balanced['gpu_hit_rate']:.3f}")
        print(f"      Bytes saved: {best_balanced['bytes_saved_gb']:.4f} GB")

    # Scenario-specific recommendations
    print(f"\n  ── Scenario-Specific Recommendations ──")
    by_scenario: Dict[str, List[Dict]] = OrderedDict()
    for r in sim_results:
        by_scenario.setdefault(r["scenario"], []).append(r)

    for scenario, entries in by_scenario.items():
        non_baseline = [e for e in entries if e["experiment"] != "baseline_no_compression"]
        if not non_baseline:
            continue

        # Best for compression in this scenario
        best_c = max(non_baseline, key=lambda r: r["compression_ratio"], default=None)
        # Best for latency in this scenario
        best_l = min(non_baseline, key=lambda r: r["avg_latency_us"], default=None)

        print(f"\n  {scenario}:")
        if best_c:
            print(f"    Compression-optimal: {best_c['experiment']} "
                  f"(CR={best_c['compression_ratio']:.1f}x, HR={best_c['gpu_hit_rate']:.3f})")
        if best_l:
            print(f"    Latency-optimal:     {best_l['experiment']} "
                  f"(Lat={best_l['avg_latency_us']:.1f}us, HR={best_l['gpu_hit_rate']:.3f})")


if __name__ == "__main__":
    sys.exit(main())
