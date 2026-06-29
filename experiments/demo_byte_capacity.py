#!/usr/bin/env python3
"""Focused A/B comparison: byte-capacity vs block-count with compression.

This demonstrates the core value proposition of byte-capacity:
  - With block-count: compression doesn't improve hit rate (same # of blocks)
  - With byte-capacity: compression increases effective capacity → higher hit rate

Usage:
    python experiments/demo_byte_capacity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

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
)
from src.simulator.workload.generator import WorkloadConfig, WorkloadGenerator


def build_hierarchy(
    model_cfg,
    gpu_blocks: int = 64,
    cpu_blocks: int = 128,
    nvme_blocks: int = 512,
    use_byte_capacity: bool = True,
) -> MemoryHierarchy:
    """Build a three-tier hierarchy.

    In byte-capacity mode, tier capacities are set as bytes so compressed
    blocks take less space.
    """
    bpb = model_cfg.bytes_per_block
    return MemoryHierarchy(tiers=[
        MemoryTier(
            name="gpu",
            capacity_blocks=gpu_blocks,
            capacity_bytes=gpu_blocks * bpb if use_byte_capacity else None,
            latency_us=1.0,
            read_bw_gbps=1500.0,
            write_bw_gbps=1500.0,
        ),
        MemoryTier(
            name="cpu",
            capacity_blocks=cpu_blocks,
            capacity_bytes=cpu_blocks * bpb if use_byte_capacity else None,
            latency_us=20.0,
            read_bw_gbps=16.0,
            write_bw_gbps=16.0,
        ),
        MemoryTier(
            name="nvme",
            capacity_blocks=nvme_blocks,
            capacity_bytes=nvme_blocks * bpb if use_byte_capacity else None,
            latency_us=200.0,
            read_bw_gbps=4.0,
            write_bw_gbps=3.0,
        ),
    ])


def generate_stress_workload():
    """Generate a high-reuse workload that stresses the memory hierarchy.

    Creates 100 requests with heavy prefix sharing and long sequences
    to ensure tiers fill up and compression has an impact.
    """
    cfg = WorkloadConfig(
        num_requests=100,
        arrival_pattern="burst",
        arrival_rate=10.0,
        prompt_len_min=256,
        prompt_len_max=1024,
        output_len_min=128,
        output_len_max=512,
        prefix_share_ratio=0.6,  # 60% of requests share common prefixes
        seed=42,
    )
    gen = WorkloadGenerator(seed=42)
    return gen.generate(cfg)


def run_comparison():
    """Run A/B comparison: no-compression vs uniform-int8, byte vs block."""
    model_cfg = get_model_config("qwen2.5-1.5b")
    requests = generate_stress_workload()

    configs = [
        # (label, compression_policy, use_byte_capacity)
        ("Block-count + NoComp", NoCompression(), False),
        ("Block-count + Int8", UniformCompression(method="per_tensor", bits=8), False),
        ("Byte-capacity + NoComp", NoCompression(), True),
        ("Byte-capacity + Int8", UniformCompression(method="per_tensor", bits=8), True),
        ("Byte-capacity + Int4", UniformCompression(method="per_tensor", bits=4), True),
    ]

    print("=" * 72)
    print("  Byte-Capacity A/B Comparison")
    print("=" * 72)
    print(f"  Model: {model_cfg.name}")
    print(f"  GPU: 64 blocks ({64 * model_cfg.bytes_per_block / 1e6:.1f} MB)")
    print(f"  CPU: 128 blocks ({128 * model_cfg.bytes_per_block / 1e6:.1f} MB)")
    print(f"  Workload: 100 requests, 60% prefix sharing, burst arrival")
    print()

    header = f"  {'Config':<26s} {'GPU_HR':>7s} {'CPU_HR':>7s} {'Miss':>6s} {'Lat(us)':>9s} {'Mig↓':>6s} {'Compress':>8s} {'BytesSaved':>10s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for label, policy, use_byte in configs:
        hierarchy = build_hierarchy(model_cfg, use_byte_capacity=use_byte)

        engine = SimulationEngine(
            model_cfg=model_cfg,
            hierarchy=hierarchy,
            placement=AlwaysGPUPlacement(),
            eviction=LRUEviction(),
            migration=PromoteOnAccess(),
            prefetch=NoPrefetch(),
            compression=policy,
            block_size=16,
            seed=42,
        )

        engine.submit_requests(requests)
        engine.run()

        summary = engine.summary()
        sim = summary.get("simulation", {})
        comp = summary.get("compression", {})

        print(
            f"  {label:<26s} "
            f"{summary['hit_rates']['gpu']:>7.3f} "
            f"{summary['hit_rates']['cpu']:>7.3f} "
            f"{summary['miss_rate']:>6.3f} "
            f"{summary['avg_latency_us']:>9.1f} "
            f"{summary['migrations']['down']:>6d} "
            f"{comp.get('compressions', 0):>8d} "
            f"{comp.get('bytes_saved_gb', 0):>9.4f}GB"
        )

    print()
    print("  Key observations:")
    print("  • Block-count: Int8 = same GPU_HR as NoComp (same # of blocks)")
    print("  • Byte-capacity: Int8 > NoComp GPU_HR (compressed blocks → more fit)")
    print("  • Byte-capacity: Int4 > Int8 (more aggressive → even more blocks fit)")
    print("  • CPU_HR increases because compressed blocks are smaller → CPU fits more")


if __name__ == "__main__":
    run_comparison()
