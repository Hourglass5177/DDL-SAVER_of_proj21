#!/usr/bin/env python3
"""Unified CLI for the KV Cache simulator.

Supports running simulations with configurable models, hierarchies,
policies, workloads, and trace scenarios.  Results are printed to
stdout and optionally exported as JSON/CSV.

Usage:
    python -m src.simulator.cli --model llama-7b --steps 200
    python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12
    python -m src.simulator.cli --trace-type zipf_stress --alpha 1.5 --eviction lfu
    python -m src.simulator.cli --list-traces
    python -m src.simulator.cli --trace-type rag_long_doc --trace-output examples/traces/rag.jsonl --trace-generate-only
    python -m src.simulator.cli --config experiments/configs/baseline.yaml
    python -m src.simulator.cli --model qwen2.5-1.5b --policy lru --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, List, Any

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
from src.events import KVEvent
from src.simulator.workload.trace import TraceWriter, TraceReader
from src.simulator.workload.traces import (
    list_traces,
    get_trace_meta,
    generate_trace,
    records_to_requests,
    write_trace_file,
    compute_trace_stats,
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
    PhaseAwareEviction,
    CostAwareEviction,
    FreqGuardEviction,
    PinnedAwareWrapper,
    AdaptiveHybridEviction,
)
from src.simulator.policy.placement import (
    AlwaysGPUPlacement,
    GreedyCPUPlacement,
    AdaptivePlacement,
    SharedPrefixPlacement,
    PressureAwarePlacement,
    ColdBlockPlacement,
)
from src.simulator.policy.migration import (
    NoMigration,
    PromoteOnAccess,
    LazyDemotion,
    ProactiveDemotion,
    CostBenefitMigration,
    SharedPreserveMigration,
)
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
from src.simulator.policy.compression import (
    NoCompression,
    UniformCompression,
    LRUGradedCompression,
    HeatThresholdFixed,
    HeatThresholdDynamic,
    TierBoundCompression,
    COMPRESSION_POLICIES,
)
from src.simulator.policy.saver_coordinator import SAVERCoordinator
from src.simulator.policy.saver_eviction import SAVEREviction
from src.simulator.policy.saver_loading import SAVERLoading
from src.simulator.policy.saver_prefetch import SAVERPrefetch
from src.simulator.policy.saver_compression import SAVERCompressionPolicy

# ---- policy registry ----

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
    "phase-aware": PhaseAwareEviction,
    "cost-aware": CostAwareEviction,
    "freq-guard": FreqGuardEviction,
    "pinned": lambda: PinnedAwareWrapper(LRUEviction()),
    "pinned-lru": lambda: PinnedAwareWrapper(LRUEviction()),
    "pinned-arc": lambda: PinnedAwareWrapper(ARCEviction()),
    "pinned-hybrid": lambda: PinnedAwareWrapper(HybridEviction()),
    "adaptive-hybrid": AdaptiveHybridEviction,
    "saver": SAVEREviction,
}

PLACEMENT_POLICIES: Dict[str, type] = {
    "always-gpu": AlwaysGPUPlacement,
    "greedy-cpu": GreedyCPUPlacement,
    "adaptive": AdaptivePlacement,
    "shared-prefix": SharedPrefixPlacement,
    "pressure-aware": PressureAwarePlacement,
    "cold-block": ColdBlockPlacement,
}

MIGRATION_POLICIES: Dict[str, type] = {
    "none": NoMigration,
    "promote-on-access": PromoteOnAccess,
    "lazy-demotion": LazyDemotion,
    "proactive-demotion": ProactiveDemotion,
    "cost-benefit": CostBenefitMigration,
    "shared-preserve": SharedPreserveMigration,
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
    "saver": SAVERPrefetch,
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
    "saver": SAVERLoading,
}

# ---- trace registry ----

_TRACE_TYPE_CHOICES = list(list_traces().keys())
_TRACE_META_CACHE = list_traces()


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

  # Trace scenarios (benchmark workloads)
  python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12
  python -m src.simulator.cli --trace-type rag_long_doc --eviction lfu
  python -m src.simulator.cli --trace-type zipf_stress --alpha 1.5 --num-requests 500
  python -m src.simulator.cli --list-traces

  # Export trace only (no simulation)
  python -m src.simulator.cli --trace-type rag_long_doc --trace-output rag.jsonl --trace-generate-only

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
                        help="Tokens per KV block / vLLM page (default: 16)")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="Tokens per LMCache chunk (default: same as block-size)")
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
                        help="GPU access latency in us (default: 1.0)")
    parser.add_argument("--cpu-latency", type=float, default=20.0,
                        help="CPU access latency in us (default: 20.0)")
    parser.add_argument("--nvme-latency", type=float, default=200.0,
                        help="NVMe access latency in us (default: 200.0)")
    # Byte-capacity mode: when set, capacity is measured in bytes not blocks
    parser.add_argument("--byte-capacity", action="store_true",
                        help="Use byte-based capacity instead of block-count. "
                             "When enabled, compressed blocks occupy fewer bytes, "
                             "allowing more blocks to fit.")
    parser.add_argument("--gpu-bytes", type=int, default=None,
                        help="GPU tier capacity in bytes (requires --byte-capacity)")
    parser.add_argument("--cpu-bytes", type=int, default=None,
                        help="CPU tier capacity in bytes (requires --byte-capacity)")
    parser.add_argument("--nvme-bytes", type=int, default=None,
                        help="NVMe tier capacity in bytes (requires --byte-capacity)")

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
    parser.add_argument("--loading", type=str, default=None,
                        choices=list(LOADING_POLICIES),
                        help="Loading policy: fixed-chunk, adaptive-chunk, load-or-recompute "
                             "(default: none → always load, i.e. FixedChunkLoading behavior)")
    parser.add_argument("--saver", action="store_true", default=False,
                        help="Enable SAVER coordinated mode (joint eviction+loading+prefetch)")
    parser.add_argument("--compression", type=str, default="none",
                        choices=list(COMPRESSION_POLICIES),
                        help="Compression policy (default: none → no compression)")

    # Workload — standard
    parser.add_argument("--num-requests", type=int, default=argparse.SUPPRESS,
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

    # Workload — trace scenarios
    parser.add_argument("--trace-type", type=str, default=None,
                        choices=_TRACE_TYPE_CHOICES,
                        help="Use a predefined trace scenario as workload")
    parser.add_argument("--list-traces", action="store_true",
                        help="List available trace scenarios with descriptions")
    parser.add_argument("--trace-output", type=str, default=None,
                        help="Write generated trace events to JSONL file")
    parser.add_argument("--trace-generate-only", action="store_true",
                        help="Generate trace file and exit without simulation")

    # Trace scenario parameters (override scenario defaults)
    # -- Multi-turn / Agent
    parser.add_argument("--turns", type=int, default=None,
                        help="Turns per session (multi-turn-dialogue, agent-tool-call)")
    parser.add_argument("--num-sessions", type=int, default=None,
                        help="Concurrent sessions (multi-turn-dialogue, agent-tool-call)")
    parser.add_argument("--system-prompt-tokens", type=int, default=None,
                        help="System prompt length in tokens")
    parser.add_argument("--query-tokens", type=int, default=None,
                        help="Tokens per user query")
    parser.add_argument("--response-tokens", type=int, default=None,
                        help="Tokens per assistant response")
    parser.add_argument("--arrival-interval", type=int, default=None,
                        help="Arrival interval in simulation steps (trace scenarios)")
    parser.add_argument("--inter-turn-gap", type=int, default=None,
                        help="Gap between chat turns for block cooldown (multi-turn-dialogue)")
    # -- Agent
    parser.add_argument("--tool-desc-tokens", type=int, default=None,
                        help="Tool description length in tokens (agent-tool-call)")
    parser.add_argument("--tool-result-tokens", type=int, default=None,
                        help="Tool result length in tokens (agent-tool-call)")
    parser.add_argument("--post-tool-tokens", type=int, default=None,
                        help="Post-tool response length in tokens (agent-tool-call)")
    parser.add_argument("--tool-call-delay", type=int, default=None,
                        help="Tool call stall duration in steps (agent-tool-call)")
    # -- RAG
    parser.add_argument("--doc-tokens", type=int, default=None,
                        help="Document length in tokens (rag-long-doc)")
    parser.add_argument("--num-queries", type=int, default=None,
                        help="Number of queries (rag-long-doc, default overridden by num-requests)")
    parser.add_argument("--response-tokens-std", type=float, default=None,
                        help="Relative stddev of response length (rag-long-doc, multi-turn-dialogue)")
    # -- Zipf
    parser.add_argument("--alpha", type=float, default=None,
                        help="Zipf alpha parameter (zipf-stress)")
    parser.add_argument("--num-hot-blocks", type=int, default=None,
                        help="Hot block pool size (zipf-stress)")
    parser.add_argument("--num-cold-blocks", type=int, default=None,
                        help="Cold block pool size (zipf-stress)")
    parser.add_argument("--blocks-per-request", type=int, default=None,
                        help="Blocks allocated per request (zipf-stress)")
    parser.add_argument("--output-len", type=int, default=None,
                        help="Decode length per request (zipf-stress)")
    parser.add_argument("--burst-ratio", type=float, default=None,
                        help="Fraction of requests arriving at step=1 (zipf-stress)")
    # -- Burst-and-idle
    parser.add_argument("--burst-size", type=int, default=None,
                        help="Requests per burst (burst-and-idle)")
    parser.add_argument("--num-bursts", type=int, default=None,
                        help="Number of burst waves (burst-and-idle)")
    parser.add_argument("--idle-steps", type=int, default=None,
                        help="Steps between bursts (burst-and-idle)")
    # -- Beam search
    parser.add_argument("--num-beams", type=int, default=None,
                        help="Number of beams (beam-search)")
    parser.add_argument("--prompt-tokens", type=int, default=None,
                        help="Shared prompt length in tokens (beam-search)")
    parser.add_argument("--beam-steps", type=int, default=None,
                        help="Survivor beam decode steps (beam-search)")
    parser.add_argument("--prune-ratio", type=float, default=None,
                        help="Fraction of beams pruned (beam-search)")
    parser.add_argument("--prune-at-step", type=int, default=None,
                        help="Step at which pruning happens (beam-search)")
    parser.add_argument("--branch-beams", type=int, default=None,
                        help="New beams branching from survivors (beam-search)")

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


# ── helpers ──────────────────────────────────────

def build_hierarchy(args: argparse.Namespace, model_cfg=None) -> MemoryHierarchy:
    """Build the memory hierarchy from CLI arguments.

    When --byte-capacity is set, each tier's capacity is measured in bytes
    rather than blocks.  Byte capacities are auto-computed from block counts
    × model bytes_per_block unless explicitly overridden.
    """
    if args.byte_capacity and model_cfg is not None:
        bytes_per_block = model_cfg.bytes_per_block
        gpu_bytes = args.gpu_bytes or (args.gpu_blocks * bytes_per_block)
        cpu_bytes = args.cpu_bytes or (args.cpu_blocks * bytes_per_block)
        nvme_bytes = args.nvme_bytes or (args.nvme_blocks * bytes_per_block)
        return MemoryHierarchy(tiers=[
            MemoryTier(
                name="gpu",
                capacity_blocks=args.gpu_blocks,
                capacity_bytes=gpu_bytes,
                latency_us=args.gpu_latency,
                read_bw_gbps=1500.0,
                write_bw_gbps=1500.0,
            ),
            MemoryTier(
                name="cpu",
                capacity_blocks=args.cpu_blocks,
                capacity_bytes=cpu_bytes,
                latency_us=args.cpu_latency,
                read_bw_gbps=16.0,
                write_bw_gbps=16.0,
            ),
            MemoryTier(
                name="nvme",
                capacity_blocks=args.nvme_blocks,
                capacity_bytes=nvme_bytes,
                latency_us=args.nvme_latency,
                read_bw_gbps=4.0,
                write_bw_gbps=3.0,
            ),
        ])
    else:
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


def _collect_trace_params(args: argparse.Namespace) -> Dict[str, Any]:
    """Collect overridden trace parameters from CLI arguments."""
    params: Dict[str, Any] = {}
    allowed = set(get_trace_meta(args.trace_type).default_params)
    param_map = {
        "num_requests": "num_requests",
        "turns": "turns",
        "num_sessions": "num_sessions",
        "system_prompt_tokens": "system_prompt_tokens",
        "query_tokens": "query_tokens",
        "response_tokens": "response_tokens",
        "response_tokens_std": "response_tokens_std",
        "arrival_interval": "arrival_interval",
        "inter_turn_gap": "inter_turn_gap",
        "tool_desc_tokens": "tool_desc_tokens",
        "tool_result_tokens": "tool_result_tokens",
        "post_tool_tokens": "post_tool_tokens",
        "tool_call_delay": "tool_call_delay",
        "doc_tokens": "doc_tokens",
        "num_queries": "num_queries",
        "alpha": "alpha",
        "arrival_rate": "arrival_rate",
        "num_hot_blocks": "num_hot_blocks",
        "num_cold_blocks": "num_cold_blocks",
        "blocks_per_request": "blocks_per_request",
        "output_len": "output_len",
        "burst_ratio": "burst_ratio",
        "burst_size": "burst_size",
        "num_bursts": "num_bursts",
        "idle_steps": "idle_steps",
        # -- Beam search
        "num_beams": "num_beams",
        "prompt_tokens": "prompt_tokens",
        "beam_steps": "beam_steps",
        "prune_ratio": "prune_ratio",
        "prune_at_step": "prune_at_step",
        "branch_beams": "branch_beams",
    }
    for cli_arg, param_key in param_map.items():
        val = getattr(args, cli_arg, None)
        if param_key in allowed and val is not None:
            params[param_key] = val
    params["block_size"] = args.block_size
    if args.seed is not None:
        params["seed"] = args.seed
    return params


def _print_trace_list() -> None:
    """Pretty-print all available trace scenarios."""
    pad = max(len(m.name) for m in _TRACE_META_CACHE.values()) + 3

    print("\n" + "=" * 72)
    print("  Available Trace Scenarios — KV Cache Simulator")
    print("=" * 72)

    for meta in _TRACE_META_CACHE.values():
        print(f"\n  {meta.name:<{pad}s}  {meta.label}")
        print(f"  {'':<{pad}s}  {meta.description}")
        print(f"  {'':<{pad}s}  Real: {meta.real_scenario}")
        print(f"  {'':<{pad}s}  Goal: {meta.evaluation_purpose}")
        print(f"  {'':<{pad}s}  LRU weakness: {meta.lru_failure_mode}")
        print(f"  {'':<{pad}s}  Parameters:")
        for pname, pdesc in meta.param_descriptions.items():
            default = meta.default_params.get(pname, "")
            print(f"  {'':<{pad}s}    --{pname.replace('_', '-')}  ({default}) {pdesc}")

    print("\n" + "=" * 72)
    print("  Use: python -m src.simulator.cli --trace-type <name> [params...]")
    print("=" * 72 + "\n")


def _print_trace_stats(stats: dict) -> None:
    """Print trace statistics for LMCache-like records."""
    t = stats["trace"]
    print("  -- Trace Statistics --", file=sys.stderr)
    print(f"  Requests:            {t['num_requests']:>10d}", file=sys.stderr)
    print(f"  Prompt tokens:       {t['total_prompt_tokens']:>10d}", file=sys.stderr)
    print(f"  Output tokens:       {t['total_output_tokens']:>10d}", file=sys.stderr)
    print(f"  Total chunks:        {t['total_chunks']:>10d}", file=sys.stderr)
    print(f"  Unique chunks:       {t['num_unique_chunks']:>10d}", file=sys.stderr)
    print(f"  Chunk reuse ratio:   {t['chunk_reuse_ratio']:>10.4f}", file=sys.stderr)
    print(f"  Prefix reuse ratio:  {t['prefix_reuse_ratio']:>10.4f}", file=sys.stderr)
    print(f"  Chunk size:          {t['chunk_size']:>10d}", file=sys.stderr)

    rl = stats["request_lengths"]
    print(f"  Prompt tokens:       min={rl['prompt']['min']}  "
          f"max={rl['prompt']['max']}  "
          f"mean={rl['prompt']['mean']}", file=sys.stderr)
    print(f"  Output tokens:       min={rl['output']['min']}  "
          f"max={rl['output']['max']}  "
          f"mean={rl['output']['mean']}", file=sys.stderr)
    print(file=sys.stderr)


# ── main ─────────────────────────────────────────

def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)

    # Special: list models
    if args.list_models:
        print("Available model presets:")
        for key, name in list_models().items():
            cfg = get_model_config(key)
            bpk = cfg.bytes_per_block / (1024 * 1024)
            print(f"  {key:20s}  {name:20s}  {cfg.num_layers}L {cfg.num_kv_heads}KVH  "
                  f"{cfg.head_dim}D  ~{bpk:.1f} MB/block")
        return 0

    # Special: list trace scenarios
    if args.list_traces:
        _print_trace_list()
        return 0

    # ── Build components ──
    model_cfg = get_model_config(args.model)
    model_cfg.block_size = args.block_size
    hierarchy = build_hierarchy(args, model_cfg)

    # When --saver is enabled, auto-select SAVER policies if not explicitly set
    if args.saver:
        if args.eviction == "lru":  # default not overridden
            args.eviction = "saver"
        if args.loading is None:
            args.loading = "saver"
        if args.prefetch == "none":  # default not overridden
            args.prefetch = "saver"

    placement = PLACEMENT_POLICIES[args.placement]()
    eviction = EVICTION_POLICIES[args.eviction]()
    migration = MIGRATION_POLICIES[args.migration]()
    prefetch = PREFETCH_POLICIES[args.prefetch]()
    loading = None
    if args.loading is not None:
        loading = LOADING_POLICIES[args.loading]()

    # ── SAVER coordinator setup ──
    saver_coord = None
    if args.saver:
        saver_coord = SAVERCoordinator(
            num_layers=model_cfg.num_layers,
            gpu_block_capacity=args.gpu_blocks,
        )
        eviction.coordinator = saver_coord
        if loading:
            loading.coordinator = saver_coord
        prefetch.coordinator = saver_coord

    # Build compression policy
    compression = None
    if args.compression != "none":
        factory = COMPRESSION_POLICIES.get(args.compression)
        if factory is not None:
            if callable(factory) and not isinstance(factory, type):
                compression = factory()
            else:
                compression = factory()

    # ── Generate workload ──
    requests = None
    trace_events: Optional[List[KVEvent]] = None

    if args.trace_type:
        # Trace scenario mode
        trace_params = _collect_trace_params(args)
        trace_records = generate_trace(args.trace_type, **trace_params)

        if args.verbose or args.trace_generate_only:
            stats = compute_trace_stats(trace_records)
            _print_trace_stats(stats)

        # Export trace to file
        if args.trace_output:
            write_trace_file(trace_records, args.trace_output)

        if args.trace_generate_only:
            return 0

        # Convert records to Request objects for simulation
        requests = records_to_requests(trace_records)

    elif args.simple:
        requests = generate_simple_workload(
            num_requests=getattr(args, "num_requests", 32),
            prompt_len=args.prompt_len_max,
            output_len=args.output_len_max,
            arrival_interval=max(1, int(args.arrival_rate)),
            seed=args.seed,
        )
    else:
        workload_cfg = WorkloadConfig(
            num_requests=getattr(args, "num_requests", 32),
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

    # ── Create and run engine ──
    engine = SimulationEngine(
        model_cfg=model_cfg,
        hierarchy=hierarchy,
        placement=placement,
        eviction=eviction,
        migration=migration,
        prefetch=prefetch,
        loading=loading,
        compression=compression,
        block_size=args.block_size,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )

    if saver_coord is not None:
        engine.set_saver_coordinator(saver_coord)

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
              f"migration={args.migration}, prefetch={args.prefetch}, "
              f"loading={args.loading or 'default'}", file=sys.stderr)
        if args.trace_type:
            print(f"Trace: {args.trace_type}", file=sys.stderr)
        print(f"Requests: {len(requests)}, seed={args.seed}", file=sys.stderr)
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
