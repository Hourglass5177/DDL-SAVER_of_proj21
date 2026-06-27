#!/usr/bin/env python3
"""
Compression Strategy Benchmark: Speed + Semantic Preservation
=============================================================

Measures real wall-clock latency of compress/decompress operations on GPU,
combines with cosine similarity metrics, and produces a ranked efficiency
score for each compression strategy.

Dimensions:
  1. GPU compute latency (compress + decompress kernel time)
  2. GPU↔CPU transfer bandwidth → net speed benefit
  3. Semantic preservation (cosine similarity, safety classification)

Output: ranked table + efficiency frontier + JSON results file.

Usage:
  python experiments/bench_compression_speed.py                 # synthetic only
  python experiments/bench_compression_speed.py --real-model <path>  # + real KV
  python experiments/bench_compression_speed.py --quick           # seq_len=2048 only
  python experiments/bench_compression_speed.py --output results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# ── Paths ────────────────────────────────────────────────────
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.saver.compression.quantize import (  # noqa: E402
    CompressionConfig,
    QuantMethod,
    compress_kv,
    decompress_kv,
)
from src.saver.compression.quality import (  # noqa: E402
    cosine_sim_stats,
    safety_classify,
)

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

# Qwen3-0.6B per-layer KV cache shape: (seq_len, num_kv_heads=8, head_dim=128)
NUM_KV_HEADS = 8
HEAD_DIM = 128

SEQ_LENS = [256, 512, 1024, 2048, 4096]
SEQ_LENS_QUICK = [2048]

WARMUP_ITERS = 10
BENCH_ITERS = 100

# All compression configs to evaluate
# Tuple: (label, method, bits, symmetric, group_size, clip_quantile,
#          seq_group_size, residual_channels)
# group_size=None → full axis; clip_quantile=0.0 → min/max range
CONFIGS: List[Tuple[str, str, int, bool, Optional[int], float,
                    Optional[int], int]] = [
    # ── Baseline (original 12 configs) ──
    ("per_tensor_8bit", "per_tensor", 8, False, None, 0.0, None, 0),
    ("per_tensor_8bit_sym", "per_tensor", 8, True, None, 0.0, None, 0),
    ("per_tensor_4bit", "per_tensor", 4, False, None, 0.0, None, 0),
    ("per_tensor_4bit_sym", "per_tensor", 4, True, None, 0.0, None, 0),
    ("per_channel_8bit", "per_channel", 8, False, None, 0.0, None, 0),
    ("per_channel_8bit_sym", "per_channel", 8, True, None, 0.0, None, 0),
    ("per_channel_4bit", "per_channel", 4, False, None, 0.0, None, 0),
    ("per_channel_4bit_sym", "per_channel", 4, True, None, 0.0, None, 0),
    ("kivi_8bit", "kivi_asymmetric", 8, False, None, 0.0, None, 0),
    ("kivi_8bit_sym", "kivi_asymmetric", 8, True, None, 0.0, None, 0),
    ("kivi_4bit", "kivi_asymmetric", 4, False, None, 0.0, None, 0),
    ("kivi_4bit_sym", "kivi_asymmetric", 4, True, None, 0.0, None, 0),
    # ── Seq-grouped per_channel (token groups of 128) ──
    ("per_channel_8bit_seqsg128", "per_channel", 8, False, None, 0.0, 128, 0),
    ("per_channel_4bit_seqsg128", "per_channel", 4, False, None, 0.0, 128, 0),
    ("per_channel_8bit_seqsg64", "per_channel", 8, False, None, 0.0, 64, 0),
    # ── Residual channel protection ──
    ("per_channel_8bit_res8", "per_channel", 8, False, None, 0.0, None, 8),
    ("per_channel_4bit_res8", "per_channel", 4, False, None, 0.0, None, 8),
    # ── Combined: seq_group + residual ──
    ("per_channel_8bit_seqsg128_res8", "per_channel", 8, False, None, 0.0, 128, 8),
    ("per_channel_4bit_seqsg128_res8", "per_channel", 4, False, None, 0.0, 128, 8),
    ("per_channel_2bit_seqsg128_res8", "per_channel", 2, False, None, 0.0, 128, 8),
    # ── KIVI with seq_group + residual ──
    ("kivi_8bit_seqsg128_res8", "kivi_asymmetric", 8, False, None, 0.0, 128, 8),
    ("kivi_4bit_seqsg128_res8", "kivi_asymmetric", 4, False, None, 0.0, 128, 8),
    # ── Previous group_size / clip_quantile configs (kept for reference) ──
    ("per_channel_8bit_gs32", "per_channel", 8, False, 32, 0.0, None, 0),
    ("per_channel_4bit_gs32", "per_channel", 4, False, 32, 0.0, None, 0),
    ("per_tensor_4bit_cq0.01", "per_tensor", 4, False, None, 0.01, None, 0),
    ("per_channel_8bit_gs32_cq0.01", "per_channel", 8, False, 32, 0.01, None, 0),
    ("kivi_8bit_cq0.01", "kivi_asymmetric", 8, False, None, 0.01, None, 0),
    ("kivi_4bit_gs64", "kivi_asymmetric", 4, False, 64, 0.0, None, 0),
]

# ═══════════════════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class BenchResult:
    """Per-config per-seq-len benchmark result."""

    config_label: str
    seq_len: int
    method: str
    bits: int
    symmetric: bool

    # GPU compute latency (ms)
    compress_ms_mean: float = 0.0
    compress_ms_min: float = 0.0
    compress_ms_std: float = 0.0
    decompress_ms_mean: float = 0.0
    decompress_ms_min: float = 0.0
    decompress_ms_std: float = 0.0

    # Storage
    compression_ratio: float = 0.0
    storage_bytes_kv: int = 0
    original_bytes_kv: int = 0

    # Transfer estimates (ms) — measured once per seq_len globally
    transfer_orig_ms: float = 0.0
    transfer_comp_ms: float = 0.0
    transfer_saved_ms: float = 0.0  # = transfer_orig - transfer_comp

    # Net speed benefit (ms) — positive = compression is faster
    save_benefit_ms: float = 0.0  # = transfer_saved - compress
    load_benefit_ms: float = 0.0  # = transfer_saved - decompress

    # Semantic preservation (from synthetic normal distribution)
    k_cos_mean: float = 0.0
    k_cos_min: float = 0.0
    v_cos_mean: float = 0.0
    v_cos_min: float = 0.0
    combined_cos: float = 0.0
    safety: str = "UNSAFE"

    # Real-model semantic preservation (optional, from captured KV activations)
    real_k_cos_mean: float = 0.0
    real_v_cos_mean: float = 0.0
    real_combined_cos: float = 0.0
    real_safety: str = ""
    real_model_name: str = ""

    # Efficiency score: cos × speed_benefit_ratio
    # Clamped so speed_benefit_ratio ≤ 1.0 (diminishing returns after break-even)
    efficiency_score: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Dimension 1: GPU Compute Latency Benchmark
# ═══════════════════════════════════════════════════════════════════════════════


def _make_kv(seq_len: int, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """Create synthetic K, V tensors in canonical format: (seq_len, num_kv_heads, head_dim)."""
    shape = (seq_len, NUM_KV_HEADS, HEAD_DIM)
    k = torch.randn(shape, dtype=torch.float16, device=device)
    v = torch.randn(shape, dtype=torch.float16, device=device)
    return k, v


def _make_kv_outlier(seq_len: int, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """Create K, V with outlier channels (~5% of head_dim amplified 5×)."""
    shape = (seq_len, NUM_KV_HEADS, HEAD_DIM)
    k = torch.randn(shape, dtype=torch.float16, device=device)
    v = torch.randn(shape, dtype=torch.float16, device=device)
    # Amplify ~5% of channels across all tokens/heads
    num_outlier = max(1, HEAD_DIM // 20)
    outlier_idx = torch.randperm(HEAD_DIM, device=device)[:num_outlier]
    k[:, :, outlier_idx] *= 5.0
    v[:, :, outlier_idx] *= 5.0
    return k, v


def _time_gpu_op(fn, warmup: int = WARMUP_ITERS, iters: int = BENCH_ITERS):
    """Time a GPU operation with proper CUDA synchronization.

    Returns (mean_ms, min_ms, std_ms).
    """
    # Warmup
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # Timed iterations
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms

    arr = torch.tensor(times)
    return float(arr.mean()), float(arr.min()), float(arr.std())


def benchmark_compute_latency(
    k: torch.Tensor,
    v: torch.Tensor,
    config: CompressionConfig,
) -> Dict:
    """Benchmark compress + decompress latency for one config on given K,V tensors.

    Returns dict with timing, storage, and semantic metrics.
    """
    # ── Compression timing ──
    compress_result = {}

    def _compress():
        k_qt, v_qt = compress_kv(k, v, config)
        compress_result["k_qt"] = k_qt
        compress_result["v_qt"] = v_qt
        return k_qt, v_qt

    c_mean, c_min, c_std = _time_gpu_op(_compress)
    k_qt = compress_result["k_qt"]
    v_qt = compress_result["v_qt"]

    # ── Decompression timing ──
    decompress_result = {}

    def _decompress():
        k_recon, v_recon = decompress_kv(k_qt, v_qt)
        decompress_result["k_recon"] = k_recon
        decompress_result["v_recon"] = v_recon
        return k_recon, v_recon

    d_mean, d_min, d_std = _time_gpu_op(_decompress)
    k_recon = decompress_result["k_recon"]
    v_recon = decompress_result["v_recon"]

    # ── Storage ──
    storage_bytes = k_qt.storage_bytes + v_qt.storage_bytes
    original_bytes = 2 * (k.numel() * k.element_size() + v.numel() * v.element_size())
    # Actually: K and V are fp16 = 2 bytes each
    original_bytes = 2 * (k.numel() + v.numel()) * 2  # K+V, fp16=2 bytes
    compression_ratio = original_bytes / max(storage_bytes, 1)

    # ── Semantic preservation ──
    # Convert to float32 for cosine_sim_stats (it expects float32)
    k_orig_f32 = k.float()
    v_orig_f32 = v.float()
    k_recon_f32 = k_recon.float()
    v_recon_f32 = v_recon.float()

    stats = cosine_sim_stats(k_orig_f32, v_orig_f32, k_recon_f32, v_recon_f32)
    safety = safety_classify(stats["k_cos_mean"], stats["v_cos_mean"])

    return {
        "compress_ms_mean": c_mean,
        "compress_ms_min": c_min,
        "compress_ms_std": c_std,
        "decompress_ms_mean": d_mean,
        "decompress_ms_min": d_min,
        "decompress_ms_std": d_std,
        "storage_bytes_kv": storage_bytes,
        "original_bytes_kv": original_bytes,
        "compression_ratio": compression_ratio,
        "k_cos_mean": stats["k_cos_mean"],
        "k_cos_min": stats["k_cos_min"],
        "v_cos_mean": stats["v_cos_mean"],
        "v_cos_min": stats["v_cos_min"],
        "combined_cos": stats["combined_cos_mean"],
        "safety": safety,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Dimension 2: Transfer Bandwidth Benchmark
# ═══════════════════════════════════════════════════════════════════════════════


def measure_transfer_bandwidth() -> Dict[int, Dict[str, float]]:
    """Measure GPU↔CPU transfer bandwidth for each tensor size.

    Returns dict mapping original_bytes_kv → {d2h_bandwidth_gbs, h2d_bandwidth_gbs,
    transfer_ms_per_mb}.
    """
    print("\n── GPU↔CPU Transfer Bandwidth ──")
    results = {}

    for seq_len in SEQ_LENS:
        shape = (seq_len, NUM_KV_HEADS, HEAD_DIM)
        k = torch.randn(shape, dtype=torch.float16, device="cuda")
        v = torch.randn(shape, dtype=torch.float16, device="cuda")
        total_bytes = (k.numel() + v.numel()) * 2  # fp16 = 2 bytes

        # Allocate pinned CPU buffers
        k_cpu = torch.empty(shape, dtype=torch.float16, pin_memory=True)
        v_cpu = torch.empty(shape, dtype=torch.float16, pin_memory=True)

        # Warmup
        for _ in range(5):
            k_cpu.copy_(k, non_blocking=False)
            v_cpu.copy_(v, non_blocking=False)
            k.copy_(k_cpu, non_blocking=False)
            v.copy_(v_cpu, non_blocking=False)
        torch.cuda.synchronize()

        # D2H timing
        times_d2h = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k_cpu.copy_(k, non_blocking=False)
            v_cpu.copy_(v, non_blocking=False)
            torch.cuda.synchronize()
            times_d2h.append((time.perf_counter() - t0) * 1000.0)

        # H2D timing
        times_h2d = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k.copy_(k_cpu, non_blocking=False)
            v.copy_(v_cpu, non_blocking=False)
            torch.cuda.synchronize()
            times_h2d.append((time.perf_counter() - t0) * 1000.0)

        d2h_ms = float(np.mean(times_d2h))
        h2d_ms = float(np.mean(times_h2d))
        d2h_gbs = (total_bytes / 1e9) / (d2h_ms / 1000.0)
        h2d_gbs = (total_bytes / 1e9) / (h2d_ms / 1000.0)

        results[total_bytes] = {
            "total_bytes": total_bytes,
            "d2h_ms": d2h_ms,
            "h2d_ms": h2d_ms,
            "d2h_gbs": d2h_gbs,
            "h2d_gbs": h2d_gbs,
            "transfer_ms_per_byte": d2h_ms / total_bytes,
        }

        mb = total_bytes / (1024 * 1024)
        print(f"  seq_len={seq_len:5d}  {mb:6.1f} MiB  "
              f"D2H: {d2h_ms:7.4f} ms ({d2h_gbs:5.1f} GB/s)  "
              f"H2D: {h2d_ms:7.4f} ms ({h2d_gbs:5.1f} GB/s)")

    print(f"  Avg D2H bandwidth: {np.mean([r['d2h_gbs'] for r in results.values()]):.1f} GB/s")
    print(f"  Avg H2D bandwidth: {np.mean([r['h2d_gbs'] for r in results.values()]):.1f} GB/s")
    return results


def estimate_transfer_time(
    original_bytes: int,
    compressed_bytes: int,
    bw_results: Dict[int, Dict[str, float]],
) -> Tuple[float, float, float]:
    """Estimate transfer times for original and compressed KV pair.

    Uses measured bandwidth from the closest size bucket.
    Returns (transfer_orig_ms, transfer_comp_ms, transfer_saved_ms).
    """
    # Find closest measured size
    sizes = sorted(bw_results.keys())
    closest = min(sizes, key=lambda s: abs(s - original_bytes))
    rate_per_byte = bw_results[closest]["transfer_ms_per_byte"]

    transfer_orig_ms = original_bytes * rate_per_byte
    transfer_comp_ms = compressed_bytes * rate_per_byte
    transfer_saved_ms = transfer_orig_ms - transfer_comp_ms

    return transfer_orig_ms, transfer_comp_ms, transfer_saved_ms


# ═══════════════════════════════════════════════════════════════════════════════
# Dimension 3: Semantic Preservation on Real Model KV Activations
# ═══════════════════════════════════════════════════════════════════════════════


def capture_kv_from_model(model_path: str, num_prompts: int = 4) -> List[Dict]:
    """Capture real KV activations from a HuggingFace model.

    Returns list of per-prompt capture dicts with per-layer K,V tensors.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    PROMPTS = [
        "The capital of France is",
        "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
        "Translate to French: Hello, how are you today?",
        "If a train travels at 60 km/h for 2.5 hours, then continues at 80 km/h for",
        "The history of artificial intelligence begins in the 1950s when researchers",
        "User: What is the weather like today?\nAssistant:",
        "Explain the concept of quantum computing in simple terms.",
        "Solve for x: 3x + 7 = 22\n\nSolution:",
    ]

    print(f"\n── Loading model: {model_path} ──")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,
                                              local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_kv_heads = getattr(model.config, "num_key_value_heads",
                           model.config.num_attention_heads)
    head_dim = getattr(model.config, "head_dim",
                       model.config.hidden_size // num_kv_heads)

    device = next(model.parameters()).device
    print(f"  Layers: {num_layers}, KV heads: {num_kv_heads}, "
          f"head_dim: {head_dim}, device: {device}")

    captures = []
    prompts = PROMPTS[:num_prompts]

    for prompt_idx, prompt in enumerate(prompts):
        preview = prompt[:60].replace("\n", "\\n")
        print(f"  [{prompt_idx + 1}/{len(prompts)}] {preview}...")

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            out = model(**inputs, use_cache=True, output_hidden_states=False)
            past_kv = out.past_key_values

        if past_kv is None:
            print(f"    ⚠  No past_key_values returned. Skipping.")
            continue

        layers = []
        for layer_idx, kv_tuple in enumerate(past_kv):
            k_cache, v_cache = kv_tuple[0], kv_tuple[1]
            # HF format: (batch, num_kv_heads, seq_len, head_dim)
            # Convert to our format: (seq_len, num_kv_heads, head_dim)
            k = k_cache.squeeze(0).permute(1, 0, 2).contiguous()
            v = v_cache.squeeze(0).permute(1, 0, 2).contiguous()
            layers.append({"layer_idx": layer_idx, "K": k, "V": v})

        captures.append({
            "prompt_idx": prompt_idx,
            "prompt": prompt,
            "num_tokens": input_len,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "layers": layers,
        })
        print(f"    Captured {input_len} tokens × {num_layers} layers")

    return captures


def benchmark_on_real_kv(
    captures: List[Dict],
    configs: List[Tuple],
    bw_results: Dict[int, Dict[str, float]],
    target_seq_len: int = 2048,
) -> List[BenchResult]:
    """Benchmark semantic quality on real KV, speed at target_seq_len.

    Real KV distributions determine cosine similarity (can differ dramatically
    from synthetic). Compute latency measured at target_seq_len (production
    context length) since it scales linearly with element count.
    """
    print(f"\n-- Real KV Benchmark: {len(captures)} prompts, "
          f"target_seq_len={target_seq_len} --")

    # Pre-generate reference tensors at target_seq_len for speed measurement
    k_ref, v_ref = _make_kv(target_seq_len)
    original_bytes = 2 * (k_ref.numel() + v_ref.numel()) * 2  # K+V, fp16

    results = []
    for label, method, bits, symmetric, group_size, clip_quantile, seq_group_size, residual_channels in configs:
        config = CompressionConfig(
            method=QuantMethod(method), bits=bits, symmetric=symmetric,
            group_size=group_size, clip_quantile=clip_quantile,
            seq_group_size=seq_group_size, residual_channels=residual_channels,
        )

        # -- Semantic quality on real KV (aggregate across all layers/prompts) --
        total_k_cos = 0.0
        total_v_cos = 0.0
        total_k_cos_min = float("inf")
        total_v_cos_min = float("inf")
        quality_count = 0

        for capture in captures:
            for layer in capture["layers"]:
                k_orig = layer["K"].half().cuda()
                v_orig = layer["V"].half().cuda()

                with torch.no_grad():
                    k_qt, v_qt = compress_kv(k_orig, v_orig, config)
                    k_recon, v_recon = decompress_kv(k_qt, v_qt)

                stats = cosine_sim_stats(
                    k_orig.float(), v_orig.float(),
                    k_recon.float(), v_recon.float(),
                )

                total_k_cos += stats["k_cos_mean"]
                total_v_cos += stats["v_cos_mean"]
                total_k_cos_min = min(total_k_cos_min, stats["k_cos_min"])
                total_v_cos_min = min(total_v_cos_min, stats["v_cos_min"])
                quality_count += 1

        if quality_count == 0:
            continue

        n = quality_count
        avg_k_cos = total_k_cos / n
        avg_v_cos = total_v_cos / n
        combined_cos = (avg_k_cos + avg_v_cos) / 2.0
        safety = safety_classify(avg_k_cos, avg_v_cos)

        # -- Speed on reference tensors at target_seq_len --
        speed_metrics = benchmark_compute_latency(k_ref, v_ref, config)

        t_orig, t_comp, t_saved = estimate_transfer_time(
            original_bytes, speed_metrics["storage_bytes_kv"], bw_results
        )

        result = BenchResult(
            config_label=label,
            seq_len=target_seq_len,
            method=method,
            bits=bits,
            symmetric=symmetric,
            compress_ms_mean=speed_metrics["compress_ms_mean"],
            compress_ms_min=speed_metrics["compress_ms_min"],
            compress_ms_std=speed_metrics["compress_ms_std"],
            decompress_ms_mean=speed_metrics["decompress_ms_mean"],
            decompress_ms_min=speed_metrics["decompress_ms_min"],
            decompress_ms_std=speed_metrics["decompress_ms_std"],
            storage_bytes_kv=speed_metrics["storage_bytes_kv"],
            original_bytes_kv=speed_metrics["original_bytes_kv"],
            compression_ratio=speed_metrics["compression_ratio"],
            transfer_orig_ms=t_orig,
            transfer_comp_ms=t_comp,
            transfer_saved_ms=t_saved,
            save_benefit_ms=t_saved - speed_metrics["compress_ms_mean"],
            load_benefit_ms=t_saved - speed_metrics["decompress_ms_mean"],
            # Real semantic quality (the key differentiator from synthetic!)
            k_cos_mean=avg_k_cos,
            k_cos_min=total_k_cos_min,
            v_cos_mean=avg_v_cos,
            v_cos_min=total_v_cos_min,
            combined_cos=combined_cos,
            safety=safety,
            real_k_cos_mean=avg_k_cos,
            real_v_cos_mean=avg_v_cos,
            real_combined_cos=combined_cos,
            real_safety=safety,
            real_model_name=os.path.basename(os.path.dirname(captures[0].get("prompt", "")))
            if captures else "",
        )
        result.efficiency_score = _compute_efficiency(result)
        results.append(result)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Efficiency Scoring
# ═══════════════════════════════════════════════════════════════════════════════


def _compute_efficiency(r: BenchResult) -> float:
    """Compute combined efficiency score.

    efficiency = combined_cos x min(1.0, transfer_saved / max(comp + decomp, 0.001))

    - cos = 1.0, speed benefit >= overhead -> score near 1.0 (ideal)
    - cos = 0.0 -> score near 0 (useless, destroys semantics)
    - speed benefit < overhead -> score limited by speed ratio
    """
    speed_ratio = r.transfer_saved_ms / max(r.compress_ms_mean + r.decompress_ms_mean, 0.001)
    speed_factor = min(1.0, speed_ratio)
    return r.combined_cos * speed_factor


# ═══════════════════════════════════════════════════════════════════════════════
# Main Benchmark Runner
# ═══════════════════════════════════════════════════════════════════════════════


def run_synthetic_benchmark(
    seq_lens: List[int],
    configs: List[Tuple],
    bw_results: Dict[int, Dict[str, float]],
    distribution: str = "normal",
) -> List[BenchResult]:
    """Run full benchmark across all seq_lens x configs on synthetic data."""
    results: List[BenchResult] = []

    for seq_len in seq_lens:
        if distribution == "outlier":
            k, v = _make_kv_outlier(seq_len)
        else:
            k, v = _make_kv(seq_len)

        original_bytes = 2 * (k.numel() + v.numel()) * 2  # K+V, fp16

        for label, method, bits, symmetric, group_size, clip_quantile, seq_group_size, residual_channels in configs:
            cfg = CompressionConfig(
                method=QuantMethod(method), bits=bits, symmetric=symmetric,
                group_size=group_size, clip_quantile=clip_quantile,
                seq_group_size=seq_group_size, residual_channels=residual_channels,
            )

            metrics = benchmark_compute_latency(k, v, cfg)

            t_orig, t_comp, t_saved = estimate_transfer_time(
                original_bytes, metrics["storage_bytes_kv"], bw_results
            )

            result = BenchResult(
                config_label=label,
                seq_len=seq_len,
                method=method,
                bits=bits,
                symmetric=symmetric,
                compress_ms_mean=metrics["compress_ms_mean"],
                compress_ms_min=metrics["compress_ms_min"],
                compress_ms_std=metrics["compress_ms_std"],
                decompress_ms_mean=metrics["decompress_ms_mean"],
                decompress_ms_min=metrics["decompress_ms_min"],
                decompress_ms_std=metrics["decompress_ms_std"],
                storage_bytes_kv=metrics["storage_bytes_kv"],
                original_bytes_kv=metrics["original_bytes_kv"],
                compression_ratio=metrics["compression_ratio"],
                transfer_orig_ms=t_orig,
                transfer_comp_ms=t_comp,
                transfer_saved_ms=t_saved,
                save_benefit_ms=t_saved - metrics["compress_ms_mean"],
                load_benefit_ms=t_saved - metrics["decompress_ms_mean"],
                k_cos_mean=metrics["k_cos_mean"],
                k_cos_min=metrics["k_cos_min"],
                v_cos_mean=metrics["v_cos_mean"],
                v_cos_min=metrics["v_cos_min"],
                combined_cos=metrics["combined_cos"],
                safety=metrics["safety"],
            )
            result.efficiency_score = _compute_efficiency(result)
            results.append(result)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Output Formatting
# ═══════════════════════════════════════════════════════════════════════════════


def _safety_color(safety: str) -> str:
    if safety == "SAFE":
        return "\033[32mSAFE\033[0m"
    elif safety == "MARGINAL":
        return "\033[33mMARGINAL\033[0m"
    return "\033[31mUNSAFE\033[0m"


def print_ranked_table(
    results: List[BenchResult],
    title: str = "Compression Strategy Rankings",
    sort_by: str = "efficiency_score",
):
    """Print a ranked markdown table of results."""
    sorted_results = sorted(results, key=lambda r: getattr(r, sort_by), reverse=True)

    print(f"\n{'=' * 120}")
    print(f"  {title}")
    print(f"  Sorted by: {sort_by} (descending)")
    print(f"{'=' * 120}")

    header = (
        f"{'Rank':>4}  {'Config':<24} {'Seq':>5}  "
        f"{'Comp':>7} {'Decomp':>7} {'Ratio':>6}  "
        f"{'Save+':>7} {'Load+':>7}  "
        f"{'K_cos':>7} {'V_cos':>7} {'Safety':>9}  "
        f"{'Score':>7}"
    )
    print(header)
    print("-" * len(header))

    for rank, r in enumerate(sorted_results, 1):
        save_sign = "+" if r.save_benefit_ms >= 0 else ""
        load_sign = "+" if r.load_benefit_ms >= 0 else ""
        safety_str = _safety_color(r.safety)

        print(
            f"{rank:>4}  {r.config_label:<24} {r.seq_len:>5}  "
            f"{r.compress_ms_mean:>6.4f} {r.decompress_ms_mean:>6.4f} {r.compression_ratio:>5.2f}x  "
            f"{save_sign}{r.save_benefit_ms:>6.4f} {load_sign}{r.load_benefit_ms:>6.4f}  "
            f"{r.k_cos_mean:>7.5f} {r.v_cos_mean:>7.5f} {safety_str:>18}  "
            f"{r.efficiency_score:>6.4f}"
        )

    print("-" * len(header))
    print(f"  {len(sorted_results)} configs shown")
    print()


def print_efficiency_frontier(results: List[BenchResult]):
    """Identify and print Pareto-optimal configs (efficiency frontier)."""
    config_groups: Dict[str, List[BenchResult]] = {}
    for r in results:
        config_groups.setdefault(r.config_label, []).append(r)

    avg_results = []
    for label, group in config_groups.items():
        avg = BenchResult(
            config_label=label,
            seq_len=0,
            method=group[0].method,
            bits=group[0].bits,
            symmetric=group[0].symmetric,
        )
        avg.compress_ms_mean = float(np.mean([r.compress_ms_mean for r in group]))
        avg.decompress_ms_mean = float(np.mean([r.decompress_ms_mean for r in group]))
        avg.combined_cos = float(np.mean([r.combined_cos for r in group]))
        avg.compression_ratio = float(np.mean([r.compression_ratio for r in group]))
        avg.load_benefit_ms = float(np.mean([r.load_benefit_ms for r in group]))
        avg.efficiency_score = float(np.mean([r.efficiency_score for r in group]))
        avg.safety = group[0].safety
        avg_results.append(avg)

    frontier = []
    for a in avg_results:
        dominated = False
        for b in avg_results:
            if b is a:
                continue
            if (b.load_benefit_ms > a.load_benefit_ms and
                    b.combined_cos > a.combined_cos):
                dominated = True
                break
        if not dominated:
            frontier.append(a)

    frontier.sort(key=lambda r: r.efficiency_score, reverse=True)

    print(f"\n{'-' * 80}")
    print(f"  Pareto-Efficient Frontier ({len(frontier)} configs)")
    print(f"  (Not dominated by any other config on BOTH speed AND quality)")
    print(f"{'-' * 80}")
    header = (
        f"{'Config':<24} {'CosSim':>7} {'Speed+':>7} {'Compr':>6} {'Decompr':>7} "
        f"{'Safety':>9} {'Score':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in frontier:
        print(
            f"{r.config_label:<24} {r.combined_cos:>7.5f} "
            f"{r.load_benefit_ms:>+6.4f} {r.compress_ms_mean:>6.4f} {r.decompress_ms_mean:>6.4f}  "
            f"{_safety_color(r.safety):>18} {r.efficiency_score:>6.4f}"
        )
    print()


def print_summary_judgment(results: List[BenchResult]):
    """Print a human-readable judgment of which strategies to use."""
    # Aggregate across seq_lens per config
    config_groups: Dict[str, List[BenchResult]] = {}
    for r in results:
        config_groups.setdefault(r.config_label, []).append(r)

    safe_configs = []
    marginal_configs = []
    unsafe_configs = []

    for label, group in config_groups.items():
        avg_score = float(np.mean([r.efficiency_score for r in group]))
        r = group[0]

        # Prefer real-model safety/cos when available (more predictive than synthetic)
        if r.real_safety:
            avg_cos = float(np.mean([r.real_combined_cos for r in group
                                     if r.real_combined_cos]))
            safety = r.real_safety
        else:
            avg_cos = float(np.mean([r.combined_cos for r in group]))
            safety = r.safety
        avg_speed = float(np.mean([r.load_benefit_ms for r in group]))

        entry = (label, avg_score, avg_cos, avg_speed, r, safety)

        if safety == "SAFE":
            safe_configs.append(entry)
        elif safety == "MARGINAL":
            marginal_configs.append(entry)
        else:
            unsafe_configs.append(entry)

    print(f"\n{'═' * 80}")
    print(f"  JUDGMENT: Compression Strategy Recommendations")
    print(f"{'═' * 80}")

    print(f"\n  ✅ RECOMMENDED (SAFE semantics + net speed benefit):")
    recommended = [c for c in safe_configs if c[3] > 0]
    if not recommended:
        recommended = safe_configs[:3]  # fallback: top safe by score
    for label, score, cos, speed, r, safety in sorted(recommended, key=lambda x: x[1], reverse=True):
        print(f"     {label:<24}  score={score:.4f}  cos={cos:.5f}  "
              f"load_benefit={speed:+.4f}ms  ratio={r.compression_ratio:.1f}x")

    if marginal_configs:
        print(f"\n  ⚠️  CONDITIONAL (MARGINAL semantics — use with caution):")
        for label, score, cos, speed, r, safety in sorted(marginal_configs, key=lambda x: x[1], reverse=True):
            print(f"     {label:<24}  score={score:.4f}  cos={cos:.5f}  "
                  f"load_benefit={speed:+.4f}ms")

    print(f"\n  ❌ AVOID (UNSAFE — destroys semantics, regardless of speed):")
    for label, score, cos, speed, r, safety in sorted(unsafe_configs, key=lambda x: x[1], reverse=True)[:6]:
        print(f"     {label:<24}  score={score:.4f}  cos={cos:.5f}  "
              f"load_benefit={speed:+.4f}ms")

    if len(unsafe_configs) > 6:
        print(f"     ... and {len(unsafe_configs) - 6} more")

    print()


def save_results(results: List[BenchResult], bw_results: Dict, output_path: str,
                 real_results: Optional[List[BenchResult]] = None):
    """Save benchmark results to JSON."""
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "warmup_iters": WARMUP_ITERS,
        "bench_iters": BENCH_ITERS,
        "transfer_bandwidth": {
            str(k): v for k, v in bw_results.items()
        },
        "synthetic_results": [
            {
                "config_label": r.config_label,
                "seq_len": r.seq_len,
                "method": r.method,
                "bits": r.bits,
                "symmetric": r.symmetric,
                "compress_ms_mean": r.compress_ms_mean,
                "compress_ms_min": r.compress_ms_min,
                "compress_ms_std": r.compress_ms_std,
                "decompress_ms_mean": r.decompress_ms_mean,
                "decompress_ms_min": r.decompress_ms_min,
                "decompress_ms_std": r.decompress_ms_std,
                "compression_ratio": r.compression_ratio,
                "storage_bytes_kv": r.storage_bytes_kv,
                "original_bytes_kv": r.original_bytes_kv,
                "transfer_orig_ms": r.transfer_orig_ms,
                "transfer_comp_ms": r.transfer_comp_ms,
                "transfer_saved_ms": r.transfer_saved_ms,
                "save_benefit_ms": r.save_benefit_ms,
                "load_benefit_ms": r.load_benefit_ms,
                "k_cos_mean": r.k_cos_mean,
                "k_cos_min": r.k_cos_min,
                "v_cos_mean": r.v_cos_mean,
                "v_cos_min": r.v_cos_min,
                "combined_cos": r.combined_cos,
                "safety": r.safety,
                "efficiency_score": r.efficiency_score,
            }
            for r in results
        ],
    }
    if real_results:
        output["real_results"] = [
            {
                "config_label": r.config_label,
                "method": r.method,
                "bits": r.bits,
                "symmetric": r.symmetric,
                "real_k_cos_mean": r.real_k_cos_mean,
                "real_v_cos_mean": r.real_v_cos_mean,
                "real_combined_cos": r.real_combined_cos,
                "real_safety": r.real_safety,
                "compress_ms_mean": r.compress_ms_mean,
                "decompress_ms_mean": r.decompress_ms_mean,
                "compression_ratio": r.compression_ratio,
                "load_benefit_ms": r.load_benefit_ms,
                "efficiency_score": r.efficiency_score,
                "real_model_name": r.real_model_name,
            }
            for r in real_results
        ]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Results saved to: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Compression Strategy Benchmark: Speed + Semantic Preservation"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Only benchmark seq_len=2048")
    parser.add_argument("--real-model", type=str, default=None,
                        help="Path to HF model for real-KV benchmark")
    parser.add_argument("--real-prompts", type=int, default=4,
                        help="Number of prompts for real-model benchmark")
    parser.add_argument("--target-seq-len", type=int, default=2048,
                        help="Target context length for speed estimates (default: 2048)")
    parser.add_argument("--output", type=str,
                        default="experiments/results_speed_bench.json",
                        help="Output JSON path")
    parser.add_argument("--distribution", type=str, default="normal",
                        choices=["normal", "outlier"],
                        help="Synthetic data distribution")
    parser.add_argument("--sort-by", type=str, default="efficiency_score",
                        choices=["efficiency_score", "load_benefit_ms",
                                 "combined_cos", "compression_ratio"],
                        help="Sort key for ranked table")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Compression Strategy Benchmark                              ║")
    print("║  Speed (GPU latency + PCIe transfer) + Semantic Preservation ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"\n  Device: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Configs: {len(CONFIGS)}  |  Seq lens: "
          f"{SEQ_LENS_QUICK if args.quick else SEQ_LENS}")

    seq_lens = SEQ_LENS_QUICK if args.quick else SEQ_LENS

    # ── Dimension 2: Transfer bandwidth (measured once) ──
    bw_results = measure_transfer_bandwidth()

    # ── Dimension 1 + 3: Synthetic benchmark ──
    print(f"\n── Synthetic Benchmark ({args.distribution} distribution) ──")
    print(f"   {len(seq_lens)} seq_lens × {len(CONFIGS)} configs = "
          f"{len(seq_lens) * len(CONFIGS)} measurements")

    results = run_synthetic_benchmark(seq_lens, CONFIGS, bw_results, args.distribution)

    # ── Print results ──
    print_ranked_table(results, title="Synthetic Data Results", sort_by=args.sort_by)
    print_efficiency_frontier(results)

    # ── Real model benchmark (optional) ──
    real_results = None
    if args.real_model:
        try:
            captures = capture_kv_from_model(args.real_model, args.real_prompts)
            real_results = benchmark_on_real_kv(captures, CONFIGS, bw_results,
                                                  args.target_seq_len)

            if real_results:
                print_ranked_table(
                    real_results,
                    title=f"Real KV Results ({os.path.basename(args.real_model)})",
                    sort_by="efficiency_score",
                )
                # Merge real cos into synthetic results for final judgment
                real_map = {r.config_label: r for r in real_results}
                for r in results:
                    if r.config_label in real_map:
                        rr = real_map[r.config_label]
                        r.real_k_cos_mean = rr.real_k_cos_mean
                        r.real_v_cos_mean = rr.real_v_cos_mean
                        r.real_combined_cos = rr.real_combined_cos
                        r.real_safety = rr.real_safety
                        r.real_model_name = rr.real_model_name
        except Exception as e:
            print(f"\n  ⚠  Real-model benchmark failed: {e}")
            import traceback
            traceback.print_exc()

    # ── Final judgment ──
    print_summary_judgment(results)

    # ── Save ──
    save_results(results, bw_results, args.output, real_results)


if __name__ == "__main__":
    main()
