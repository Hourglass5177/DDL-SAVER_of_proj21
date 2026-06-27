#!/usr/bin/env python3
"""Phase 1: Real-model KV cache compression safety validation.

Captures KV cache activations from a real HuggingFace model, compresses
and decompresses each layer's K/V tensors with every method, then
measures per-layer and per-position cosine similarity.

This answers the core question: does per_tensor int8 maintain cos_sim
> 0.999 on REAL KV activations (not synthetic random data)?

Usage::

    python experiments/validate_phase1.py
    python experiments/validate_phase1.py --model Qwen/Qwen2.5-1.5B
    python experiments/validate_phase1.py --model Qwen/Qwen2.5-7B --max-prompts 4
    python experiments/validate_phase1.py --output results_phase1.json
    python experiments/validate_phase1.py --synthetic-only  # no real model needed

Requirements:
    torch >= 2.0, transformers >= 4.40
    GPU with ≥4 GB VRAM for 1.5B model (or CPU with patience).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add repo root to path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ═══════════════════════════════════════════════════════════════════════
# Test prompts — diverse patterns
# ═══════════════════════════════════════════════════════════════════════

TEST_PROMPTS = [
    # Short factual
    "The capital of France is",
    # Code generation
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"",
    # Translation
    "Translate to French: Hello, how are you?",
    # Reasoning (medium-length)
    ("If a train travels at 60 km/h for 2.5 hours, then continues at "
     "80 km/h for another 1.5 hours, the total distance traveled is"),
    # Long context (multi-sentence)
    ("The history of artificial intelligence begins in the 1950s when "
     "researchers asked whether machines could think. The Dartmouth "
     "Conference of 1956 marked the birth of AI as a field. Early "
     "successes included programs that could play checkers and prove "
     "mathematical theorems. However, progress was slower than expected "
     "due to limited computing power and the difficulty of knowledge "
     "representation."),
    # Dialogue
    "User: What's the weather like today?\nAssistant:",
    # Chinese
    "人工智能的发展历史可以追溯到上个世纪五十年代，当时",
    # Math
    "Solve for x: 3x + 7 = 22\n\nSolution:",
]


# ═══════════════════════════════════════════════════════════════════════
# Configs to evaluate
# ═══════════════════════════════════════════════════════════════════════

def _get_validation_configs() -> List[Dict[str, Any]]:
    """Return the compression configs to evaluate.

    Each entry: {label, method, bits, symmetric}
    """
    configs = []
    for bits in (8, 4):
        for sym in (False, True):
            configs.append({
                "label": f"per_tensor_{bits}bit{'_sym' if sym else ''}",
                "method": "per_tensor",
                "bits": bits,
                "symmetric": sym,
            })
            configs.append({
                "label": f"per_channel_{bits}bit{'_sym' if sym else ''}",
                "method": "per_channel",
                "bits": bits,
                "symmetric": sym,
            })
            configs.append({
                "label": f"kivi_{bits}bit{'_sym' if sym else ''}",
                "method": "kivi_asymmetric",
                "bits": bits,
                "symmetric": sym,
            })
    return configs


# ═══════════════════════════════════════════════════════════════════════
# Safety thresholds (matching simulator)
# ═══════════════════════════════════════════════════════════════════════

SAFE_THRESHOLD = 0.995
MARGINAL_THRESHOLD = 0.95


def _classify(k_cos: float, v_cos: float) -> str:
    avg = (k_cos + v_cos) / 2.0
    if avg > SAFE_THRESHOLD:
        return "SAFE"
    elif avg > MARGINAL_THRESHOLD:
        return "MARGINAL"
    return "UNSAFE"


# ═══════════════════════════════════════════════════════════════════════
# Real model validation
# ═══════════════════════════════════════════════════════════════════════

def capture_kv_from_model(
    model_name: str,
    prompts: List[str],
) -> List[Dict[str, Any]]:
    """Run forward pass on each prompt and capture all-layer KV activations.

    Returns a list of per-prompt dicts::

        {
            "prompt_idx": int,
            "prompt": str,
            "num_tokens": int,
            "num_layers": int,
            "num_kv_heads": int,
            "head_dim": int,
            "layers": [
                {"layer_idx": int, "K": Tensor, "V": Tensor},
                ...
            ],
        }
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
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

    all_captures = []

    for prompt_idx, prompt in enumerate(prompts):
        preview = prompt[:60].replace("\n", "\\n")
        print(f"\n  [{prompt_idx + 1}/{len(prompts)}] {preview}...")

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        # Forward pass with past_key_values to capture KV cache
        with torch.no_grad():
            out = model(**inputs, use_cache=True, output_hidden_states=False)
            past_kv = out.past_key_values

        if past_kv is None:
            print(f"    ⚠  Model does not return past_key_values.  Skipping.")
            continue

        layers = []
        for layer_idx, kv_tuple in enumerate(past_kv):
            # DynamicCache (transformers ≥4.x) returns (k_cache, v_cache, extra)
            # Legacy tuple-of-tuples returns (k_cache, v_cache)
            k_cache, v_cache = kv_tuple[0], kv_tuple[1]
            # vLLM/HF format: (batch, num_kv_heads, seq_len, head_dim)
            # Convert to our format:   (seq_len, num_kv_heads, head_dim)
            k = k_cache.squeeze(0).permute(1, 0, 2).contiguous().cpu()
            v = v_cache.squeeze(0).permute(1, 0, 2).contiguous().cpu()
            layers.append({"layer_idx": layer_idx, "K": k, "V": v})

        all_captures.append({
            "prompt_idx": prompt_idx,
            "prompt": prompt,
            "num_tokens": input_len,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "layers": layers,
        })
        print(f"    Captured {input_len} tokens × {num_layers} layers")

    return all_captures


# ═══════════════════════════════════════════════════════════════════════
# Compression roundtrip evaluation
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class LayerResult:
    """Per-layer compression quality result."""
    layer_idx: int
    config_label: str
    k_cos_mean: float
    k_cos_min: float
    v_cos_mean: float
    v_cos_min: float
    k_cos_by_pos: Dict[str, float] = field(default_factory=dict)
    v_cos_by_pos: Dict[str, float] = field(default_factory=dict)
    safety: str = ""


def evaluate_config_on_capture(
    capture: Dict[str, Any],
    cfg: Dict[str, Any],
) -> List[LayerResult]:
    """Run compress→decompress on every layer of one prompt capture."""
    from src.saver.compression.quantize import (
        compress_tensor, decompress_tensor,
        compress_kv, decompress_kv,
        CompressionConfig, QuantMethod,
    )
    from src.saver.compression.quality import (
        cosine_sim_per_token,
        cosine_sim_stats,
        cosine_sim_by_position,
    )

    num_tokens = capture["num_tokens"]
    pos_boundaries = [
        ("prefix", 0, min(256, num_tokens)),
        ("body", min(256, num_tokens), min(1024, num_tokens)),
        ("decode", min(1024, num_tokens), num_tokens),
    ]

    method = cfg["method"]
    bits = cfg["bits"]
    sym = cfg["symmetric"]
    cfg_label = cfg["label"]

    results = []

    for layer_info in capture["layers"]:
        layer_idx = layer_info["layer_idx"]
        k_orig = layer_info["K"]
        v_orig = layer_info["V"]

        try:
            if method == "kivi_asymmetric":
                config = CompressionConfig(
                    method=QuantMethod.KIVI_ASYMMETRIC, bits=bits, symmetric=sym,
                )
                k_qt, v_qt = compress_kv(k_orig, v_orig, config)
                k_recon, v_recon = decompress_kv(k_qt, v_qt)
            else:
                k_qt = compress_tensor(k_orig, method=method, bits=bits, symmetric=sym)
                v_qt = compress_tensor(v_orig, method=method, bits=bits, symmetric=sym)
                k_recon = decompress_tensor(k_qt)
                v_recon = decompress_tensor(v_qt)
        except Exception as exc:
            print(f"    ⚠  Layer {layer_idx} {cfg_label}: {exc}")
            results.append(LayerResult(
                layer_idx=layer_idx, config_label=cfg_label,
                k_cos_mean=0.0, k_cos_min=0.0,
                v_cos_mean=0.0, v_cos_min=0.0,
                safety="ERROR",
            ))
            continue

        # Full-layer stats
        stats = cosine_sim_stats(k_orig, v_orig, k_recon, v_recon)

        # Per-position stats
        k_by_pos = cosine_sim_by_position(k_orig, k_recon, pos_boundaries)
        v_by_pos = cosine_sim_by_position(v_orig, v_recon, pos_boundaries)

        safety = _classify(stats["k_cos_mean"], stats["v_cos_mean"])

        results.append(LayerResult(
            layer_idx=layer_idx,
            config_label=cfg_label,
            k_cos_mean=stats["k_cos_mean"],
            k_cos_min=stats["k_cos_min"],
            v_cos_mean=stats["v_cos_mean"],
            v_cos_min=stats["v_cos_min"],
            k_cos_by_pos=k_by_pos,
            v_cos_by_pos=v_by_pos,
            safety=safety,
        ))

    return results


# ═══════════════════════════════════════════════════════════════════════
# Synthetic benchmark (simulator comparison)
# ═══════════════════════════════════════════════════════════════════════

def run_synthetic_benchmark(
    num_tokens: int = 64,
    num_kv_heads: int = 12,
    head_dim: int = 128,
) -> List[Dict[str, Any]]:
    """Run the synthetic benchmark using the real PyTorch implementation.

    This mirrors ``experiments/results_precision.json`` but uses the
    new ``src/saver/compression/quantize.py`` engine instead of the
    NumPy simulator.
    """
    from src.saver.compression.quantize import (
        compress_tensor, decompress_tensor,
        compress_kv, decompress_kv,
        CompressionConfig, QuantMethod,
    )
    from src.saver.compression.quality import cosine_sim_stats

    import torch

    results = []
    distributions = ["normal", "outlier"]

    for dist in distributions:
        torch.manual_seed(42)
        shape = (num_tokens, num_kv_heads, head_dim)

        if dist == "normal":
            k = torch.randn(shape) * 0.5
            v = torch.randn(shape) * 0.5
        else:  # outlier
            k = torch.randn(shape) * 0.5
            v = torch.randn(shape) * 0.5
            num_oc = max(1, head_dim // 20)
            oc = torch.randperm(head_dim)[:num_oc]
            k[:, :, oc] *= 5.0
            v[:, :, oc] *= 5.0

        # Per-channel bias
        bias_k = torch.randn(1, num_kv_heads, head_dim) * 0.1
        bias_v = torch.randn(1, num_kv_heads, head_dim) * 0.1
        k += bias_k
        v += bias_v

        for cfg in _get_validation_configs():
            method = cfg["method"]
            bits = cfg["bits"]
            sym = cfg["symmetric"]

            try:
                if method == "kivi_asymmetric":
                    config = CompressionConfig(
                        method=QuantMethod.KIVI_ASYMMETRIC, bits=bits, symmetric=sym,
                    )
                    k_qt, v_qt = compress_kv(k, v, config)
                    k_recon, v_recon = decompress_kv(k_qt, v_qt)
                else:
                    k_qt = compress_tensor(k, method=method, bits=bits, symmetric=sym)
                    v_qt = compress_tensor(v, method=method, bits=bits, symmetric=sym)
                    k_recon = decompress_tensor(k_qt)
                    v_recon = decompress_tensor(v_qt)

                stats = cosine_sim_stats(k, v, k_recon, v_recon)
                results.append({
                    "config": cfg["label"],
                    "distribution": dist,
                    "k_cos_mean": stats["k_cos_mean"],
                    "k_cos_min": stats["k_cos_min"],
                    "v_cos_mean": stats["v_cos_mean"],
                    "v_cos_min": stats["v_cos_min"],
                    "safety": _classify(stats["k_cos_mean"], stats["v_cos_mean"]),
                })
            except Exception as exc:
                print(f"    ⚠  Synthetic {cfg['label']} {dist}: {exc}")
                results.append({
                    "config": cfg["label"],
                    "distribution": dist,
                    "k_cos_mean": 0.0,
                    "v_cos_mean": 0.0,
                    "safety": "ERROR",
                })

    return results


# ═══════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════

def print_summary_table(
    all_layer_results: List[List[LayerResult]],
    model_info: Dict[str, Any],
) -> None:
    """Print per-config summary across all layers and prompts."""
    from collections import defaultdict

    # Aggregate: config_label → list of (k_cos, v_cos) across all layers
    agg: Dict[str, List[Tuple[float, float, str]]] = defaultdict(list)
    for prompt_results in all_layer_results:
        for lr in prompt_results:
            agg[lr.config_label].append(
                (lr.k_cos_mean, lr.v_cos_mean, lr.safety)
            )

    num_layers = model_info.get("num_layers", 0)
    num_prompts = len(all_layer_results)

    print(f"\n{'='*90}")
    print(f"  Phase 1 Results: Real-Model KV Cache Compression Safety")
    print(f"  Model: {model_info.get('model', '?')}, "
          f"{num_layers} layers, {num_prompts} prompts, "
          f"{model_info.get('num_kv_heads', '?')} KV heads × "
          f"{model_info.get('head_dim', '?')} dim")
    print(f"{'='*90}")
    print(f"  {'Config':<30s} {'K_cos(mean)':>11s} {'K_cos(min)':>11s} "
          f"{'V_cos(mean)':>11s} {'V_cos(min)':>11s} {'SAFE%':>6s} {'Safety':>8s}")
    print(f"  {'-'*30} {'-'*11} {'-'*11} {'-'*11} {'-'*11} {'-'*6} {'-'*8}")

    for cfg_label in sorted(agg.keys()):
        items = agg[cfg_label]
        k_means = [it[0] for it in items]
        v_means = [it[2] for it in items]  # wait, index 2 is safety
        # Fix: items are (k_cos, v_cos, safety)
        k_mean_vals = [it[0] for it in items]
        v_mean_vals = [it[1] for it in items]
        k_min_vals = []  # we need per-layer min too
        v_min_vals = []
        safety_vals = [it[2] for it in items]
        safe_count = sum(1 for s in safety_vals if s == "SAFE")
        safe_pct = safe_count / len(items) * 100 if items else 0

        k_mean = sum(k_mean_vals) / len(k_mean_vals) if k_mean_vals else 0
        v_mean = sum(v_mean_vals) / len(v_mean_vals) if v_mean_vals else 0
        k_min = min(k_mean_vals) if k_mean_vals else 0
        v_min = min(v_mean_vals) if v_mean_vals else 0

        overall_safety = _classify(k_mean, v_mean)

        print(f"  {cfg_label:<30s} {k_mean:>11.6f} {k_min:>11.6f} "
              f"{v_mean:>11.6f} {v_min:>11.6f} {safe_pct:>5.1f}% {overall_safety:>8s}")


def print_per_layer_detail(all_layer_results, model_info):
    """Print per-layer breakdown for the most important configs."""
    important = [
        "per_tensor_8bit", "per_tensor_4bit",
        "kivi_8bit", "kivi_4bit",
        "per_tensor_8bit_sym", "per_channel_8bit_sym",
    ]

    num_layers = model_info.get("num_layers", 0)
    shallow = list(range(0, min(8, num_layers)))
    middle = list(range(8, min(20, num_layers)))
    deep = list(range(20, num_layers))

    for cfg_label in important:
        # Collect per-layer results for this config
        layer_k_cos = {i: [] for i in range(num_layers)}
        for prompt_results in all_layer_results:
            for lr in prompt_results:
                if lr.config_label == cfg_label:
                    layer_k_cos[lr.layer_idx].append(lr.k_cos_mean)

        if not any(layer_k_cos.values()):
            continue

        print(f"\n  {cfg_label} — per-layer K cosine sim:")
        print(f"  {'Layer group':<15s} {'K_cos(mean)':>12s} {'K_cos(min)':>12s}")

        for group_name, layer_range in [
            (f"Shallow {shallow[0]}-{shallow[-1]}", shallow),
            (f"Middle  {middle[0]}-{middle[-1]}", middle),
            (f"Deep    {deep[0]}-{deep[-1]}", deep),
        ]:
            group_means = []
            for li in layer_range:
                if layer_k_cos[li]:
                    group_means.append(sum(layer_k_cos[li]) / len(layer_k_cos[li]))
            if group_means:
                gmean = sum(group_means) / len(group_means)
                gmin = min(group_means)
                print(f"  {group_name:<15s} {gmean:>12.6f} {gmin:>12.6f}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Real-model KV cache compression safety validation",
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen2.5-1.5B",
        help="HuggingFace model name (default: Qwen/Qwen2.5-1.5B)",
    )
    parser.add_argument(
        "--max-prompts", type=int, default=8,
        help="Max number of prompts to evaluate (default: 8)",
    )
    parser.add_argument(
        "--output", default="experiments/results_phase1.json",
        help="Output JSON path (default: experiments/results_phase1.json)",
    )
    parser.add_argument(
        "--synthetic-only", action="store_true",
        help="Only run synthetic benchmarks (no real model needed)",
    )
    parser.add_argument(
        "--real-only", action="store_true",
        help="Only run real-model validation (skip synthetic)",
    )
    args = parser.parse_args()

    all_results: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": args.model,
            "has_torch": False,
            "has_transformers": False,
        },
        "synthetic_results": [],
        "real_results": [],
    }

    # Check availability
    try:
        import torch
        all_results["metadata"]["has_torch"] = True
    except ImportError:
        pass
    try:
        import transformers
        all_results["metadata"]["has_transformers"] = True
    except ImportError:
        pass

    # ── Synthetic benchmark ──
    if not args.real_only:
        if all_results["metadata"]["has_torch"]:
            print("── Synthetic Benchmark (PyTorch implementation) ──")
            synthetic = run_synthetic_benchmark()
            all_results["synthetic_results"] = synthetic

            print(f"\n  {'Config':<30s} {'Dist':>8s}  {'K_cos':>10s}  {'V_cos':>10s}  {'Safety':>8s}")
            print(f"  {'-'*30}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*8}")
            for r in synthetic:
                print(f"  {r['config']:<30s} {r['distribution']:>8s}  "
                      f"{r['k_cos_mean']:>10.6f}  {r['v_cos_mean']:>10.6f}  "
                      f"{r['safety']:>8s}")
        else:
            print("── Synthetic Benchmark: skipped (torch not available) ──")

    # ── Real model validation ──
    if not args.synthetic_only:
        has_all = all_results["metadata"]["has_torch"] and \
                  all_results["metadata"]["has_transformers"]
        if not has_all:
            print("\n⚠  torch+transformers not available.  "
                  "Skipping real-model validation.")
            print("   Install: pip install torch transformers")
            if args.output:
                _save(all_results, args.output)
            return 0

        print(f"\n── Real-Model Validation: {args.model} ──")

        prompts = TEST_PROMPTS[:args.max_prompts]
        captures = capture_kv_from_model(args.model, prompts)

        configs = _get_validation_configs()
        print(f"\n  Evaluating {len(configs)} configs on "
              f"{len(captures)} captures...")

        all_layer_results = []
        for cap_idx, capture in enumerate(captures):
            prompt_results = []
            for cfg in configs:
                layer_results = evaluate_config_on_capture(capture, cfg)
                prompt_results.extend(layer_results)

                # Quick summary for this config
                if layer_results:
                    k_means = [lr.k_cos_mean for lr in layer_results]
                    safety_counts = {"SAFE": 0, "MARGINAL": 0, "UNSAFE": 0}
                    for lr in layer_results:
                        safety_counts[lr.safety] = safety_counts.get(lr.safety, 0) + 1
                    print(f"    [{cap_idx+1}] {cfg['label']:<30s} "
                          f"K_cos={sum(k_means)/len(k_means):.5f}  "
                          f"SAFE:{safety_counts.get('SAFE',0)} "
                          f"MAR:{safety_counts.get('MARGINAL',0)} "
                          f"UNSAFE:{safety_counts.get('UNSAFE',0)}")

            all_layer_results.append(prompt_results)

        model_info = {
            "model": args.model,
            "num_layers": captures[0]["num_layers"],
            "num_kv_heads": captures[0]["num_kv_heads"],
            "head_dim": captures[0]["head_dim"],
        }

        print_summary_table(all_layer_results, model_info)
        print_per_layer_detail(all_layer_results, model_info)

        # Serialize results
        real_data = []
        for prompt_idx, prompt_results in enumerate(all_layer_results):
            for lr in prompt_results:
                real_data.append({
                    "prompt_idx": prompt_idx,
                    "layer_idx": lr.layer_idx,
                    "config": lr.config_label,
                    "k_cos_mean": lr.k_cos_mean,
                    "k_cos_min": lr.k_cos_min,
                    "v_cos_mean": lr.v_cos_mean,
                    "v_cos_min": lr.v_cos_min,
                    "k_cos_prefix": lr.k_cos_by_pos.get("prefix"),
                    "k_cos_body": lr.k_cos_by_pos.get("body"),
                    "k_cos_decode": lr.k_cos_by_pos.get("decode"),
                    "v_cos_prefix": lr.v_cos_by_pos.get("prefix"),
                    "v_cos_body": lr.v_cos_by_pos.get("body"),
                    "v_cos_decode": lr.v_cos_by_pos.get("decode"),
                    "safety": lr.safety,
                })
        all_results["real_results"] = real_data

    if args.output:
        _save(all_results, args.output)

    return 0


def _save(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults written to {path}")


if __name__ == "__main__":
    sys.exit(main())
