"""Qwen E2E latency comparison: Native vs SAVER Sync-1S.

Measures per-token decode latency when streaming IS actually active.
Uses a small GPU cap to force overflow after prefill.

Usage::

    python tests/test_e2e_bench.py
"""
from __future__ import annotations

import os
import sys
import time

import torch

# ═══════════════════════════════════════════════════════════════════
# Configure: small GPU cache → streaming activates during decode
# ═══════════════════════════════════════════════════════════════════

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_MODEL_LEN = 4096
GPU_MEM = 0.85

# GPU KV cache cap in blocks (block_size=16).  4 blocks = 64 tokens.
# The prompt is ~200 tokens, so the cache fills during prefill and
# subsequent decode tokens all hit the overflow path.
GPU_BLOCKS = 4

# Prompt: long enough to saturate GPU cache.
PROMPT = (
    "Write a comprehensive guide about machine learning for beginners. "
    "Cover supervised learning, unsupervised learning, and reinforcement learning. "
    "Explain key concepts like training data, labels, features, models, loss functions, "
    "gradient descent, backpropagation, neural networks, overfitting, regularization, "
    "cross-validation, and evaluation metrics. Provide concrete examples for each concept. "
    "Discuss the practical steps involved in building a machine learning project from "
    "data collection through to deployment. Include considerations about ethics, bias, "
    "and fairness in machine learning systems. "
)

MAX_TOKENS = 60              # decode tokens
NUM_WARMUP = 2


def _set_env(mode: str):
    """Set environment for the target mode."""
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["PROJ21_STREAMING_ENABLE"] = "1"
    os.environ["PROJ21_STREAMING_MAX_BLOCKS"] = str(GPU_BLOCKS)

    os.environ["PROJ21_STREAMING_ENABLE"] = (
        "0" if mode == "native" else "1"
    )

    # Ensure PYTHONPATH is set (needed in spawn subprocess).
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    existing = os.environ.get("PYTHONPATH", "")
    if proj_root not in existing:
        os.environ["PYTHONPATH"] = (
            f"{proj_root}:{existing}" if existing else proj_root
        )


def run_one_mode(mode: str) -> dict:
    """Run one E2E inference; return timing data."""
    _set_env(mode)
    torch.cuda.synchronize()

    # Late import — env must be set first.
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEM,
        max_num_seqs=1,
        disable_log_stats=True,
        enforce_eager=True,
    )

    sp = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)

    # Warmup.
    for _ in range(NUM_WARMUP):
        llm.generate("Hello, world.", sp)
    torch.cuda.synchronize()

    # Timed.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(PROMPT, sp)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    prompt_tokens = len(outputs[0].prompt_token_ids)
    out_tokens = len(outputs[0].outputs[0].token_ids)
    txt = outputs[0].outputs[0].text

    del llm
    torch.cuda.empty_cache()
    time.sleep(1)  # let GPU cool

    return dict(
        mode=mode,
        wall_s=wall,
        prompt_tokens=prompt_tokens,
        output_tokens=out_tokens,
        text=txt[:100],
    )


def main():
    print("Qwen E2E: Native vs SAVER Sync-1S")
    print(f"  Model:       {MODEL}")
    print(f"  GPU blocks:  {GPU_BLOCKS}  ({GPU_BLOCKS * 16} tokens GPU cap)")
    print(f"  Max tokens:  {MAX_TOKENS}")
    print()

    results = {}
    for mode in ["native", "sync"]:
        print(f"  [{mode}] running...", end=" ", flush=True)
        try:
            r = run_one_mode(mode)
            results[mode] = r
            tps = r["output_tokens"] / r["wall_s"] if r["wall_s"] > 0 else 0
            mpk = r["wall_s"] / r["output_tokens"] * 1000 if r["output_tokens"] > 0 else 0
            print(f"{r['wall_s']:.2f}s  {r['output_tokens']}tok  "
                  f"{tps:.1f} tok/s  {mpk:.1f} ms/tok")
        except Exception as exc:
            print(f"FAILED: {exc}")
            results[mode] = None

    print()
    print("=" * 75)
    print(f"  {'Mode':8s}  {'Wall':>7s}  {'Tok':>5s}  {'tok/s':>7s}  "
          f"{'ms/tok':>8s}  {'vs Native':>10s}  {'prompt':>7s}")
    print("  " + "-" * 65)

    base_tps = None
    if results.get("native"):
        base_tps = results["native"]["output_tokens"] / results["native"]["wall_s"]

    for mode in ["native", "sync"]:
        r = results.get(mode)
        if r is None:
            print(f"  {mode:8s}  FAILED")
            continue
        tps = r["output_tokens"] / r["wall_s"]
        mpk = r["wall_s"] / r["output_tokens"] * 1000
        vs = tps / base_tps if base_tps else 1
        print(f"  {mode:8s}  {r['wall_s']:6.2f}s  {r['output_tokens']:5d}  "
              f"{tps:7.1f}  {mpk:8.1f}  {vs:9.1%}  {r['prompt_tokens']:6d}")

    print()
    for mode in ["native", "sync"]:
        if results.get(mode):
            print(f"  [{mode}] {results[mode]['text']}...")


if __name__ == "__main__":
    main()
