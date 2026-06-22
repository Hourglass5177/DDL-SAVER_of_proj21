"""LMCache-standard workload benchmarks for Proj21 strategy evaluation.

Adapts LMCache v0.4.7's built-in benchmark workloads (long_doc_qa,
multi_round_chat) to run through Proj21Connector vLLM serve.

Creates genuine eviction pressure through:
- Shared document prefixes (all queries share the same long doc)
- Growing conversation history (multi-turn with expanding context)
- Controlled KV cache volume (limited GPU memory utilization)

Usage:
    python src/runtime/proj21_lmcache_bench.py --workload long-doc-qa --policy hybrid
    python src/runtime/proj21_lmcache_bench.py --workload multi-round-chat --policy lru --gpu 0.30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

_REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_STRATEGIES = [
    "proj21-lru", "proj21-lfu", "proj21-fifo", "proj21-greedy",
    "proj21-clock", "proj21-shared-aware", "proj21-phase-aware",
    "proj21-prefix-chain", "proj21-sieve", "proj21-cost-aware",
    "proj21-hyperbolic", "proj21-hybrid", "proj21-adaptive-hybrid",
    "proj21-completion-aware", "proj21-freq-guard", "proj21-lru-2",
    "proj21-gdsf",
]

ALL_LOAD_POLICIES = [
    "always-load", "threshold-load", "completion-aware-load",
    "cost-aware-load", "adaptive-load", "eviction-aware-load",
    "hybrid-load",
]

ALL_PREFETCH_POLICIES = [
    "no-prefetch", "sequential", "priority-aware", "adaptive",
]

# ── Prompt generators (adapted from LMCache workloads) ─────────────────

def _random_text(target_tokens: int) -> str:
    """Generate ~target_tokens of synthetic text using repeats."""
    word = "document "
    return (word * max(target_tokens // 2, 1))[:target_tokens * 4]


def generate_long_doc_qa(doc_tokens: int = 5000, num_queries: int = 8,
                          num_docs: int = 2) -> list[str]:
    """Long document QA with shared doc prefix.

    Each prompt = [shared document] + [unique question].
    All queries for a doc share the identical document prefix.
    """
    questions = [
        "What is the main argument?", "Summarize the key points.",
        "How does this relate to ML?", "What are the implications?",
        "Compare with alternative approaches.", "What evidence supports this?",
        "Identify the limitations.", "Propose future research directions.",
    ]
    prompts = []
    for doc_idx in range(num_docs):
        doc = f"[Document {doc_idx}] " + _random_text(doc_tokens)
        for q_idx in range(num_queries):
            question = questions[q_idx % len(questions)]
            prompts.append(f"{doc}\n\nQuestion: {question}")
    # Shuffle: first request per doc populates cache, rest should hit
    random.Random(42).shuffle(prompts)
    return prompts


def generate_multi_round_chat(shared_prompt_tokens: int = 2000,
                               history_tokens: int = 4000,
                               num_users: int = 5, turns: int = 3) -> list[str]:
    """Multi-round chat with growing history.

    Each turn adds to the conversation history. Later turns have
    much longer prompts (history accumulation) → cache pressure.
    """
    system_prompt = "[System] " + _random_text(shared_prompt_tokens)
    users = []
    for u in range(num_users):
        history = _random_text(history_tokens)
        for t in range(turns):
            user_msg = f"[User{u} Turn{t}] What happens next?"
            # Turn N includes all previous history + new query
            prompt = f"{system_prompt}\n\n{history[:history_tokens//turns * (t+1)]}\n\n{user_msg}"
            users.append(prompt)
    return users


# ── Server management ────────────────────────────────────────────────

def build_server_cmd(args: argparse.Namespace) -> list[str]:
    # Derive a short served model name from the full model path
    served_name = args.model.split("/")[-1].lower()
    cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl",
           args.model, "--port", str(args.port),
           "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", str(args.gpu_memory_utilization),
           "--enforce-eager", "--enable-prompt-tokens-details",
           "--served-model-name", served_name]
    kv_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "proj21.eviction_policy": args.policy,
            "proj21.load_policy": getattr(args, 'load_policy', 'always-load'),
            "proj21.prefetch_policy": getattr(args, 'prefetch_policy', 'no-prefetch'),
            "proj21.min_retrieve_tokens": 0,
            "lmcache.local_cpu": True, "lmcache.max_local_cpu_size": 2.0,
            "lmcache.save_decode_cache": True, "lmcache.chunk_size": 64,
        },
    }
    cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    return cmd


# ── Request sending ───────────────────────────────────────────────────

async def send_request(session: aiohttp.ClientSession, base_url: str,
                        prompt: str, max_tokens: int, model: str = "qwen3-0.6b") -> dict[str, Any]:
    payload = {"model": model, "prompt": prompt,
               "max_tokens": max_tokens, "temperature": 0,
               "stream": True, "stream_options": {"include_usage": True}}
    ttft = 0.0; e2el = 0.0; tokens = []; chunk_times = []
    cached = 0; ptoks = 0
    t_start = time.perf_counter()
    try:
        async with session.post(f"{base_url}/v1/completions", json=payload) as r:
            if r.status != 200: return {"error": f"HTTP {r.status}"}
            async for line in r.content:
                l = line.decode().strip()
                if not l.startswith("data: "): continue
                d = l[6:]
                if d == "[DONE]": continue
                try:
                    chunk = json.loads(d)
                    choices = chunk.get("choices", [])
                    if choices:
                        text = choices[0].get("text", "")
                        if text:
                            if not tokens: ttft = time.perf_counter() - t_start
                            tokens.append(text)
                            chunk_times.append(time.perf_counter() - t_start)
                    usage = chunk.get("usage")
                    if usage:
                        ptoks = max(ptoks, usage.get("prompt_tokens", 0))
                        det = usage.get("prompt_tokens_details")
                        if det: cached = max(cached, det.get("cached_tokens", 0))
                except json.JSONDecodeError: pass
        e2el = time.perf_counter() - t_start
    except Exception as e: return {"error": str(e)}
    return {"success": True, "ttft_ms": round(ttft*1000,1),
            "e2el_ms": round(e2el*1000,1), "output_tokens": len(tokens),
            "prompt_tokens": ptoks, "cached_tokens": cached}


# ── Main ─────────────────────────────────────────────────────────────

async def run_benchmark(args: argparse.Namespace):
    base_url = f"http://127.0.0.1:{args.port}"
    if args.workload == "long-doc-qa":
        prompts = generate_long_doc_qa(args.doc_tokens, args.num_queries)
    else:
        prompts = generate_multi_round_chat(args.shared_prompt_tokens,
                                             args.history_tokens, args.num_users, args.turns)

    results = []
    async with aiohttp.ClientSession() as session:
        for i, prompt in enumerate(prompts):
            if i > 0: await asyncio.sleep(0.1)
            r = await send_request(session, base_url, prompt, args.max_tokens,
                                    model=args.model.split("/")[-1].lower())
            r["idx"] = i; results.append(r)

    successes = [r for r in results if r.get("success")]
    errors = [r for r in results if not r.get("success")]
    ttfts = [r["ttft_ms"] for r in successes]
    e2els = [r["e2el_ms"] for r in successes]
    total_cached = sum(r.get("cached_tokens",0) for r in successes)
    total_prompt = sum(r.get("prompt_tokens",0) for r in successes)
    total_output = sum(r.get("output_tokens",0) for r in successes)
    total_e2el = sum(e2els)

    return {
        "workload": args.workload, "policy": args.policy,
        "gpu_util": args.gpu_memory_utilization,
        "num_prompts": len(prompts), "num_success": len(successes),
        "num_errors": len(errors),
        "ttft_mean_ms": round(sum(ttfts)/len(ttfts),1) if ttfts else 0,
        "e2el_mean_ms": round(sum(e2els)/len(e2els),1) if e2els else 0,
        "total_tokens_per_sec": round(total_output/max(total_e2el/1000,0.001),1),
        "cache_hit_rate": round(total_cached/max(total_prompt,1),4),
        "avg_cached_tokens": round(total_cached/max(len(successes),1),1),
        "model": args.model,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Proj21 LMCache-standard benchmark")
    p.add_argument("--workload", required=True, choices=["long-doc-qa","multi-round-chat"])
    p.add_argument("--policy", required=True, choices=ALL_STRATEGIES)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    p.add_argument("--doc-tokens", type=int, default=5000)
    p.add_argument("--num-queries", type=int, default=8)
    p.add_argument("--shared-prompt-tokens", type=int, default=2000)
    p.add_argument("--history-tokens", type=int, default=4000)
    p.add_argument("--num-users", type=int, default=5)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--load-policy", default="always-load", choices=ALL_LOAD_POLICIES)
    p.add_argument("--prefetch-policy", default="no-prefetch", choices=ALL_PREFETCH_POLICIES)
    p.add_argument("--port", type=int, default=18001)
    p.add_argument("--output", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    cmd = build_server_cmd(args)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    t0 = time.perf_counter()
    while time.perf_counter()-t0 < 120:
        if "Application startup complete" in (proc.stderr.readline() or ""):
            print(f"[bench] Ready ({time.perf_counter()-t0:.0f}s)", flush=True); break

    result = asyncio.run(run_benchmark(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))

    proc.send_signal(signal.SIGTERM)
    try: proc.wait(timeout=15)
    except subprocess.TimeoutExpired: proc.kill()


if __name__ == "__main__":
    main()
