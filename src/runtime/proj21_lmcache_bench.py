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

# ── Prompt generators (CORPUS-based, with synthetic fallback) ──────────

def _corpus_text(corpus_id: int, target_tokens: int) -> str:
    """Get real text from CORPUS by integer id, repeated/truncated to length.

    CORPUS mapping (from src/traces/corpus.py):
      0=system_prompt, 1=tool_desc, 2=KV_Cache_doc, 3=Attention_doc,
      4=LLM_serving_doc, 5=network_stack, 6=virtual_memory,
      7=gradient_descent, 8=blockchain
    """
    try:
        from src.traces.corpus import CORPUS
        text = CORPUS.get(corpus_id, "")
    except Exception:
        text = ""
    if not text:
        text = f"[corpus_{corpus_id}] " + "analysis evaluation optimization methodology " * 20
    # Repeat/truncate to approximate target_tokens (~4 chars/token for English)
    needed_chars = target_tokens * 4
    repeats = max(1, needed_chars // max(len(text), 1) + 1)
    return (text * repeats)[:needed_chars]


def generate_long_doc_qa(doc_tokens: int = 5000, num_queries: int = 8,
                          num_docs: int = 2) -> list[str]:
    """Long document QA with shared doc prefix using CORPUS text.

    Uses real KV Cache / Attention documentation topics as shared prefixes.
    Same text → same token IDs → deterministic vLLM block-hash cache hits.
    """
    corpus_doc_ids = [2, 3, 4]  # KV Cache, Attention, LLM Serving docs
    questions = [
        "What is the main argument?", "Summarize the key points.",
        "How does this relate to ML?", "What are the implications?",
        "Compare with alternative approaches.", "What evidence supports this?",
        "Identify the limitations.", "Propose future research directions.",
    ]
    prompts = []
    for doc_idx in range(num_docs):
        cid = corpus_doc_ids[doc_idx % len(corpus_doc_ids)]
        doc_text = _corpus_text(cid, doc_tokens)
        for q_idx in range(num_queries):
            question = questions[q_idx % len(questions)]
            prompts.append(f"{doc_text}\n\nQuestion: {question}")
    random.Random(42).shuffle(prompts)
    return prompts


def generate_multi_round_chat(shared_prompt_tokens: int = 2000,
                               history_tokens: int = 4000,
                               num_users: int = 5, turns: int = 3) -> list[str]:
    """Multi-round chat with growing history using CORPUS text."""
    system_prompt = _corpus_text(0, shared_prompt_tokens)  # cid=0: system prompt
    users = []
    for u in range(num_users):
        topic_id = [6, 7, 8, 5, 2][u % 5]  # vary topics
        topic_text = _corpus_text(topic_id, history_tokens)
        for t in range(turns):
            user_msg = f"[User{u} Turn{t}] What can you explain about this topic in more detail?"
            history_portion = topic_text[:max(len(topic_text) // turns * (t + 1), 100)]
            prompt = f"{system_prompt}\n\n## Context\n{history_portion}\n\n{user_msg}"
            users.append(prompt)
    return users


def generate_agent_tool_call(system_tokens: int = 1024,
                              tool_desc_tokens: int = 2048,
                              num_sessions: int = 3,
                              turns: int = 4) -> list[str]:
    """Agent tool-call workload — variable-size tool results.

    Fixed system prompt (cid=0) + tool descriptions (cid=1) are shared.
    Each turn appends a variable-size tool result → creates load-vs-recompute
    trade-off (small hits not worth loading, large hits are).
    """
    system = _corpus_text(0, system_tokens)   # system prompt
    tools = _corpus_text(1, tool_desc_tokens)  # tool descriptions
    prompts = []
    for s in range(num_sessions):
        for t in range(turns):
            result_size = 128 * (t + 1)  # 128 → 512 tokens
            tool_result = _corpus_text(2, result_size)  # KV cache doc as tool result
            query = f"[Session{s} Turn{t}] Based on the tools available, analyze: {tool_result[:100]}..."
            prompts.append(f"{system}\n\n{tools}\n\n## Previous Results\n{tool_result}\n\n{query}")
    return prompts


# ── Concurrency helpers ────────────────────────────────────────────────

async def _send_with_semaphore(
    sem: asyncio.Semaphore,
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str,
    idx: int,
    max_tokens: int,
    model: str,
    results: list,
) -> None:
    """Send one request, release semaphore when done."""
    try:
        r = await send_request(session, base_url, prompt, max_tokens, model)
        r["idx"] = idx
        results.append(r)
    finally:
        sem.release()


# ── Server management ────────────────────────────────────────────────

def build_server_cmd(args: argparse.Namespace) -> list[str]:
    served_name = args.model.split("/")[-1].lower()
    cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl",
           args.model, "--port", str(args.port),
           "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", str(args.gpu_memory_utilization),
           "--enforce-eager", "--enable-prompt-tokens-details",
           "--served-model-name", served_name]
    # Control vLLM concurrency limit
    max_seqs = getattr(args, 'max_num_seqs', 8)
    if max_seqs:
        cmd.extend(["--max-num-seqs", str(max_seqs)])
    lmcache_cpu_gb = getattr(args, 'lmcache_cpu_gb', 2.0)
    kv_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "proj21.eviction_policy": args.policy,
            "proj21.load_policy": getattr(args, 'load_policy', 'always-load'),
            "proj21.prefetch_policy": getattr(args, 'prefetch_policy', 'no-prefetch'),
            "proj21.min_retrieve_tokens": 0,
            "lmcache.local_cpu": True,
            "lmcache.max_local_cpu_size": lmcache_cpu_gb,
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
    elif args.workload == "agent-tool-call":
        prompts = generate_agent_tool_call()
    else:
        prompts = generate_multi_round_chat(args.shared_prompt_tokens,
                                             args.history_tokens, args.num_users, args.turns)

    concurrency = getattr(args, 'concurrency', 1)
    model_name = args.model.split("/")[-1].lower()
    results: list[dict] = []

    async with aiohttp.ClientSession() as session:
        if concurrency <= 1:
            # Sequential mode (backward compatible)
            for i, prompt in enumerate(prompts):
                if i > 0:
                    await asyncio.sleep(0.1)
                r = await send_request(session, base_url, prompt,
                                       args.max_tokens, model_name)
                r["idx"] = i
                results.append(r)
        else:
            # Concurrent mode with asyncio.Semaphore throttling
            sem = asyncio.Semaphore(concurrency)
            tasks: list[asyncio.Task] = []
            for i, prompt in enumerate(prompts):
                await sem.acquire()
                task = asyncio.create_task(
                    _send_with_semaphore(sem, session, base_url, prompt,
                                        i, args.max_tokens, model_name, results)
                )
                tasks.append(task)
            if tasks:
                await asyncio.wait(tasks)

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
    p.add_argument("--workload", required=True,
                   choices=["long-doc-qa","multi-round-chat","agent-tool-call"])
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
    p.add_argument("--concurrency", type=int, default=1,
                   help="Number of concurrent requests (1=sequential)")
    p.add_argument("--max-num-seqs", type=int, default=8,
                   help="vLLM --max-num-seqs (controls scheduler concurrency)")
    p.add_argument("--lmcache-cpu-gb", type=float, default=2.0,
                   help="LMCache CPU cache size in GB (lower = more eviction pressure)")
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
