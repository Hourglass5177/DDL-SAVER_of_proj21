"""LMCache-standard workload benchmarks for Proj21 strategy evaluation.

Creates genuine eviction pressure in resource-constrained scenarios:
- Shared document prefixes (CORPUS real text → deterministic cache hits)
- Growing conversation history (multi-turn with expanding context)
- Controlled KV cache (limited GPU + LMCache CPU capacity)
- Arrival scheduling (burst/poisson/fixed modes from simulator traces)
- Configurable concurrency (PCIe bandwidth contention)

Usage:
    python src/runtime/proj21_lmcache_bench.py --workload long-doc-qa --policy hybrid
    python src/runtime/proj21_lmcache_bench.py --workload agent-tool-call --policy lru \\
        --load-policy cost-aware-load --concurrency 3 --arrival-mode burst \\
        --gpu 0.55 --lmcache-cpu-gb 0.5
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
    "proj21-gdsf", "proj21-saver",
]

ALL_LOAD_POLICIES = [
    "always-load", "threshold-load", "completion-aware-load",
    "cost-aware-load", "adaptive-load", "eviction-aware-load",
    "hybrid-load", "saver-load",
]

ALL_PREFETCH_POLICIES = [
    "no-prefetch", "sequential", "priority-aware", "adaptive", "saver",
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


# ── Arrival scheduling (ported from simulator traces) ──────────────────

def _build_arrival_schedule(prompts: list[str], mode: str = "fixed",
                            interval: float = 0.1, burst_ratio: float = 0.3,
                            arrival_rate: float = 3.0,
                            burst_size: int = 12, idle_sec: float = 10.0,
                            num_bursts: int = 3, seed: int = 42) -> list[float]:
    """Build per-prompt arrival delays (seconds from start).

    Modes (matching simulator trace generators):
      - "fixed": uniform interval between each request
      - "poisson": exponential inter-arrival at given rate
      - "burst": first burst_ratio arrive simultaneously, rest Poisson
      - "burst-idle": alternating burst waves with idle periods
      - "all-at-once": all requests arrive simultaneously

    Returns list of absolute arrival times in seconds.
    """
    n = len(prompts)
    if mode == "all-at-once":
        return [0.0] * n

    rng = random.Random(seed)
    arrivals = [0.0]

    if mode == "fixed":
        for i in range(1, n):
            arrivals.append(arrivals[-1] + interval)

    elif mode == "poisson":
        for i in range(1, n):
            gap = rng.expovariate(1.0 / max(0.01, arrival_rate))
            arrivals.append(arrivals[-1] + max(0.01, gap))

    elif mode == "burst":
        n_burst = max(1, int(n * burst_ratio))
        # First n_burst all at time 0
        arrivals = [0.0] * n_burst
        # Rest trickle in via Poisson
        for i in range(n_burst, n):
            gap = rng.expovariate(1.0 / max(0.01, arrival_rate))
            arrivals.append(arrivals[-1] + max(0.01, gap))

    elif mode == "burst-idle":
        arrivals = []
        t = 0.0
        for b in range(num_bursts):
            burst_start = t
            for j in range(burst_size):
                if len(arrivals) >= n:
                    break
                # Requests within a burst arrive within a 0.5s window
                arrivals.append(burst_start + rng.uniform(0, 0.5))
            if len(arrivals) >= n:
                break
            t = burst_start + idle_sec  # idle period before next burst
        # Trim to n
        arrivals = arrivals[:n]

    else:
        # Unknown mode → all at once
        return [0.0] * n

    return arrivals[:n]


# ── Resource monitoring ────────────────────────────────────────────────

class _ResourceMonitor:
    """CPU/memory sampling during benchmark.

    Monitors the vLLM SERVER process (not the benchmark client)
    by finding the vllm server subprocess via process tree
    (matches vllm.entrypoints.openai, vllm serve, or _vllm_serve_wsl).
    Falls back to system-wide CPU if server PID cannot be found.
    """

    def __init__(self):
        self._samples: list[tuple[float, float, float]] = []  # (time, cpu%, rss_mb)
        self._start_rss: float = 0.0
        self._server_pid: int | None = None
        self._cpu_init_done = False
        try:
            import psutil
            self._proc = psutil.Process()  # benchmark client, for reference
            # First call to cpu_percent(interval=None) seeds the counter
            psutil.cpu_percent(interval=None)
            self._cpu_init_done = True
        except Exception:
            self._proc = None

    def _find_server_pid(self) -> int | None:
        """Locate the vLLM server PID via process tree."""
        try:
            import psutil
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                cmdline = proc.info.get('cmdline') or []
                cmd_str = ' '.join(cmdline)
                if 'vllm.entrypoints.openai' in cmd_str or 'vllm serve' in cmd_str or '_vllm_serve_wsl' in cmd_str:
                    return proc.info['pid']
        except Exception:
            pass
        return None

    def sample(self) -> None:
        try:
            import psutil
            # System-wide CPU: call with interval=None after first seed call
            cpu = psutil.cpu_percent(interval=None) if self._cpu_init_done else 0.0

            # Find and measure vLLM server RSS if not yet found
            if self._server_pid is None:
                self._server_pid = self._find_server_pid()
            rss = 0.0
            if self._server_pid is not None:
                try:
                    sp = psutil.Process(self._server_pid)
                    rss = sp.memory_info().rss / (1024 * 1024)
                    if self._start_rss == 0.0:
                        self._start_rss = rss
                except psutil.NoSuchProcess:
                    self._server_pid = None  # will re-find next time
            self._samples.append((time.perf_counter(), cpu, rss))
        except Exception:
            pass

    def summary(self) -> dict:
        if not self._samples:
            return {"cpu_pct_mean": 0, "cpu_pct_max": 0,
                    "rss_peak_mb": 0, "rss_delta_mb": 0, "rss_start_mb": 0}
        cpus = [s[1] for s in self._samples if s[1] > 0]
        rsss = [s[2] for s in self._samples if s[2] > 0]
        return {
            "cpu_pct_mean": round(sum(cpus) / len(cpus), 1) if cpus else 0,
            "cpu_pct_max": round(max(cpus), 1) if cpus else 0,
            "rss_peak_mb": round(max(rsss), 1) if rsss else 0,
            "rss_delta_mb": round(max(rsss) - min(rsss), 1) if len(rsss) >= 2 else 0,
            "rss_start_mb": round(self._start_rss, 1),
        }


# ── Server management ────────────────────────────────────────────────

def build_server_cmd(args: argparse.Namespace) -> list[str]:
    served_name = args.model.split("/")[-1].lower()
    wsl = getattr(args, 'wsl', False)
    if wsl:
        cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl",
               args.model, "--port", str(args.port),
               "--max-model-len", str(args.max_model_len),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--enforce-eager", "--enable-prompt-tokens-details",
               "--served-model-name", served_name]
    else:
        cmd = ["vllm", "serve",
               args.model, "--port", str(args.port),
               "--max-model-len", str(args.max_model_len),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--enforce-eager", "--enable-prompt-tokens-details",
               "--served-model-name", served_name]
    max_seqs = getattr(args, 'max_num_seqs', 8)
    if max_seqs:
        cmd.extend(["--max-num-seqs", str(max_seqs)])

    baseline = getattr(args, 'baseline_mode', None)
    lmcache_cpu_gb = getattr(args, 'lmcache_cpu_gb', 2.0)

    if baseline:
        # Baseline mode: no Proj21Connector, use LMCache default LRU
        # lmcache-cpu: LMCache with CPU backend
        # lmcache-file: LMCache with local disk backend
        # apc: vLLM APC only (no LMCache at all)
        if baseline == "apc":
            cmd.extend(["--enable-prefix-caching"])
            # No kv-transfer-config → no LMCache
        else:
            kv_config = {
                "kv_connector": "LMCacheConnectorV1Dynamic",
                "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lmcache.local_cpu": baseline != "lmcache-file",
                    "lmcache.max_local_cpu_size": lmcache_cpu_gb,
                    "lmcache.save_decode_cache": True,
                    "lmcache.chunk_size": 64,
                },
            }
            if baseline == "lmcache-file":
                kv_config["kv_connector_extra_config"]["lmcache.local_disk"] = "tmp/lmcache-baseline"
                kv_config["kv_connector_extra_config"]["lmcache.max_local_disk_size"] = 2.0
            cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    elif getattr(args, 'connector_mode', 'lmcache') == 'offload':
        # Offload mode: vLLM-native OffloadingConnector
        # Custom spec registered at import time (in _vllm_serve_wsl or vllm serve)
        # via PROJ21_PRELOAD_OFFLOAD_SPEC env var — no spec_module_path needed
        cpu_bytes = int(lmcache_cpu_gb * 1024**3)
        is_saver = "saver" in args.policy
        kv_config = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": "proj21-saver" if is_saver else "lru",
                "block_size": 16,
                "offload_prompt_only": False,
            },
        }
        if is_saver:
            kv_config["kv_connector_extra_config"]["spec_name"] = "Proj21TieringOffloadingSpec"
        cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    elif getattr(args, 'connector_mode', 'lmcache') in ('saver', 'saver-v2'):
        # SAVER native mode: our own three-tier storage system
        # Uses SAVERConnector/SAVERConnectorV2 with custom GPU/CPU/SSD tiers
        cpu_bytes = int(lmcache_cpu_gb * 1024**3)
        connector_mode = getattr(args, 'connector_mode', 'lmcache')
        connector_name = "SAVERConnectorV2" if connector_mode == "saver-v2" else "SAVERConnector"
        connector_module = (
            "src.integration.vllm.connector_v2"
            if connector_mode == "saver-v2"
            else "src.integration.vllm.connector"
        )
        kv_config = {
            "kv_connector": connector_name,
            "kv_connector_module_path": connector_module,
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "cpu_capacity_bytes": cpu_bytes,
                "ssd_capacity_bytes": int(cpu_bytes * 2),
                "enable_ssd": (lmcache_cpu_gb >= 0.3),
            },
        }
        cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    else:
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
    arrival_mode = getattr(args, 'arrival_mode', 'fixed')
    model_name = args.model.split("/")[-1].lower()
    results: list[dict] = []
    peak_concurrent = 0
    active_count = 0
    active_lock = asyncio.Lock()

    # Resource monitoring
    monitor = _ResourceMonitor()

    # Build arrival schedule
    arrival_times = _build_arrival_schedule(
        prompts, mode=arrival_mode,
        interval=getattr(args, 'request_interval', 0.1),
        burst_ratio=getattr(args, 'burst_ratio', 0.3),
        arrival_rate=getattr(args, 'arrival_rate', 3.0),
    )
    t_bench_start = time.perf_counter()

    async def _send_timed(prompt, idx, arrival_time):
        nonlocal active_count, peak_concurrent
        # Wait until scheduled arrival time
        now = time.perf_counter() - t_bench_start
        if arrival_time > now:
            await asyncio.sleep(arrival_time - now)
        # Track concurrency
        async with active_lock:
            active_count += 1
            if active_count > peak_concurrent:
                peak_concurrent = active_count
        try:
            r = await send_request(session, base_url, prompt, args.max_tokens, model_name)
            r["idx"] = idx
            results.append(r)
        finally:
            async with active_lock:
                active_count -= 1
            monitor.sample()

    monitor.sample()  # baseline sample before any requests

    async with aiohttp.ClientSession() as session:
        if concurrency <= 1:
            # Sequential mode with arrival schedule
            for i, (prompt, arr) in enumerate(zip(prompts, arrival_times)):
                await _send_timed(prompt, i, arr)
        else:
            # Concurrent mode: arrival schedule + Semaphore throttling
            sem = asyncio.Semaphore(concurrency)
            tasks = []

            async def _send_concurrent(prompt, idx, arrival_time):
                # Wait until scheduled arrival time
                now = time.perf_counter() - t_bench_start
                if arrival_time > now:
                    await asyncio.sleep(arrival_time - now)
                # Acquire semaphore (may wait if at concurrency limit)
                async with sem:
                    nonlocal active_count, peak_concurrent
                    async with active_lock:
                        active_count += 1
                        if active_count > peak_concurrent:
                            peak_concurrent = active_count
                    try:
                        r = await send_request(session, base_url, prompt,
                                               args.max_tokens, model_name)
                        r["idx"] = idx
                        results.append(r)
                    finally:
                        async with active_lock:
                            active_count -= 1
                        monitor.sample()

            for i, (prompt, arr) in enumerate(zip(prompts, arrival_times)):
                task = asyncio.create_task(_send_concurrent(prompt, i, arr))
                tasks.append(task)
            if tasks:
                await asyncio.wait(tasks)

    successes = [r for r in results if r.get("success")]
    errors = [r for r in results if not r.get("success")]
    # Collect first few error messages for debugging
    error_samples = [e.get("error", "unknown")[:120] for e in errors[:3]]
    ttfts = [r["ttft_ms"] for r in successes]
    e2els = [r["e2el_ms"] for r in successes]
    total_cached = sum(r.get("cached_tokens",0) for r in successes)
    total_prompt = sum(r.get("prompt_tokens",0) for r in successes)
    total_output = sum(r.get("output_tokens",0) for r in successes)
    total_e2el = sum(e2els)
    total_tokens_all = total_prompt + total_output

    # ── Cold vs warm request analysis ──────────────────────────────
    cold_requests = [r for r in successes if r.get("cached_tokens", 0) == 0]
    warm_requests = [r for r in successes if r.get("cached_tokens", 0) > 0]
    cold_ttft = (sum(r["ttft_ms"] for r in cold_requests) /
                 max(len(cold_requests), 1))
    warm_ttft_mean = (sum(r["ttft_ms"] for r in warm_requests) /
                      max(len(warm_requests), 1))
    warm_ttft_ratio = round(warm_ttft_mean / max(cold_ttft, 0.001), 3)

    # ── Eviction quality metrics (measure OUR policy, not vLLM APC) ─
    # reload_penalty: extra TTFT from CPU reloads beyond best-case GPU hit
    min_warm_ttft = min((r["ttft_ms"] for r in warm_requests), default=0)
    reload_penalty_ms = round(warm_ttft_mean - min_warm_ttft, 1)
    # eviction_quality: 1.0 = perfect (all warm hits at GPU speed)
    eviction_quality = round(1.0 - reload_penalty_ms / max(cold_ttft, 0.001), 3)

    # ── Prefix sharing ratio (vLLM APC, NOT our policy!) ────────────
    # This measures vLLM's internal GPU prefix cache behavior.
    # All strategies get the same value for the same workload.
    # Real policy comparison: use warm_ttft_ratio + reload_penalty_ms.
    warm_cached = sum(r.get("cached_tokens",0) for r in warm_requests)
    warm_prompt = sum(r.get("prompt_tokens",0) for r in warm_requests)
    warm_hit_rate = round(warm_cached / max(warm_prompt, 1), 4)
    per_request_hit_ratio = round(len(warm_requests) / max(len(successes), 1), 3)

    resource = monitor.summary()

    # ── Context extension factor (fixed formula) ────────────────────
    # GPU-only: max tokens that fit in GPU KV cache without offloading.
    # With LMCache: total tokens processed across all tiers.
    # Extension = how many × beyond GPU-only capacity the system handles.
    GPU_MiB = 8188
    if "0.6B" in args.model:
        model_mib = 1229; bytes_per_tok = 114688
    else:
        model_mib = 3482; bytes_per_tok = 114688
    gpu_cache_bytes = args.gpu_memory_utilization * GPU_MiB * 1024 * 1024
    model_bytes = model_mib * 1024 * 1024
    kv_cache_bytes = max(0, gpu_cache_bytes - model_bytes)
    max_gpu_tokens = int(kv_cache_bytes / bytes_per_tok) if kv_cache_bytes > 0 else 8192
    context_extension = round(total_tokens_all / max(max_gpu_tokens, 1), 2)
    # Per-request peak: can a single long request exceed GPU capacity?
    max_single_prompt = max((r.get("prompt_tokens", 0) for r in successes), default=0)
    peak_extension = round(max_single_prompt / max(max_gpu_tokens, 1), 2)

    return {
        "workload": args.workload, "policy": args.policy,
        "gpu_util": args.gpu_memory_utilization,
        "num_prompts": len(prompts), "num_success": len(successes),
        "num_errors": len(errors),
        "error_samples": error_samples,
        # ── Core latency ──
        "ttft_mean_ms": round(sum(ttfts)/len(ttfts),1) if ttfts else 0,
        "e2el_mean_ms": round(sum(e2els)/len(e2els),1) if e2els else 0,
        "total_tokens_per_sec": round(total_output/max(total_e2el/1000,0.001),1),
        # ── Eviction quality (measures OUR policy, not vLLM APC) ──
        "cold_ttft_ms": round(cold_ttft, 1),
        "warm_ttft_ms": round(warm_ttft_mean, 1),
        "warm_ttft_ratio": warm_ttft_ratio,
        "reload_penalty_ms": reload_penalty_ms,
        "eviction_quality": eviction_quality,
        # ── Prefix sharing stats (vLLM APC, policy-independent) ──
        "prefix_sharing_ratio": round(total_cached/max(total_prompt,1),4),
        "warm_hit_rate": warm_hit_rate,
        "per_request_hit_ratio": per_request_hit_ratio,
        "avg_cached_tokens": round(total_cached/max(len(successes),1),1),
        # ── Competition metrics ──
        "avg_access_latency_ms": round(total_e2el/max(total_tokens_all,1),1),
        "context_extension_factor": context_extension,
        "peak_extension_factor": peak_extension,
        "max_gpu_tokens_est": max_gpu_tokens,
        # Resource overhead
        "cpu_pct_mean": resource["cpu_pct_mean"],
        "cpu_pct_max": resource["cpu_pct_max"],
        "rss_peak_mb": resource["rss_peak_mb"],
        "rss_delta_mb": resource["rss_delta_mb"],
        # Concurrency
        "arrival_mode": arrival_mode,
        "concurrency": concurrency,
        "peak_concurrent": peak_concurrent,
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
    p.add_argument("--gpu-memory-utilization", type=float, default=0.60)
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
    # Arrival scheduling (ported from simulator traces)
    p.add_argument("--arrival-mode", default="fixed",
                   choices=["fixed", "poisson", "burst", "burst-idle", "all-at-once"],
                   help="Request arrival pattern (default: fixed interval)")
    p.add_argument("--burst-ratio", type=float, default=0.3,
                   help="Fraction of requests in initial burst (burst mode)")
    p.add_argument("--arrival-rate", type=float, default=3.0,
                   help="Poisson arrival rate (requests/sec, poisson/burst modes)")
    p.add_argument("--request-interval", type=float, default=0.1,
                   help="Fixed interval between requests in seconds")
    # Baseline comparison
    p.add_argument("--baseline-mode", default=None,
                   choices=["apc", "lmcache-cpu", "lmcache-file"],
                   help="Run baseline (no Proj21Connector) for comparison")
    p.add_argument("--connector-mode", default="lmcache",
                   choices=["lmcache", "offload", "saver", "saver-v2"],
                   help="Connector: lmcache, offload, saver(v1), saver-v2(native control plane)")
    p.add_argument("--compare-to", default=None,
                   help="Path to baseline JSON result for relative metrics")
    p.add_argument("--wsl", action="store_true",
                   help="Enable WSL2 workarounds (env vars, UVA patch, nvidia-smi path)")
    p.add_argument("--port", type=int, default=18001)
    p.add_argument("--output", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    # Auto-detect WSL2 and always set env vars for it
    if not getattr(args, 'wsl', False):
        try:
            import platform
            if 'microsoft' in platform.uname().release.lower():
                args.wsl = True
        except Exception:
            pass
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT)
    # Always set WSL2 env vars — they don't hurt on native Linux
    env.setdefault("VLLM_HOST_IP", "127.0.0.1")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("NCCL_SOCKET_IFNAME", "lo")
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    # Preload offload spec for SAVER in offload mode
    if getattr(args, 'connector_mode', 'lmcache') == 'offload' and "saver" in args.policy:
        env["PROJ21_PRELOAD_OFFLOAD_SPEC"] = "1"
    cmd = build_server_cmd(args)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                           cwd=str(_REPO_ROOT))
    t0 = time.perf_counter()
    while time.perf_counter()-t0 < 180:
        line = proc.stdout.readline()
        if not line:
            rc = proc.poll()
            if rc is not None:
                # Read remaining output for error diagnostics
                remaining = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"vLLM server exited rc={rc} after {time.perf_counter()-t0:.0f}s. Last output: {remaining[-500:]}")
            continue
        if "Application startup complete" in line:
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
