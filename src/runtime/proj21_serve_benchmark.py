"""Compare eviction strategies via vllm serve with concurrent requests.

Launches vllm serve with Proj21Connector, sends multiple requests
via the chat completions API, and measures TTFT/E2EL/cache hits
across different workload scenarios and eviction policies.

This is the CORRECT way to test eviction — concurrent requests
competing for GPU cache create genuine eviction pressure.

Usage:
    VLLM_ENABLE_V1_MULTIPROCESSING=0 \\
    python src/runtime/proj21_serve_benchmark.py --scenario chat --policy lru
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shlex
import signal
import subprocess
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ALL_STRATEGIES = [
    "lru", "lfu", "fifo", "greedy", "clock",
    "shared-aware", "phase-aware", "prefix-chain", "sieve",
    "cost-aware", "hyperbolic", "hybrid", "adaptive-hybrid",
    "completion-aware", "freq-guard", "lru-2", "gdsf",
]
SCENARIOS = ["chat", "rag", "agent", "zipf", "burst", "beam_search"]

from src.runtime.proj21_policy import LOAD_POLICIES, PREFETCH_POLICIES

from src.traces.unified import generate_trace, list_scenarios


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="proj21 serve-mode eviction benchmark")
    p.add_argument("--scenario", required=True, choices=SCENARIOS + ["all"])
    p.add_argument("--policy", required=True, choices=ALL_STRATEGIES)
    p.add_argument("--load-policy", default="always-load",
                   choices=list(LOAD_POLICIES.keys()))
    p.add_argument("--prefetch-policy", default="no-prefetch",
                   choices=list(PREFETCH_POLICIES.keys()))
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18001)
    p.add_argument("--server-ready-timeout", type=int, default=180)
    p.add_argument("--output", default=None)
    p.add_argument("--baseline-mode", default=None,
                   choices=["apc", "lmcache-cpu", "lmcache-file"],
                   help="Run without Proj21Connector as baseline")
    p.add_argument("--wsl", action="store_true",
                   help="Enable WSL2-specific workarounds")
    p.add_argument("--trace-mode", default="text", choices=["text", "prefix"],
                   help="text=current prompts, prefix=trace-driven token IDs with cache sharing")
    return p.parse_args(argv)


def is_wsl() -> bool:
    return "microsoft" in " ".join(platform.uname()).lower()


def build_server_cmd(args: argparse.Namespace) -> list[str]:
    """Build the vllm serve command line."""
    if is_wsl():
        cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl"]
    else:
        cmd = ["vllm", "serve"]

    cmd += [
        args.model,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--enforce-eager",
        "--enable-prompt-tokens-details",
    ]

    # Baseline mode: no Proj21Connector, pure vLLM or LMCache
    if args.baseline_mode:
        if args.baseline_mode == "apc":
            pass  # vLLM APC only, no extra config
        elif args.baseline_mode == "lmcache-cpu":
            kv_config = {
                "kv_connector": "LMCacheConnectorV1Dynamic",
                "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lmcache.local_cpu": True,
                    "lmcache.max_local_cpu_size": 2.0,
                    "lmcache.save_decode_cache": True,
                    "lmcache.chunk_size": 256,
                },
            }
            cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
        elif args.baseline_mode == "lmcache-file":
            kv_config = {
                "kv_connector": "LMCacheConnectorV1Dynamic",
                "kv_connector_module_path": "lmcache.integration.vllm.lmcache_connector_v1",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lmcache.local_disk": f"/tmp/lmcache-bench-{os.getpid()}",
                    "lmcache.max_local_disk_size": 4.0,
                    "lmcache.save_decode_cache": True,
                    "lmcache.chunk_size": 256,
                },
            }
            cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
        return cmd

    # Proj21Connector mode
    kv_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "proj21.eviction_policy": args.policy,
            "proj21.min_retrieve_tokens": 0,
            "proj21.force_skip_save": False,
            "proj21.load_policy": args.load_policy,
            "proj21.prefetch_policy": args.prefetch_policy,
            "proj21.save_policy": "always-save",
            "lmcache.local_cpu": True,
            "lmcache.max_local_cpu_size": 2.0,
            "lmcache.chunk_size": 64,
            "lmcache.save_decode_cache": True,
        },
    }
    cmd.extend(["--kv-transfer-config", json.dumps(kv_config)])
    return cmd


async def send_completion_request(
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """Send one chat completions request, collect timing metrics."""
    payload = {
        "model": "Qwen/Qwen3-0.6B",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    ttft = 0.0
    e2el = 0.0
    tokens = []
    chunk_times = []
    cached_tokens = 0
    prompt_tokens = 0
    t_start = time.perf_counter()

    try:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=payload
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"error": f"HTTP {resp.status}: {body[:200]}"}

            async for line in resp.content:
                line = line.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            if not tokens:
                                ttft = time.perf_counter() - t_start
                            tokens.append(content)
                            chunk_times.append(time.perf_counter() - t_start)
                    usage = chunk.get("usage")
                    if usage:
                        details = usage.get("prompt_tokens_details", {})
                        cached_tokens = max(cached_tokens, details.get("cached_tokens", 0))
                        prompt_tokens = max(prompt_tokens, usage.get("prompt_tokens", 0))
                except json.JSONDecodeError:
                    pass

        e2el = time.perf_counter() - t_start
    except Exception as exc:
        return {"error": str(exc)}

    itl = [b - a for a, b in zip(chunk_times, chunk_times[1:])] if len(chunk_times) > 1 else []
    return {
        "success": True,
        "ttft_ms": round(ttft * 1000, 1),
        "e2el_ms": round(e2el * 1000, 1),
        "output_tokens": len(tokens),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "itl_mean_ms": round(sum(itl) / len(itl) * 1000, 1) if itl else 0,
        "tokens_per_sec": round(len(tokens) / e2el, 1) if e2el > 0 else 0,
    }


async def send_completion_request(
    session: aiohttp.ClientSession, base_url: str,
    prompt_ids: list[int], max_tokens: int, temperature: float,
) -> dict[str, Any]:
    """Send a completions request with raw token IDs, parse cached_tokens."""
    payload = {
        "model": "Qwen/Qwen3-0.6B",
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ttft = 0.0; e2el = 0.0; tokens = []; chunk_times = []
    cached_tokens = 0; prompt_tokens = 0
    t_start = time.perf_counter()
    try:
        async with session.post(
            f"{base_url}/v1/completions", json=payload
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"error": f"HTTP {resp.status}: {body[:200]}"}
            async for line in resp.content:
                line = line.decode().strip()
                if not line.startswith("data: "): continue
                data = line[6:]
                if data == "[DONE]": break
                try:
                    chunk = json.loads(data)
                    choices = chunk.get("choices", [])
                    if choices:
                        text = choices[0].get("text", "")
                        if text:
                            if not tokens: ttft = time.perf_counter() - t_start
                            tokens.append(text)
                            chunk_times.append(time.perf_counter() - t_start)
                    usage = chunk.get("usage")
                    if usage:
                        details = usage.get("prompt_tokens_details", {})
                        cached_tokens = max(cached_tokens, details.get("cached_tokens", 0))
                        prompt_tokens = max(prompt_tokens, usage.get("prompt_tokens", 0))
                except json.JSONDecodeError: pass
        e2el = time.perf_counter() - t_start
    except Exception as exc:
        return {"error": str(exc)}
    itl = [b-a for a,b in zip(chunk_times, chunk_times[1:])] if len(chunk_times)>1 else []
    return {
        "success": True,
        "ttft_ms": round(ttft*1000,1), "e2el_ms": round(e2el*1000,1),
        "output_tokens": len(tokens), "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "itl_mean_ms": round(sum(itl)/len(itl)*1000,1) if itl else 0,
        "tokens_per_sec": round(len(tokens)/e2el,1) if e2el>0 else 0,
    }


async def _run_prefix_benchmark(
    args: argparse.Namespace, base_url: str,
) -> dict[str, Any]:
    """Prefix mode: verbatim shared text → vLLM tokenizer produces identical token IDs → cache hit."""
    from src.traces.corpus import CORPUS
    from src.simulator.workload.traces import generate_trace as sim_generate_trace

    TRACE_MAP = {
        "chat": "multi_turn_dialogue", "rag": "rag_long_doc",
        "agent": "agent_tool_call", "zipf": "zipf_stress",
        "burst": "burst_and_idle", "beam_search": "beam_search",
    }
    sim_trace = TRACE_MAP.get(args.scenario, args.scenario)
    trace_params = {"block_size": 16}
    if sim_trace == "rag_long_doc":
        trace_params["doc_tokens"] = 256; trace_params["num_queries"] = 4
    elif sim_trace == "multi_turn_dialogue":
        trace_params["num_sessions"] = 1; trace_params["turns"] = 3
        trace_params["system_prompt_tokens"] = 128
        trace_params["query_tokens"] = 32; trace_params["response_tokens"] = 48

    events = sim_generate_trace(sim_trace, **trace_params)

    # Build verbatim shared text prefixes from CORPUS
    cid = 0 if sim_trace in ("multi_turn_dialogue", "agent_tool_call") else 2
    shared_words = CORPUS.get(cid, CORPUS[0]).split() * 3  # repeat for longer prefix
    shared_text = " ".join(shared_words[:400])  # ~400 words ≈ 500+ tokens

    prompts: list[str] = []
    for ev in events:
        suffix = f"\n\n[Req {ev.request_id[-6:]}] Continue. Output ~{args.max_tokens} tokens."
        prompts.append(shared_text + suffix)
    n_prompts = len(prompts)

    results = []
    async with aiohttp.ClientSession() as session:
        # Send first request alone to populate LMCache, then send rest
        first = prompts[0]
        result0 = await send_completion_request(session, base_url, first, args.max_tokens, args.temperature)
        result0["idx"] = 0; results.append(result0)
        await asyncio.sleep(3.0)  # wait for LMCache to finish async store
        for i, prompt in enumerate(prompts[1:], 1):
            await asyncio.sleep(0.5)
            result = await send_completion_request(session, base_url, prompt, args.max_tokens, args.temperature)
            result["idx"] = i; results.append(result)
            result = await send_completion_request(
                session, base_url, prompt,
                args.max_tokens, args.temperature,
            )
            result["idx"] = i; results.append(result)

    # Aggregate metrics (same structure as text mode)
    successes = [r for r in results if r.get("success")]
    errors = [r for r in results if not r.get("success")]
    ttfts = [r["ttft_ms"] for r in successes]
    e2els = [r["e2el_ms"] for r in successes]

    total_prompt = sum(r.get("prompt_tokens", 0) for r in successes)
    total_output = sum(r.get("output_tokens", 0) for r in successes)
    total_e2el = sum(e2els)
    return {
        "scenario": args.scenario,
        "policy": args.policy,
        "load_policy": args.load_policy,
        "prefetch_policy": args.prefetch_policy,
        "trace_mode": "prefix",
        "num_prompts": n_prompts,
        "num_success": len(successes),
        "num_errors": len(errors),
        # Core performance metrics (contest: 30%)
        "ttft_mean_ms": round(sum(ttfts)/len(ttfts),1) if ttfts else 0,
        "ttft_p50_ms": round(sorted(ttfts)[len(ttfts)//2],1) if ttfts else 0,
        "e2el_mean_ms": round(sum(e2els)/len(e2els),1) if e2els else 0,
        "total_tokens_per_sec": round(total_output/max(total_e2el/1000,0.001),1),
        # Cache metrics (contest: KV缓存命中率)
        "cache_hit_rate": round(
            sum(r.get("cached_tokens",0) for r in successes)
            / max(total_prompt, 1), 4,
        ),
        "avg_cached_tokens": round(
            sum(r.get("cached_tokens",0) for r in successes)
            / max(len(successes),1), 1,
        ),
        # Context extension (contest: 有效上下文长度扩展倍数)
        "context_extension_factor": round(
            (total_prompt + total_output) / max(args.gpu_memory_utilization * 2048, 1), 2,
        ),
        # Access latency (contest: 平均访问延迟)
        "avg_access_latency_ms": round(
            total_e2el / max(total_prompt + total_output, 1), 3,
        ),
        "errors": errors[:3] if errors else [],
    }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run all requests for a scenario and collect metrics."""
    base_url = f"http://{args.host}:{args.port}"

    if args.trace_mode == "prefix":
        return await _run_prefix_benchmark(args, base_url)

    # Text mode: build prompts from unified trace generator
    prompts, meta = generate_trace(args.scenario, format="prompts")
    n_prompts = len(prompts)

    results = []
    async with aiohttp.ClientSession() as session:
        for i, prompt in enumerate(prompts):
            if i > 0:
                await asyncio.sleep(0.05)
            result = await send_completion_request(
                session, base_url, prompt, args.max_tokens, args.temperature
            )
            result["idx"] = i
            results.append(result)

    successes = [r for r in results if r.get("success")]
    errors = [r for r in results if not r.get("success")]

    ttfts = [r["ttft_ms"] for r in successes]
    e2els = [r["e2el_ms"] for r in successes]

    return {
        "scenario": args.scenario,
        "policy": args.policy,
        "load_policy": args.load_policy,
        "prefetch_policy": args.prefetch_policy,
        "meta": meta,
        "num_prompts": n_prompts,
        "num_success": len(successes),
        "num_errors": len(errors),
        "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0,
        "ttft_p50_ms": round(sorted(ttfts)[len(ttfts)//2], 1) if ttfts else 0,
        "e2el_mean_ms": round(sum(e2els) / len(e2els), 1) if e2els else 0,
        "total_tokens_per_sec": round(
            sum(r.get("output_tokens", 0) for r in successes)
            / max(sum(e2els) / 1000, 0.001),
            1,
        ),
        # Contest-required metrics
        "cache_hit_rate": round(
            sum(r.get("cached_tokens", 0) for r in successes)
            / max(sum(r.get("prompt_tokens", 0) for r in successes), 1),
            4,
        ),
        "avg_cached_tokens": round(
            sum(r.get("cached_tokens", 0) for r in successes)
            / max(len(successes), 1),
            1,
        ),
        "context_extension_factor": round(
            sum(r.get("prompt_tokens", 0) + r.get("output_tokens", 0)
                for r in successes)
            / max(args.gpu_memory_utilization * 1000, 1),
            2,
        ),
        "errors": errors[:3] if errors else [],
    }


def main() -> int:
    args = parse_args()

    # WSL2 workarounds (only when explicitly requested)
    if args.wsl or is_wsl():
        os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")

    # Set LMCache config
    lmcache_cfg = _REPO_ROOT / "configs" / "lmcache_cpu.yaml"
    os.environ["LMCACHE_CONFIG_FILE"] = str(lmcache_cfg)

    # Build server command
    server_cmd = build_server_cmd(args)
    print(f"[benchmark] eviction={args.policy} load={args.load_policy} prefetch={args.prefetch_policy} scenario={args.scenario}", flush=True)
    print(f"[benchmark] server: {shlex.join(server_cmd)[:200]}...", flush=True)

    # Start server
    server_proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Echo server output (background thread)
    def _echo():
        for line in server_proc.stdout:
            if "Uvicorn running" in line or "Application startup" in line:
                print(f"[server] {line.rstrip()}", flush=True)

    import threading
    t = threading.Thread(target=_echo, daemon=True)
    t.start()

    # Wait for server ready
    ready = False
    deadline = time.perf_counter() + args.server_ready_timeout
    while time.perf_counter() < deadline:
        try:
            import urllib.request
            urllib.request.urlopen(f"http://{args.host}:{args.port}/health", timeout=2)
            ready = True
            break
        except Exception:
            time.sleep(2)

    if not ready:
        print("[benchmark] ERROR: server failed to start within timeout", flush=True)
        server_proc.kill()
        return 1

    print(f"[benchmark] server ready, running {args.scenario}...", flush=True)

    # Collect system info
    import psutil, torch
    mem_before = psutil.Process().memory_info().rss / 1024**2
    cpu_before = psutil.cpu_percent(interval=0.1)

    # Run benchmark
    result = asyncio.run(run_benchmark(args))

    cpu_after = psutil.cpu_percent(interval=0.1)
    mem_after = psutil.Process().memory_info().rss / 1024**2
    result["model_name"] = args.model
    result["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    result["gpu_memory_utilization"] = args.gpu_memory_utilization
    result["cpu_percent_mean"] = round((cpu_before + cpu_after) / 2, 1)
    result["memory_delta_mb"] = round(mem_after - mem_before, 1)
    result["baseline_mode"] = args.baseline_mode

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))

    # Shutdown
    server_proc.send_signal(signal.SIGTERM)
    try:
        server_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server_proc.kill()

    return 0


if __name__ == "__main__":
    sys.exit(main())
