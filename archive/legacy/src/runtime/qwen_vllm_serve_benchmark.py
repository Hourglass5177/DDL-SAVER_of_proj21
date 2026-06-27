"""Measure TTFT, ITL, E2EL, tokens/s, GPU/CPU memory via vllm serve.

Launches ``vllm serve`` as a subprocess, sends streaming requests to the
OpenAI-compatible API, and records per-request timing metrics together with
memory usage snapshots.

Three backends are supported via ``--lmcache-mode``:
  none   vLLM APC only (no LMCache) — baseline
  cpu    LMCache CPU offload via LocalCPUBackend
  file   LMCache disk offload via LocalDiskBackend

Usage::

    ./scripts/run_qwen_vllm_serve_benchmark.sh \\
        --lmcache-mode cpu --max-tokens 64 --enforce-eager

The script outputs a JSON summary to stdout.  Use ``--events-output`` to also
write a standalone JSON file.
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
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Thread, Event
from typing import Any

from src.runtime.qwen_vllm_apc_smoke import (
    build_prompt_token_ids,
    common_prefix_len,
)
from src.runtime.qwen_lmcache_offload_smoke import (
    build_kv_transfer_config,
    default_disk_path,
    load_lmcache_yaml,
    repo_root,
    resolve_repo_path,
)
from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Measure TTFT/ITL/E2EL/tokens/s via vllm serve."
    )

    # LMCache mode
    ap.add_argument("--lmcache-mode", choices=["none", "cpu", "file"],
                    default="none",
                    help="none=baseline, cpu=LocalCPUBackend, file=LocalDiskBackend")
    ap.add_argument("--lmcache-config", default="configs/lmcache_cpu.yaml",
                    help="LMCache YAML config (used only when mode != none).")
    ap.add_argument("--local-disk-path", default=None,
                    help="Override lmcache.local_disk for file backend.")

    # Model
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-model-len", type=int, default=640)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--enable-prefix-caching", action="store_true")

    # Prefix
    ap.add_argument("--shared-prefix-tokens", type=int, default=256)
    ap.add_argument("--num-requests", type=int, default=2,
                    help="Requests to send (first=store, rest=lookup).")
    ap.add_argument("--between-requests-sleep", type=float, default=0.0)

    # Server
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--server-ready-timeout", type=int, default=120)

    # Memory
    ap.add_argument("--memory-poll-interval", type=float, default=0.1)

    # WSL
    ap.add_argument("--disable-wsl-uva-workaround", action="store_true")

    # API
    ap.add_argument("--api", choices=["completions", "chat"],
                    default="completions",
                    help="OpenAI API endpoint to use (default: completions).")

    # Output
    ap.add_argument("--force-process-exit", action="store_true")
    ap.add_argument("--results-output", default=None,
                    help="Write JSON summary to this file in addition to stdout.")

    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RequestMetrics:
    index: int = 0
    success: bool = False
    ttft_ms: float = 0.0
    itl_ms: list[float] = field(default_factory=list)
    mean_itl_ms: float = 0.0
    e2el_ms: float = 0.0
    tpot_ms: float = 0.0
    tokens_per_second: float = 0.0
    output_tokens: int = 0
    prompt_len: int = 0
    num_cached_tokens: int | None = None
    generated_text: str = ""
    error: str = ""


@dataclass
class MemorySnapshot:
    gpu_used_mb: float = 0.0
    gpu_total_mb: float = 0.0
    cpu_rss_mb: float = 0.0
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
#  Memory monitor (background thread)
# ---------------------------------------------------------------------------

class MemoryMonitor:
    """Poll nvidia-smi and psutil in a daemon thread."""

    def __init__(self, poll_interval: float = 0.1) -> None:
        self._interval = poll_interval
        self._stop = Event()
        self._snapshots: list[MemorySnapshot] = []
        self._thread: Thread | None = None
        self._baseline: MemorySnapshot | None = None

    def capture_baseline(self) -> None:
        """Take and store a single snapshot before the monitor thread starts."""
        snap = self._poll_once()
        if snap is not None:
            self._baseline = snap
            self._snapshots.append(snap)

    def start(self) -> None:
        self._thread = Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            snap = self._poll_once()
            if snap is not None:
                self._snapshots.append(snap)
            self._stop.wait(self._interval)

    def _poll_once(self) -> MemorySnapshot | None:
        try:
            gpu = self._poll_gpu()
            cpu = self._poll_cpu()
            return MemorySnapshot(
                gpu_used_mb=gpu[0],
                gpu_total_mb=gpu[1],
                cpu_rss_mb=cpu,
                timestamp=time.perf_counter(),
            )
        except Exception:
            return None

    @staticmethod
    def _poll_gpu() -> tuple[float, float]:
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        parts = result.stdout.strip().split(", ")
        return float(parts[0]), float(parts[1])

    @staticmethod
    def _poll_cpu() -> float:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)

    # -- accessors ---------------------------------------------------------

    @property
    def snapshots(self) -> list[MemorySnapshot]:
        return list(self._snapshots)

    @property
    def peak_gpu_mb(self) -> float:
        return max((s.gpu_used_mb for s in self._snapshots), default=0.0)

    @property
    def peak_cpu_mb(self) -> float:
        return max((s.cpu_rss_mb for s in self._snapshots), default=0.0)

    @property
    def baseline_gpu_mb(self) -> float | None:
        if self._baseline is not None:
            return self._baseline.gpu_used_mb
        return self._snapshots[0].gpu_used_mb if self._snapshots else None

    @property
    def baseline_cpu_mb(self) -> float | None:
        if self._baseline is not None:
            return self._baseline.cpu_rss_mb
        return self._snapshots[0].cpu_rss_mb if self._snapshots else None

    def summary(self) -> dict[str, Any]:
        baseline = self._baseline or (self._snapshots[0] if self._snapshots else None)
        gpu_total = baseline.gpu_total_mb if baseline else 0.0
        return {
            "baseline_gpu_mb": self.baseline_gpu_mb,
            "peak_gpu_mb": self.peak_gpu_mb,
            "gpu_delta_mb": (
                round(self.peak_gpu_mb - (self.baseline_gpu_mb or 0), 1)
            ),
            "gpu_total_mb": gpu_total,
            "baseline_cpu_mb": self.baseline_cpu_mb,
            "peak_cpu_mb": self.peak_cpu_mb,
            "cpu_delta_mb": (
                round(self.peak_cpu_mb - (self.baseline_cpu_mb or 0), 1)
            ),
            "num_snapshots": len(self._snapshots),
            "poll_interval": self._interval,
        }


# ---------------------------------------------------------------------------
#  Server lifecycle helpers
# ---------------------------------------------------------------------------

def is_wsl() -> bool:
    return "microsoft" in " ".join(platform.uname()).lower()


def build_server_cmd(args: argparse.Namespace) -> list[str]:
    """Build the server subprocess command line."""
    if is_wsl() and not args.disable_wsl_uva_workaround:
        # Use WSL wrapper so the workaround runs inside the subprocess
        cmd = [sys.executable, "-m", "src.runtime._vllm_serve_wsl"]
    else:
        cmd = ["vllm", "serve"]

    cmd += [
        args.model,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--dtype", args.dtype,
    ]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    if args.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")

    return cmd


def start_server(args: argparse.Namespace) -> subprocess.Popen:
    server_cmd = build_server_cmd(args)

    # If LMCache is enabled, add kv-transfer-config
    if args.lmcache_mode != "none":
        config_path = resolve_repo_path(args.lmcache_config)
        lmcache_yaml = load_lmcache_yaml(config_path)
        kv_config, effective_disk = build_kv_transfer_config(
            lmcache_yaml,
            args.local_disk_path,
            use_native_connector=False,
        )
        kv_config_json = json.dumps(kv_config)
        server_cmd.extend(["--kv-transfer-config", kv_config_json])
    else:
        config_path = None
        lmcache_yaml = None

    sanitized = " ".join(shlex.quote(p) for p in server_cmd)
    print(f"[benchmark] launching server: {sanitized}", file=sys.stderr, flush=True)

    server_proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Spin up a daemon thread to echo server output to stderr for debugging
    def _echo_output() -> None:
        assert server_proc.stdout is not None
        for line in server_proc.stdout:
            print(f"[server] {line.rstrip()}", file=sys.stderr, flush=True)

    Thread(target=_echo_output, daemon=True).start()

    return server_proc


async def wait_for_server_ready(base_url: str, model_name: str, timeout: float = 180) -> bool:
    """Poll the completions endpoint until the engine responds (200 or 400).

    Uvicorn starts immediately but returns 502 while the engine is still
    initialising.  200 or 400 both mean the engine is accepting work.
    """
    import aiohttp

    start = time.monotonic()
    probe_payload = {
        "model": model_name,
        "prompt": "hi",
        "max_tokens": 1,
        "temperature": 0,
    }
    async with aiohttp.ClientSession() as session:
        while time.monotonic() - start < timeout:
            try:
                async with session.post(
                    f"{base_url}/v1/completions",
                    json=probe_payload,
                ) as resp:
                    if resp.status in (200, 400):
                        elapsed = time.monotonic() - start
                        print(
                            f"[benchmark] server ready after {elapsed:.1f}s "
                            f"(status {resp.status})",
                            file=sys.stderr, flush=True,
                        )
                        return True
                    print(
                        f"[benchmark] waiting for engine... "
                        f"(status {resp.status})",
                        file=sys.stderr, flush=True,
                    )
            except (aiohttp.ClientError, OSError):
                pass
            await asyncio.sleep(2)
    raise TimeoutError(f"Server engine not ready after {timeout}s")


def stop_server(server_proc: subprocess.Popen) -> None:
    """Gracefully terminate the server subprocess."""
    if server_proc.poll() is not None:
        return
    server_proc.terminate()
    try:
        server_proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        print("[benchmark] server did not exit, sending kill", file=sys.stderr)
        server_proc.kill()
        server_proc.wait()


# ---------------------------------------------------------------------------
#  Streaming request (aiohttp SSE — mirrors vLLM endpoint_request_func.py)
# ---------------------------------------------------------------------------

async def send_streaming_request(
    session,  # aiohttp.ClientSession
    api_url: str,
    model_name: str,
    prompt_token_ids: list[int],
    max_tokens: int,
    temperature: float,
    api: str = "completions",
) -> RequestMetrics:
    """Send one streaming request and measure TTFT / ITL / E2EL."""

    metrics = RequestMetrics()
    if api == "completions":
        payload = {
            "model": model_name,
            "prompt": prompt_token_ids,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    else:
        # Chat endpoint fallback
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": " ".join(str(t) for t in prompt_token_ids)}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    generated: list[str] = []
    st = time.perf_counter()
    most_recent = st
    first_chunk = False

    try:
        async with session.post(url=api_url, json=payload) as resp:
            if resp.status != 200:
                metrics.error = f"HTTP {resp.status}: {resp.reason}"
                return metrics

            async for chunk_bytes in resp.content:
                chunk_str = chunk_bytes.decode("utf-8").strip()
                if not chunk_str:
                    continue
                for message in chunk_str.split("\n\n"):
                    message = message.strip()
                    if not message or not message.startswith("data: "):
                        continue
                    chunk = message.removeprefix("data: ")
                    if chunk == "[DONE]":
                        continue
                    try:
                        data = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices", [])
                    usage = data.get("usage", {})

                    if usage:
                        if usage.get("completion_tokens"):
                            metrics.output_tokens = usage["completion_tokens"]
                        if usage.get("prompt_tokens"):
                            metrics.prompt_len = usage["prompt_tokens"]

                    if "prompt_tokens_details" in usage:
                        details = usage["prompt_tokens_details"]
                        if "cached_tokens" in details:
                            metrics.num_cached_tokens = details["cached_tokens"]

                    if not choices:
                        continue

                    timestamp = time.perf_counter()
                    text = choices[0].get("text", "")
                    if not text and "delta" in choices[0]:
                        text = choices[0]["delta"].get("content", "")
                    if not text and "message" in choices[0]:
                        text = choices[0]["message"].get("content", "")

                    if not first_chunk:
                        first_chunk = True
                        metrics.ttft_ms = (timestamp - st) * 1000
                    else:
                        metrics.itl_ms.append((timestamp - most_recent) * 1000)

                    most_recent = timestamp
                    if text:
                        generated.append(text)

        if first_chunk:
            metrics.success = True
            metrics.generated_text = "".join(generated)
            metrics.e2el_ms = (most_recent - st) * 1000
            if metrics.itl_ms:
                metrics.mean_itl_ms = round(
                    sum(metrics.itl_ms) / len(metrics.itl_ms), 2
                )
            # tpot = (e2el - ttft) / (output_tokens - 1)  when available
            if metrics.output_tokens > 1 and metrics.e2el_ms > metrics.ttft_ms:
                metrics.tpot_ms = round(
                    (metrics.e2el_ms - metrics.ttft_ms) / (metrics.output_tokens - 1), 2
                )
            # decode-phase tokens/s
            decode_sec = (metrics.e2el_ms - metrics.ttft_ms) / 1000
            if decode_sec > 0 and metrics.output_tokens > 1:
                metrics.tokens_per_second = round(
                    (metrics.output_tokens - 1) / decode_sec, 1
                )
            elif metrics.e2el_ms > 0 and metrics.output_tokens > 0:
                metrics.tokens_per_second = round(
                    metrics.output_tokens / (metrics.e2el_ms / 1000), 1
                )
    except Exception as exc:
        metrics.error = str(exc)

    return metrics


# ---------------------------------------------------------------------------
#  Orchestration
# ---------------------------------------------------------------------------

async def run_benchmark(args: argparse.Namespace, model_name: str) -> dict[str, Any]:
    """Full benchmark orchestrator (async)."""

    import aiohttp

    # 1. Start server
    server_proc = start_server(args)
    base_url = f"http://{args.host}:{args.port}"
    api_path = "/v1/completions" if args.api == "completions" else "/v1/chat/completions"
    api_url = f"{base_url}{api_path}"

    server_start = time.perf_counter()
    try:
        # 2. Wait for ready
        await wait_for_server_ready(base_url, model_name, timeout=args.server_ready_timeout)
        server_ready_sec = round(time.perf_counter() - server_start, 1)

        # 3. Take baseline memory snapshot, then start monitoring
        monitor = MemoryMonitor(poll_interval=args.memory_poll_interval)
        monitor.capture_baseline()
        monitor.start()

        # 4. Send requests
        results: list[RequestMetrics] = []
        async with aiohttp.ClientSession() as session:
            for idx in range(args.num_requests):
                # All requests share the same prefix; first stores, rest look up
                prompt_ids = (
                    first_prompt_ids if idx == 0 else second_prompt_ids
                )
                m = await send_streaming_request(
                    session, api_url, model_name, prompt_ids,
                    args.max_tokens, args.temperature,
                    api=args.api,
                )
                m.index = idx
                results.append(m)

                if idx == 0 and args.between_requests_sleep > 0:
                    print(
                        f"[benchmark] sleeping {args.between_requests_sleep:.1f}s...",
                        file=sys.stderr, flush=True,
                    )
                    await asyncio.sleep(args.between_requests_sleep)

        # 5. Stop memory monitor
        monitor.stop()

    finally:
        # 6. Stop server
        stop_server(server_proc)

    # 7. Build summary
    req_summaries = []
    for r in results:
        req_summaries.append({
            "index": r.index,
            "success": r.success,
            "ttft_ms": r.ttft_ms,
            "itl_ms": r.itl_ms,
            "mean_itl_ms": r.mean_itl_ms,
            "e2el_ms": r.e2el_ms,
            "tpot_ms": r.tpot_ms,
            "tokens_per_second": r.tokens_per_second,
            "output_tokens": r.output_tokens,
            "prompt_len": r.prompt_len,
            "num_cached_tokens": r.num_cached_tokens,
            "output_preview": r.generated_text[:120],
            "error": r.error,
        })

    speedup = None
    if len(results) >= 2 and results[0].e2el_ms > 0 and results[1].e2el_ms > 0:
        speedup = round(results[0].e2el_ms / results[1].e2el_ms, 3)

    return {
        "server_ready_seconds": server_ready_sec,
        "requests": req_summaries,
        "second_vs_first_speedup": speedup,
        "memory": monitor.summary(),
        "server_stopped": True,
    }


# ---------------------------------------------------------------------------
#  main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # WSL workaround (this process only — subprocess handled by build_server_cmd)
    workaround_applied = False
    if not args.disable_wsl_uva_workaround:
        workaround_applied = apply_wsl_uva_workaround()

    # Validate LMCache config
    config_path = None
    lmcache_yaml = None
    if args.lmcache_mode != "none":
        config_path = resolve_repo_path(args.lmcache_config)
        lmcache_yaml = load_lmcache_yaml(config_path)
        os.environ["LMCACHE_CONFIG_FILE"] = str(config_path)

    # Build prompt token IDs
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    global first_prompt_ids, second_prompt_ids
    first_prompt_ids, second_prompt_ids, prefix_preview = build_prompt_token_ids(
        tokenizer, args.shared_prefix_tokens,
    )
    shared_tokens = common_prefix_len(first_prompt_ids, second_prompt_ids)

    # Run benchmark
    model_name = args.model  # vLLM uses model path as the served model name by default
    bench_result = asyncio.run(run_benchmark(args, model_name))

    # Compose final summary
    summary: dict[str, Any] = {
        "model": args.model,
        "lmcache_mode": args.lmcache_mode,
        "lmcache_config": str(config_path) if config_path else None,
        "lmcache_yaml": lmcache_yaml,
        "wsl_uva_workaround": workaround_applied,
        "enforce_eager": args.enforce_eager,
        "enable_prefix_caching": args.enable_prefix_caching,
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "num_requests": args.num_requests,
        "first_prompt_tokens": len(first_prompt_ids),
        "second_prompt_tokens": len(second_prompt_ids),
        "shared_prefix_tokens": shared_tokens,
        "lmcache_chunk_size": (
            lmcache_yaml.get("chunk_size") if lmcache_yaml else None
        ),
        "between_requests_sleep": args.between_requests_sleep,
        **bench_result,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    # Optionally write to file
    if args.results_output:
        out_path = resolve_repo_path(args.results_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary["_collected_at"] = datetime.now().isoformat()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[benchmark] results saved to {out_path}", file=sys.stderr)

    if args.force_process_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


first_prompt_ids: list[int] = []
second_prompt_ids: list[int] = []

if __name__ == "__main__":
    main()
