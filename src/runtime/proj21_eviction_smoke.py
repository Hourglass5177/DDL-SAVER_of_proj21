"""Smoke test: verify each proj21 eviction strategy with vLLM + LMCache.

Runs a single strategy configuration and outputs a JSON summary::

    python src/runtime/proj21_eviction_smoke.py --eviction-policy hybrid

Uses the 2-request shared-prefix pattern (same as LMCache offload smoke):
1. Request 1 stores KV cache via LMCache.
2. Request 2 shares the prefix — retrieves from LMCache.

Behavior differences between strategies are observable via:
- ``num_cached_tokens`` (how many tokens were cached/retrieved)
- Timing ratios (second vs first request)
- LMCache log stats (if enabled)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# All registered eviction policies
ALL_STRATEGIES = [
    "lru", "lfu", "fifo", "greedy", "clock",
    "shared-aware", "phase-aware", "prefix-chain", "sieve",
    "cost-aware", "hyperbolic", "hybrid", "adaptive-hybrid",
    "completion-aware", "freq-guard", "lru-2", "gdsf",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="proj21 eviction strategy smoke test",
    )
    p.add_argument("--eviction-policy", required=True, choices=ALL_STRATEGIES)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--shared-prefix-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=640)
    p.add_argument("--max-tokens", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--disable-async-scheduling", action="store_true", default=True)
    p.add_argument("--allow-remote-tokenizer", action="store_true")
    p.add_argument("--disable-wsl-uva-workaround", action="store_true")
    p.add_argument("--output", default=None, help="Write JSON result to file")
    p.add_argument("--force-process-exit", action="store_true",
                   help="Use os._exit(0) to avoid WSL2 GC hang after vLLM cleanup")
    return p.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_prompt_token_ids(
    tokenizer: Any, shared_prefix_tokens: int,
) -> tuple[list[int], list[int], str]:
    base = (
        "The capital of France is Paris, a city known for its rich history "
        "and cultural landmarks such as the Eiffel Tower and the Louvre Museum. "
        "France is located in Western Europe and has a population of over "
        "67 million people. The country is famous for its cuisine, wine, "
        "and fashion industry. "
    )
    first_suffix = "What is the capital of France?"
    second_suffix = "What can you tell me about Paris?"

    base_ids = tokenizer.encode(base, add_special_tokens=True)
    first_suffix_ids = tokenizer.encode(first_suffix, add_special_tokens=False)
    second_suffix_ids = tokenizer.encode(second_suffix, add_special_tokens=False)

    while len(base_ids) < shared_prefix_tokens:
        base_ids.extend(base_ids[: shared_prefix_tokens - len(base_ids)])
    base_ids = base_ids[:shared_prefix_tokens]

    first = base_ids + first_suffix_ids
    second = base_ids + second_suffix_ids
    preview = tokenizer.decode(base_ids[:20]) + "..."

    return first, second, preview


def timed_generate(llm: Any, prompt_token_ids: list[int], sampling_params: Any) -> dict:
    started = time.perf_counter()
    outputs = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling_params,
        use_tqdm=False,
    )
    elapsed = time.perf_counter() - started
    req_output = outputs[0] if outputs else None
    output = (
        req_output.outputs[0]
        if req_output is not None and req_output.outputs
        else None
    )
    return {
        "seconds": round(elapsed, 3),
        "output": output.text.strip() if output else "",
        "generated_tokens": len(output.token_ids) if output else 0,
        "num_cached_tokens": (
            req_output.num_cached_tokens if req_output is not None else None
        ),
    }


def main() -> int:
    args = parse_args()

    # WSL2 workarounds (auto-detect, can disable with --disable-wsl-uva-workaround)
    from src.runtime.qwen_vllm_smoke import is_wsl as _is_wsl
    if _is_wsl():
        os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        os.environ.setdefault("PYTHONHASHSEED", "0")

    if _is_wsl() and not args.disable_wsl_uva_workaround:
        from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround
        apply_wsl_uva_workaround()

    # LMCache config
    lmcache_config_path = repo_root() / "configs" / "lmcache_cpu.yaml"
    os.environ["LMCACHE_CONFIG_FILE"] = str(lmcache_config_path)

    # Tokenize
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        local_files_only=not args.allow_remote_tokenizer,
    )
    first_prompt, second_prompt, preview = build_prompt_token_ids(
        tokenizer, args.shared_prefix_tokens,
    )
    shared_tokens = sum(1 for a, b in zip(first_prompt, second_prompt) if a == b)

    print(f"Strategy: {args.eviction_policy}", flush=True)
    print(f"Shared prefix: {shared_tokens} tokens", flush=True)
    print(f"Preview: {preview}", flush=True)

    # Build kv_transfer_config with proj21 eviction policy
    extra_config = {
        "proj21.eviction_policy": args.eviction_policy,
        "proj21.min_retrieve_tokens": 0,
        "proj21.force_skip_save": False,
        "proj21.load_policy": "always-load",
        "proj21.prefetch_policy": "no-prefetch",
        "proj21.save_policy": "always-save",
        "lmcache.local_cpu": True,
        "lmcache.max_local_cpu_size": 2.0,
        "lmcache.chunk_size": 256,
        "lmcache.save_decode_cache": False,
    }
    kv_transfer_config = {
        "kv_connector": "Proj21Connector",
        "kv_connector_module_path": "src.runtime.proj21_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_config,
    }

    from vllm import LLM, SamplingParams

    load_start = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        kv_transfer_config=kv_transfer_config,
    )
    load_sec = round(time.perf_counter() - load_start, 3)
    print(f"[OK] vLLM + Proj21Connector loaded in {load_sec}s", flush=True)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    print("  Request 1 (store)...", flush=True)
    first = timed_generate(llm, first_prompt, sampling_params)
    time.sleep(0.5)

    print("  Request 2 (lookup)...", flush=True)
    second = timed_generate(llm, second_prompt, sampling_params)

    speedup = first["seconds"] / second["seconds"] if second["seconds"] > 0 else None

    result = {
        "strategy": args.eviction_policy,
        "model": args.model,
        "shared_prefix_tokens": shared_tokens,
        "load_seconds": load_sec,
        "first": first,
        "second": second,
        "speedup": round(speedup, 3) if speedup else None,
        "verdict": "PASS" if speedup and speedup >= 0.9 else "INCONCLUSIVE",
    }

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))

    del llm
    return 0


if __name__ == "__main__":
    sys.exit(main())
