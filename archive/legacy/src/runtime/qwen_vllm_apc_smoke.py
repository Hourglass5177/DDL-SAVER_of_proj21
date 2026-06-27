"""Run a minimal vLLM Automatic Prefix Caching smoke test with Qwen3-0.6B."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run two shared-prefix Qwen3-0.6B prompts through vLLM APC."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--shared-prefix-tokens", type=int, default=384)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-async-scheduling", action="store_true")
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--enable-log-stats", action="store_true")
    parser.add_argument("--disable-wsl-uva-workaround", action="store_true")
    parser.add_argument(
        "--allow-remote-tokenizer",
        action="store_true",
        help="Allow Hugging Face tokenizer lookup outside the local cache.",
    )
    return parser.parse_args()


def common_prefix_len(left: list[int], right: list[int]) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def build_prompt_token_ids(
    tokenizer: Any,
    shared_prefix_tokens: int,
) -> tuple[list[int], list[int], str]:
    seed_text = (
        "This shared context describes KV cache reuse for large language model "
        "inference. The same document prefix is intentionally repeated so that "
        "vLLM can reuse cached key value blocks across related requests. "
    )
    repeated = seed_text
    while len(tokenizer.encode(repeated, add_special_tokens=False)) < shared_prefix_tokens:
        repeated += seed_text

    prefix_ids = tokenizer.encode(repeated, add_special_tokens=False)[:shared_prefix_tokens]
    suffix_a = tokenizer.encode(
        "\nQuestion A: summarize the purpose of this shared context in one sentence.",
        add_special_tokens=False,
    )
    suffix_b = tokenizer.encode(
        "\nQuestion B: explain why this shared context should benefit prefix caching.",
        add_special_tokens=False,
    )
    return prefix_ids + suffix_a, prefix_ids + suffix_b, tokenizer.decode(prefix_ids)


def timed_generate(llm: Any, prompt_token_ids: list[int], sampling_params: Any) -> dict:
    started_at = time.perf_counter()
    outputs = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling_params,
        use_tqdm=False,
    )
    finished_at = time.perf_counter()

    output = outputs[0].outputs[0] if outputs and outputs[0].outputs else None
    return {
        "seconds": round(finished_at - started_at, 3),
        "output": output.text.strip() if output else "",
        "generated_tokens": len(output.token_ids) if output else 0,
    }


def main() -> None:
    args = parse_args()
    workaround_applied = (
        False if args.disable_wsl_uva_workaround else apply_wsl_uva_workaround()
    )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=not args.allow_remote_tokenizer,
    )
    first_prompt_ids, second_prompt_ids, shared_prefix_preview = build_prompt_token_ids(
        tokenizer,
        args.shared_prefix_tokens,
    )
    shared_tokens = common_prefix_len(first_prompt_ids, second_prompt_ids)

    max_prompt_tokens = max(len(first_prompt_ids), len(second_prompt_ids))
    if max_prompt_tokens + args.max_tokens > args.max_model_len:
        raise ValueError(
            "max_model_len is too small: "
            f"prompt={max_prompt_tokens}, max_tokens={args.max_tokens}, "
            f"max_model_len={args.max_model_len}"
        )

    llm_kwargs = {}
    if args.disable_async_scheduling:
        llm_kwargs["async_scheduling"] = False
    if args.enable_log_stats:
        llm_kwargs["disable_log_stats"] = False

    load_started_at = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=not args.disable_prefix_caching,
        **llm_kwargs,
    )
    load_finished_at = time.perf_counter()

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    first = timed_generate(llm, first_prompt_ids, sampling_params)
    second = timed_generate(llm, second_prompt_ids, sampling_params)
    if args.enable_log_stats:
        llm.llm_engine.do_log_stats()

    first_seconds = first["seconds"]
    second_seconds = second["seconds"]
    speedup = first_seconds / second_seconds if second_seconds > 0 else None

    summary = {
        "model": args.model,
        "prefix_caching_enabled": not args.disable_prefix_caching,
        "log_stats_enabled": args.enable_log_stats,
        "wsl_uva_workaround": workaround_applied,
        "enforce_eager": args.enforce_eager,
        "async_scheduling": False if args.disable_async_scheduling else "auto",
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "first_prompt_tokens": len(first_prompt_ids),
        "second_prompt_tokens": len(second_prompt_ids),
        "shared_prefix_tokens": shared_tokens,
        "estimated_reusable_blocks_16tok": shared_tokens // 16,
        "load_seconds": round(load_finished_at - load_started_at, 3),
        "first_generate": first,
        "second_generate": second,
        "second_vs_first_speedup": round(speedup, 3) if speedup else None,
        "shared_prefix_preview": shared_prefix_preview[:160],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
