"""Run a minimal vLLM smoke test with Qwen3-0.6B."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a short Qwen3-0.6B generation through vLLM."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--prompt",
        default="用一句话解释KV Cache是什么。",
        help="Prompt used for the smoke test.",
    )
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Run vLLM in eager mode, avoiding torch.compile and CUDA graph capture.",
    )
    parser.add_argument(
        "--disable-async-scheduling",
        action="store_true",
        help="Disable vLLM asynchronous scheduling for conservative smoke tests.",
    )
    parser.add_argument(
        "--disable-wsl-uva-workaround",
        action="store_true",
        help=(
            "Disable the WSL-specific vLLM workaround. vLLM 0.23.0 otherwise "
            "rejects UVA on WSL even when PyTorch pinned memory works."
        ),
    )
    return parser.parse_args()


def is_wsl() -> bool:
    return "microsoft" in " ".join(platform.uname()).lower()


def apply_wsl_uva_workaround() -> bool:
    if not is_wsl():
        return False

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    # vLLM 0.23.0 uses UVA-backed staging buffers in the V1 GPU runner.
    # Its platform guard disables UVA whenever WSL is detected, but this
    # project environment has verified that PyTorch pinned memory allocation
    # succeeds. Keep the workaround local to this smoke-test process.
    import vllm.platforms.interface as vllm_platform_interface
    import vllm.utils.platform_utils as platform_utils

    vllm_platform_interface.in_wsl = lambda: False
    platform_utils.is_pin_memory_available.cache_clear()
    platform_utils.is_uva_available.cache_clear()
    return True


def main() -> None:
    args = parse_args()
    workaround_applied = (
        False if args.disable_wsl_uva_workaround else apply_wsl_uva_workaround()
    )

    from vllm import LLM, SamplingParams

    llm_kwargs = {}
    if args.disable_async_scheduling:
        llm_kwargs["async_scheduling"] = False

    started_at = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=args.enforce_eager,
        **llm_kwargs,
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    generated_at = time.perf_counter()
    outputs = llm.generate([args.prompt], sampling_params)
    finished_at = time.perf_counter()

    text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    summary = {
        "model": args.model,
        "prompt": args.prompt,
        "output": text.strip(),
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "wsl_uva_workaround": workaround_applied,
        "enforce_eager": args.enforce_eager,
        "async_scheduling": False if args.disable_async_scheduling else "auto",
        "load_seconds": round(generated_at - started_at, 3),
        "generate_seconds": round(finished_at - generated_at, 3),
        "total_seconds": round(finished_at - started_at, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
