"""Run a minimal vLLM + LMCache CPU/file offload smoke test."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.runtime.qwen_vllm_apc_smoke import (
    build_prompt_token_ids,
    common_prefix_len,
)
from src.runtime.qwen_vllm_smoke import apply_wsl_uva_workaround


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run two shared-prefix Qwen3-0.6B prompts through LMCache."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--lmcache-config", default="configs/lmcache_cpu.yaml")
    parser.add_argument(
        "--local-disk-path",
        default=None,
        help=(
            "Override lmcache.local_disk. When omitted for a disk config, "
            "a unique path under tmp/lmcache-file-offload/ is used."
        ),
    )
    parser.add_argument("--shared-prefix-tokens", type=int, default=768)
    parser.add_argument("--max-model-len", type=int, default=1280)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--between-requests-sleep",
        type=float,
        default=0.0,
        help="Seconds to wait between the first store request and second lookup.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-async-scheduling", action="store_true")
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument("--enable-log-stats", action="store_true")
    parser.add_argument(
        "--force-log-stats-now",
        action="store_true",
        help=(
            "Call llm.llm_engine.do_log_stats() before printing the JSON summary. "
            "This may hang with LMCacheConnectorV1 on WSL2."
        ),
    )
    parser.add_argument(
        "--force-process-exit",
        action="store_true",
        help="Exit the smoke-test process immediately after flushing the JSON summary.",
    )
    parser.add_argument(
        "--use-native-connector",
        action="store_true",
        help="Use vLLM's bundled LMCacheConnectorV1 adapter instead of LMCache latest.",
    )
    parser.add_argument("--disable-wsl-uva-workaround", action="store_true")
    parser.add_argument(
        "--allow-remote-tokenizer",
        action="store_true",
        help="Allow Hugging Face tokenizer lookup outside the local cache.",
    )
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return repo_root() / candidate


def load_lmcache_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fin:
        return yaml.safe_load(fin) or {}


def default_disk_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return repo_root() / "tmp" / "lmcache-file-offload" / f"run-{stamp}"


def build_kv_transfer_config(
    lmcache_yaml: dict[str, Any],
    local_disk_path: str | None,
    use_native_connector: bool,
) -> tuple[dict[str, Any], str | None]:
    extra_config: dict[str, Any] = {
        "discard_partial_chunks": False,
    }
    if use_native_connector:
        extra_config["use_native"] = True
    effective_disk_path = None

    if local_disk_path is not None:
        effective_disk = resolve_repo_path(local_disk_path)
        effective_disk_path = str(effective_disk)
        extra_config["lmcache.local_disk"] = effective_disk_path
    elif lmcache_yaml.get("local_disk"):
        effective_disk = default_disk_path()
        effective_disk_path = str(effective_disk)
        extra_config["lmcache.local_disk"] = effective_disk_path

    if effective_disk_path is not None:
        Path(effective_disk_path).mkdir(parents=True, exist_ok=True)

    return (
        {
            "kv_connector": "LMCacheConnectorV1",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra_config,
        },
        effective_disk_path,
    )


def timed_generate(llm: Any, prompt_token_ids: list[int], sampling_params: Any) -> dict:
    started_at = time.perf_counter()
    outputs = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling_params,
        use_tqdm=False,
    )
    finished_at = time.perf_counter()

    request_output = outputs[0] if outputs else None
    output = (
        request_output.outputs[0]
        if request_output is not None and request_output.outputs
        else None
    )
    return {
        "seconds": round(finished_at - started_at, 3),
        "output": output.text.strip() if output else "",
        "generated_tokens": len(output.token_ids) if output else 0,
        "num_cached_tokens": (
            request_output.num_cached_tokens if request_output is not None else None
        ),
    }


def sample_disk_cache_files(local_disk_path: str | None) -> dict[str, Any] | None:
    if local_disk_path is None:
        return None

    root = Path(local_disk_path)
    if not root.exists():
        return {"path": str(root), "pt_files": 0, "sample": []}

    files = sorted(root.rglob("*.pt"))
    return {
        "path": str(root),
        "pt_files": len(files),
        "sample": [str(path.relative_to(root)) for path in files[:5]],
    }


def main() -> None:
    args = parse_args()
    config_path = resolve_repo_path(args.lmcache_config)
    lmcache_yaml = load_lmcache_yaml(config_path)
    kv_transfer_config, effective_disk_path = build_kv_transfer_config(
        lmcache_yaml,
        args.local_disk_path,
        args.use_native_connector,
    )

    workaround_applied = (
        False if args.disable_wsl_uva_workaround else apply_wsl_uva_workaround()
    )

    import os

    os.environ["LMCACHE_CONFIG_FILE"] = str(config_path)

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
        enable_prefix_caching=args.enable_prefix_caching,
        kv_transfer_config=kv_transfer_config,
        **llm_kwargs,
    )
    load_finished_at = time.perf_counter()

    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    print("Running first LMCache smoke request...", file=sys.stderr, flush=True)
    first = timed_generate(llm, first_prompt_ids, sampling_params)
    if args.between_requests_sleep > 0:
        print(
            f"Sleeping {args.between_requests_sleep:.3f}s before second request...",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(args.between_requests_sleep)
    print("Running second LMCache smoke request...", file=sys.stderr, flush=True)
    second = timed_generate(llm, second_prompt_ids, sampling_params)
    print("LMCache smoke requests finished.", file=sys.stderr, flush=True)
    if args.force_log_stats_now:
        llm.llm_engine.do_log_stats()

    first_seconds = first["seconds"]
    second_seconds = second["seconds"]
    speedup = first_seconds / second_seconds if second_seconds > 0 else None

    summary = {
        "model": args.model,
        "lmcache_config": str(config_path),
        "lmcache_yaml": lmcache_yaml,
        "kv_transfer_config": kv_transfer_config,
        "effective_local_disk_path": effective_disk_path,
        "disk_cache": sample_disk_cache_files(effective_disk_path),
        "prefix_caching_enabled": args.enable_prefix_caching,
        "use_native_connector": args.use_native_connector,
        "log_stats_enabled": args.enable_log_stats,
        "force_log_stats_now": args.force_log_stats_now,
        "force_process_exit": args.force_process_exit,
        "wsl_uva_workaround": workaround_applied,
        "enforce_eager": args.enforce_eager,
        "async_scheduling": False if args.disable_async_scheduling else "auto",
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "between_requests_sleep": args.between_requests_sleep,
        "first_prompt_tokens": len(first_prompt_ids),
        "second_prompt_tokens": len(second_prompt_ids),
        "shared_prefix_tokens": shared_tokens,
        "lmcache_chunk_size": lmcache_yaml.get("chunk_size"),
        "estimated_reusable_chunks": shared_tokens // int(lmcache_yaml["chunk_size"]),
        "load_seconds": round(load_finished_at - load_started_at, 3),
        "first_generate": first,
        "second_generate": second,
        "second_vs_first_speedup": round(speedup, 3) if speedup else None,
        "shared_prefix_preview": shared_prefix_preview[:160],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.force_process_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
