"""Single native runner for canonical DDL-SAVER workloads."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TextIO

from src.runtime.adaptive_metrics import (
    build_api_physical_prefix_reuse,
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
    resolve_canonical_request_id,
    select_physical_prefix_reuse,
)
from src.runtime.adaptive_trace import ExecutionSchedule, build_execution_schedule
from src.runtime.benchmark_arms import (
    BENCHMARK_ARMS,
    BenchmarkArm,
    arm_by_id,
    validate_benchmark_arm_registry,
    validate_bound_arm,
)
from src.runtime.native_diagnostics import (
    summarize_gpu_apc_hooks,
    summarize_request_performance,
)
from src.runtime.native_inputs import (
    NativeInputSnapshot,
    build_native_input_snapshot,
    read_native_input_files,
)
from src.runtime.native_profile import (
    NativeRunProfile,
    build_native_run_profile,
    validate_native_server_process_identity,
)
from src.runtime.registered_workload import regenerate_registered_workload
from src.runtime.system_metrics import SystemMetricsSampler


def git_identity() -> dict[str, Any]:
    return {
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip(),
        "dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=Path(__file__).resolve().parents[2],
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()
        ),
    }


def environment_summary() -> dict[str, Any]:
    packages = {}
    for name in ("vllm", "torch", "lmcache"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "unavailable"
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": packages,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else "unavailable",
    }


def _bind_formal_runtime_args(
    args: argparse.Namespace,
    *,
    arm: BenchmarkArm,
    profile: NativeRunProfile,
    ssd_root: Path,
) -> None:
    """Expose typed registry values to the vLLM command/probe helpers."""

    args.arm = arm.arm_id
    args.policy = arm.policy
    args.request_preemption_policy = arm.request_preemption_policy
    args.expert_roster = list(arm.expert_roster)
    args.prefix_closure_mode = arm.prefix_closure_mode
    args.gpu_blocks = profile.gpu_blocks
    args.cpu_bytes = profile.cpu_bytes
    args.ssd_bytes = profile.ssd_bytes
    args.block_size = profile.block_tokens
    args.max_model_len = profile.max_model_len
    args.max_concurrency = profile.max_concurrency
    args.gpu_memory_utilization = profile.gpu_memory_utilization
    args.resource_sample_interval_s = profile.resource_sample_interval_s
    args.request_timeout = profile.request_timeout_s
    args.served_model_name = profile.served_model_name
    args.model_route = [
        f"{route.route}={route.served_model_name}" for route in profile.model_routes
    ]
    args.store_admission_mode = profile.store_admission_mode
    args.ssd_last_copy_admission = profile.ssd_last_copy_admission
    args.promotion_destructive_threshold_blocks = (
        profile.promotion_destructive_threshold_blocks
    )
    args.active_kv_streaming = profile.active_kv_streaming
    args.active_kv_scratch_blocks = profile.active_kv_scratch_blocks
    args.allow_gpu_capacity_failure = profile.allow_gpu_capacity_failure
    args.regret2_hot_path_profiling = profile.regret2_hot_path_profiling
    args.ssd_root = ssd_root


def build_server_command(
    args: argparse.Namespace,
    *,
    metrics_dir: Path,
    run_id: str,
) -> list[str]:
    arm = arm_by_id(args.arm)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.model_path),
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_concurrency),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--block-size",
        str(args.block_size),
        "--enable-prompt-tokens-details",
        "--enable-request-id-headers",
    ]
    if arm.prefix_caching:
        command.append("--enable-prefix-caching")
    else:
        command.append("--no-enable-prefix-caching")
    if args.gpu_blocks is not None:
        command.extend(["--num-gpu-blocks-override", str(args.gpu_blocks)])
    if arm.backend == "lmcache":
        command.extend(
            [
                "--kv-transfer-config",
                json.dumps(
                    {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"},
                    separators=(",", ":"),
                ),
            ]
        )
        return command
    if arm.backend != "saver":
        return command

    extra_config = {
        "spec_name": "SAVEROffloadingSpec",
        "spec_module_path": "src.integration.vllm.offloading.spec",
        "cpu_bytes_to_use": int(args.cpu_bytes),
        "ssd_bytes_to_use": int(args.ssd_bytes),
        "ssd_root": str(args.ssd_root),
        "ssd_persistence_mode": "run",
        "ssd_backing_mode": "deferred",
        "ssd_last_copy_admission": bool(args.ssd_last_copy_admission),
        "promotion_destructive_threshold_blocks": int(
            args.promotion_destructive_threshold_blocks
        ),
        "store_admission_mode": args.store_admission_mode,
        "policy_mode": args.policy,
        "request_preemption_policy": args.request_preemption_policy,
        "prefix_closure_mode": str(args.prefix_closure_mode),
        "regret2_hot_path_profiling": bool(args.regret2_hot_path_profiling),
        "metrics_dir": str(metrics_dir),
        "metrics_run_id": run_id,
        "block_size": args.block_size,
        "active_kv_streaming": bool(args.active_kv_streaming),
        "active_kv_scratch_blocks": int(args.active_kv_scratch_blocks),
    }
    transfer_config = {
        "kv_connector": "SAVEROffloadingConnector",
        "kv_connector_module_path": "src.integration.vllm.offloading.connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_config,
    }
    command.extend(
        ["--kv-transfer-config", json.dumps(transfer_config, separators=(",", ":"))]
    )
    return command


def validate_native_geometry(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
) -> None:
    active_kv_streaming = bool(getattr(args, "active_kv_streaming", False))
    active_kv_scratch_blocks = int(getattr(args, "active_kv_scratch_blocks", 0))
    if active_kv_streaming and active_kv_scratch_blocks != 64:
        raise ValueError("active-KV streaming requires exactly 64 scratch blocks")
    if not active_kv_streaming and active_kv_scratch_blocks != 0:
        raise ValueError("active-KV scratch blocks require active streaming")
    required_tokens = max(
        int(request["prompt_tokens"]) + int(request["output_tokens"])
        for request in requests
    )
    if args.max_model_len < required_tokens:
        raise ValueError(
            f"max model length {args.max_model_len} is below workload request "
            f"length {required_tokens}"
        )
    if (
        args.gpu_blocks is not None
        and not active_kv_streaming
        and not getattr(args, "allow_gpu_capacity_failure", False)
        and required_tokens > args.gpu_blocks * args.block_size
    ):
        raise ValueError(
            f"workload request length {required_tokens} exceeds the "
            f"{args.gpu_blocks * args.block_size}-token GPU cache geometry"
        )


def _wait_for_server(
    proc: subprocess.Popen,
    host: str,
    port: int,
    timeout: float,
    *,
    live_progress: bool = False,
) -> None:
    started = time.monotonic()
    deadline = time.monotonic() + timeout
    next_update = started + 10.0
    url = f"http://{host}:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        if live_progress and time.monotonic() >= next_update:
            elapsed = int(time.monotonic() - started)
            print(
                f"[SAVER progress] 模型仍在加载：已等待 {elapsed} 秒",
                flush=True,
            )
            next_update += 10.0
        time.sleep(0.5)
    raise TimeoutError("vLLM startup timed out")


def _ensure_server_port_free(host: str, port: int) -> None:
    """Reject an already-listening endpoint instead of reusing a stale server."""
    try:
        with socket.create_connection((host, port), timeout=0.25):
            pass
    except OSError:
        return
    raise RuntimeError(
        f"native runner port {host}:{port} is already in use; "
        "refusing to reuse an unowned server"
    )


def read_backend_metrics(host: str, port: int) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=5) as response:
        lines = response.read().decode("utf-8").splitlines()
    values: dict[str, float] = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        name, value = line.split(None, 1)
        name = name.split("{", 1)[0].replace(":", "_")
        try:
            values[name] = values.get(name, 0.0) + float(value)
        except ValueError:
            continue

    def total(suffixes: tuple[str, ...]) -> float | None:
        matches = [value for name, value in values.items() if name.endswith(suffixes)]
        return sum(matches) if matches else None

    local_hits = total(("vllm_prefix_cache_hits_total", "vllm_prefix_cache_hits"))
    local_queries = total(("vllm_prefix_cache_queries_total", "vllm_prefix_cache_queries"))
    external_hits = total(
        ("vllm_external_prefix_cache_hits_total", "vllm_external_prefix_cache_hits")
    )
    external_queries = total(
        ("vllm_external_prefix_cache_queries_total", "vllm_external_prefix_cache_queries")
    )
    hit_tokens = total(("lmcache_num_hit_tokens_total", "lmcache_num_hit_tokens"))
    requested_tokens = total(("num_requested_tokens_total", "num_requested_tokens"))
    retrieve_sum = total(("time_to_retrieve_seconds_sum", "time_to_retrieve_sum"))
    retrieve_count = total(("time_to_retrieve_seconds_count", "time_to_retrieve_count"))
    return {
        "available": True,
        "vllm_local_prefix_hits": local_hits,
        "vllm_local_prefix_queries": local_queries,
        "vllm_external_prefix_hits": external_hits,
        "vllm_external_prefix_queries": external_queries,
        "hit_tokens": hit_tokens,
        "requested_tokens": requested_tokens,
        "external_hit_rate": (
            hit_tokens / requested_tokens if requested_tokens else None
        ),
        "retrieve_count": retrieve_count,
        "mean_retrieve_latency_us": (
            retrieve_sum * 1_000_000.0 / retrieve_count
            if retrieve_sum is not None and retrieve_count
            else None
        ),
    }


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


async def _completion(
    session: Any,
    *,
    url: str,
    model: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    first_token_at = None
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = ""
    body = {
        "model": model,
        "prompt": request["prompt_token_ids"],
        "max_tokens": int(request["output_tokens"]),
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 0,
        "ignore_eos": True,
        # Canonical materialization and execution-time identity both tokenize
        # without implicit BOS/EOS tokens.  Pin the OpenAI API behavior instead
        # of relying on vLLM's default.
        "add_special_tokens": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if request.get("cache_salt"):
        body["cache_salt"] = str(request["cache_salt"])
    if request.get("kv_transfer_params"):
        body["kv_transfer_params"] = dict(request["kv_transfer_params"])
    try:
        async with session.post(
            url,
            json=body,
            headers={"X-Request-Id": str(request["request_id"])},
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"HTTP {response.status}: {(await response.text())[:300]}"
                )
            buffer = ""
            async for chunk in response.content.iter_any():
                buffer += chunk.decode("utf-8")
                buffer = buffer.replace("\r\n", "\n")
                while "\n\n" in buffer:
                    event, buffer = buffer.split("\n\n", 1)
                    for line in event.splitlines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload or payload == "[DONE]":
                            continue
                        message = json.loads(payload)
                        if isinstance(message.get("usage"), dict):
                            usage = message["usage"]
                        choices = message.get("choices") or []
                        if choices:
                            choice = choices[0]
                            finish_reason = str(
                                choice.get("finish_reason") or finish_reason
                            )
                            text = str(choice.get("text") or "")
                            if text:
                                if first_token_at is None:
                                    first_token_at = time.monotonic()
                                text_parts.append(text)
        finished = time.monotonic()
        details = usage.get("prompt_tokens_details") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(usage.get("completion_tokens", 0) or 0)
        error = ""
        if prompt_tokens != int(request["prompt_tokens"]):
            error = "prompt_token_count_mismatch"
        elif output_tokens != int(request["output_tokens"]):
            error = "output_token_count_mismatch"
        elif first_token_at is None or finish_reason not in {"stop", "length"}:
            error = "incomplete_stream"
        elif (
            "prompt_tokens_details" not in usage
            or not isinstance(usage.get("prompt_tokens_details"), dict)
            or isinstance(details.get("cached_tokens"), bool)
            or not isinstance(details.get("cached_tokens"), int)
        ):
            error = "cached_tokens_detail_missing"
        return {
            "request_id": str(request["request_id"]),
            "success": not error,
            "error": error,
            "text": "".join(text_parts),
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": int(details.get("cached_tokens", 0) or 0),
            "ttft_s": 0.0 if first_token_at is None else first_token_at - started,
            "e2e_s": finished - started,
            "started": started,
            "finished": finished,
        }
    # A single malformed/failed HTTP completion is a measured failed request;
    # it must not cancel the remaining concurrent workload.
    except Exception as exc:  # noqa: BLE001
        return {
            "request_id": str(request["request_id"]),
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "text": "",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "ttft_s": 0.0,
            "e2e_s": time.monotonic() - started,
            "started": started,
            "finished": time.monotonic(),
        }


async def replay(
    args: argparse.Namespace,
    schedule: ExecutionSchedule,
) -> list[dict[str, Any]]:
    import aiohttp

    requests = [dict(row) for row in schedule.rows]
    started = time.monotonic()
    results: list[dict[str, Any] | None] = [None] * len(requests)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    offset_by_id = {
        str(request["request_id"]): index for index, request in enumerate(requests)
    }
    terminal = {str(request["request_id"]): asyncio.Event() for request in requests}
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def dispatch(index: int) -> None:
            scheduled = schedule.requests[index]
            deadline = started + scheduled.global_arrival_offset_ms / 1000.0
            await asyncio.sleep(max(0.0, deadline - time.monotonic()))
            request = requests[index]
            request_id = str(request["request_id"])
            dependency_id = str(
                request.get("depends_on_request_id")
                or request.get("parent_request_id")
                or ""
            )
            dependency_started = time.monotonic()
            if dependency_id:
                await terminal[dependency_id].wait()
            dependency_wait_s = time.monotonic() - dependency_started
            queued = time.monotonic()
            dependency = results[offset_by_id[dependency_id]] if dependency_id else None
            route = str(request.get("model_route") or "")
            model = _model_for_request(args, request)
            if dependency is not None and not dependency.get("success"):
                dispatched = time.monotonic()
                result = {
                    "request_id": request_id,
                    "success": False,
                    "error": "dependency_failed",
                    "text": "",
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "ttft_s": 0.0,
                    "e2e_s": 0.0,
                    "started": dispatched,
                    "finished": dispatched,
                }
            elif route and model is None:
                dispatched = time.monotonic()
                result = {
                    "request_id": request_id,
                    "success": False,
                    "error": "model_route_unmapped",
                    "text": "",
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "ttft_s": 0.0,
                    "e2e_s": 0.0,
                    "started": dispatched,
                    "finished": dispatched,
                }
            else:
                dispatched = time.monotonic()
                result = await _completion(
                    session,
                    url=f"http://{args.host}:{args.port}/v1/completions",
                    model=str(model),
                    request=request,
                )
            queue_s = max(0.0, dispatched - queued)
            dispatch_lag_s = max(0.0, dispatched - deadline)
            result["scheduled_offset_s"] = deadline - started
            result["dispatch_offset_s"] = dispatched - started
            result["dispatch_lag_ms"] = dispatch_lag_s * 1000.0
            result["client_queue_s"] = queue_s
            result["dependency_request_id"] = dependency_id or None
            result["dependency_wait_s"] = dependency_wait_s
            result["slo_ttft_s"] = float(result["ttft_s"]) + dispatch_lag_s
            result["slo_e2e_s"] = float(result["e2e_s"]) + dispatch_lag_s
            result["phase"] = str(request["phase"])
            result["window_id"] = scheduled.window_id
            result["window_role"] = scheduled.window_role
            result["score"] = scheduled.score
            results[index] = result
            terminal[request_id].set()

        for window_index, window in enumerate(schedule.windows):
            indices = range(window.request_start_index, window.request_end_index)
            await asyncio.gather(*(dispatch(index) for index in indices))
            for index in indices:
                assert results[index] is not None
                results[index]["window_index"] = window_index
            if args.live_progress:
                completed = window.request_end_index
                total = len(requests)
                width = 24
                filled = min(width, width * completed // total)
                bar = "█" * filled + "░" * (width - filled)
                print(
                    f"[SAVER progress] 请求回放 [{bar}] "
                    f"{completed}/{total} ({completed * 100 // total}%)",
                    flush=True,
                )
    return [result for result in results if result is not None]


def _model_for_request(args: argparse.Namespace, request: dict[str, Any]) -> str | None:
    route = str(request.get("model_route") or "")
    route_map = dict(value.split("=", 1) for value in getattr(args, "model_route", ()))
    if route in route_map:
        return route_map[route]
    if route in {"", "model-a"}:
        return args.served_model_name
    return None


def _materialize_prompt_token_ids(
    requests: list[dict[str, Any]], tokenizer: Any
) -> None:
    for request in requests:
        if "prompt_token_ids" not in request:
            request["prompt_token_ids"] = list(
                tokenizer.encode(
                    str(request["prompt"]),
                    add_special_tokens=False,
                )
            )
        else:
            request["prompt_token_ids"] = list(request["prompt_token_ids"])


def _request_prompt_token_ids(request: dict[str, Any]) -> list[int]:
    return list(request["prompt_token_ids"])


def _request_with_prompt_token_ids(
    request: dict[str, Any],
    prompt_token_ids: list[int],
    **fields: Any,
) -> dict[str, Any]:
    result = dict(request)
    materialized = list(prompt_token_ids)
    result.update(
        {
            "prompt": materialized,
            "prompt_token_ids": materialized,
            "prompt_tokens": len(materialized),
            **fields,
        }
    )
    return result


async def run_output_probe(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
    measured_results: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare the manifest target with its fixed-boundary GPU reference."""
    probe = manifest.get("output_probe")
    if not isinstance(probe, dict) or probe.get("required") is not True:
        return None
    by_id = {str(row["request_id"]): row for row in measured_results}
    target_id = str(probe.get("target_request_id") or "")
    target_cached_tokens = probe.get("target_cached_tokens")
    target_cached_blocks = probe.get("target_cached_blocks")
    probe_contract = {
        "target_request_id": target_id or None,
        "target_cached_tokens": target_cached_tokens,
        "target_cached_blocks": target_cached_blocks,
    }
    target = next(
        (request for request in requests if str(request["request_id"]) == target_id),
        None,
    )
    if target is None:
        return {**probe_contract, "error": "probe_target_missing"}
    block_tokens = int(target.get("block_tokens") or manifest["block_tokens"])
    if not (
        isinstance(target_cached_tokens, int)
        and not isinstance(target_cached_tokens, bool)
        and target_cached_tokens > 0
        and isinstance(target_cached_blocks, int)
        and not isinstance(target_cached_blocks, bool)
        and target_cached_blocks > 0
        and target_cached_tokens == target_cached_blocks * block_tokens
        and int(target.get("eligible_reuse_tokens") or 0) == target_cached_tokens
    ):
        return {**probe_contract, "error": "probe_manifest_boundary_invalid"}
    measured_target = by_id.get(target_id)
    if (
        not isinstance(measured_target, dict)
        or measured_target.get("success") is not True
    ):
        return {
            **probe_contract,
            "error": "measured_probe_target_failed",
        }
    model = _model_for_request(args, target)
    if model is None:
        return {**probe_contract, "error": "model_route_unmapped"}
    prompt_token_ids = _request_prompt_token_ids(target)

    measured_cached_tokens = measured_target.get("cached_tokens")
    if (
        not isinstance(measured_cached_tokens, int)
        or isinstance(measured_cached_tokens, bool)
        or measured_cached_tokens < 0
        or measured_cached_tokens > len(prompt_token_ids)
        or measured_cached_tokens % block_tokens
    ):
        return {**probe_contract, "error": "measured_probe_boundary_invalid"}
    prime_token_ids = prompt_token_ids[:measured_cached_tokens]

    import aiohttp

    salt = f"saver-output-reference:{manifest.get('point_id', 'point')}:{target_id}"
    reference = _request_with_prompt_token_ids(
        target,
        prompt_token_ids,
        request_id=f"probe-reference-{target_id}",
        cache_salt=salt,
    )
    probe_requests = []
    if prime_token_ids:
        probe_requests.append(
            _request_with_prompt_token_ids(
                target,
                prime_token_ids,
                request_id=f"probe-prime-{target_id}",
                output_tokens=1,
                cache_salt=salt,
            )
        )
    probe_requests.append(reference)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    rows = []
    try:
        reset_succeeded = _reset_gpu_prefix_cache(args)
    except OSError as exc:
        return {
            **probe_contract,
            "comparison_mode": ("measured_target_vs_same_boundary_gpu_reference"),
            "error": "gpu_prefix_cache_reset_failed",
            "reset_error": f"{type(exc).__name__}: {exc}",
        }
    if reset_succeeded is not True:
        return {
            **probe_contract,
            "comparison_mode": ("measured_target_vs_same_boundary_gpu_reference"),
            "error": "gpu_prefix_cache_reset_failed",
            "reset_error": "reset_prefix_cache returned false",
        }
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for item in probe_requests:
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=item,
            )
            rows.append(row)
            if not row["success"]:
                break
    return {
        **probe_contract,
        "expected_source": probe.get("expected_source"),
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "reference_boundary_tokens": measured_cached_tokens,
        "measured_target_boundary_matches": (
            measured_target.get("cached_tokens") == target_cached_tokens
        ),
        "measured_target": {
            key: measured_target.get(key)
            for key in (
                "request_id",
                "success",
                "error",
                "text",
                "prompt_tokens",
                "output_tokens",
                "cached_tokens",
            )
        },
        "reference_rows": rows,
    }


def _reset_gpu_prefix_cache(
    args: argparse.Namespace,
    *,
    reset_external: bool = False,
) -> bool:
    return _reset_prefix_cache(args, reset_external=reset_external)


def _reset_prefix_cache(
    args: argparse.Namespace,
    *,
    reset_external: bool,
) -> bool:
    suffix = "?reset_external=true" if reset_external else ""
    request = urllib.request.Request(
        f"http://{args.host}:{args.port}/reset_prefix_cache{suffix}",
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
        payload = response.read()
    if not payload:
        return True
    try:
        result = json.loads(payload)
    except (TypeError, ValueError):
        return False
    if isinstance(result, bool):
        return result
    if isinstance(result, dict):
        for key in ("success", "status"):
            if isinstance(result.get(key), bool):
                return result[key]
    return False


async def wait_for_native_request_quiescence(
    proc: subprocess.Popen,
    metrics_dir: Path,
    run_id: str,
    request_id: str,
    aggregate: Callable[..., dict[str, Any]],
    *,
    expected_worker_world_size: int,
    started_ns: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Wait for one probe terminal and a newer zero-work barrier."""
    deadline = time.monotonic() + timeout_s
    canonical_ids = {str(request_id)}
    while True:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited before the probe quiescence barrier")
        summary = aggregate(
            metrics_dir,
            run_id,
            expected_worker_world_size=expected_worker_world_size,
        )
        terminal = summary.get("native_request_terminals", {})
        terminal_ids = terminal.get("request_ids", []) if isinstance(terminal, dict) else []
        request_seen = any(
            resolve_canonical_request_id(str(raw_id), canonical_ids) == request_id
            for raw_id in terminal_ids
        )
        quiescence = summary.get("native_run_quiescence", {})
        quiescence_timestamp = (
            quiescence.get("last_timestamp_ns")
            if isinstance(quiescence, dict)
            else None
        )
        terminal_timestamp = (
            terminal.get("last_timestamp_ns")
            if isinstance(terminal, dict)
            else None
        )
        if (
            request_seen
            and isinstance(quiescence, dict)
            and quiescence.get("valid") is True
            and isinstance(quiescence_timestamp, int)
            and quiescence_timestamp >= started_ns
            and (
                not isinstance(terminal_timestamp, int)
                or quiescence_timestamp >= terminal_timestamp
            )
        ):
            return summary
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "probe native quiescence barrier timed out: "
                f"request_id={request_id!r}, request_seen={request_seen}"
            )
        await asyncio.sleep(0.05)


async def run_output_isolation(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
    probe_run: dict[str, Any] | None,
    *,
    wait_for_quiescence: Callable[[str, int], Any],
) -> dict[str, Any] | None:
    """Replay the fixed manifest boundary against external and GPU-only roots."""
    if not isinstance(probe_run, dict):
        return None
    measured = probe_run.get("measured_target", {})
    target_id = str(probe_run.get("target_request_id") or "")
    request_by_id = {str(request["request_id"]): request for request in requests}
    target = request_by_id.get(target_id)
    if target is None:
        return None
    model = _model_for_request(args, target)
    if model is None:
        return None

    import aiohttp

    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    expected_source = probe_run.get("expected_source")
    target_token_ids = _request_prompt_token_ids(target)
    target_cached_tokens = probe_run.get("target_cached_tokens")
    target_cached_blocks = probe_run.get("target_cached_blocks")
    block_tokens = int(target.get("block_tokens") or args.block_size)
    if not (
        isinstance(target_cached_tokens, int)
        and not isinstance(target_cached_tokens, bool)
        and target_cached_tokens > 0
        and isinstance(target_cached_blocks, int)
        and not isinstance(target_cached_blocks, bool)
        and target_cached_blocks > 0
        and target_cached_tokens == target_cached_blocks * block_tokens
    ):
        return {
            "comparison_mode": "cold_root_external_vs_same_boundary_gpu_reference",
            "target_request_id": target_id,
            "error": "probe_boundary_contract_missing",
        }
    expected_cached_blocks = target_cached_blocks
    target_cache_boundary = target_cached_tokens
    root_id = target_id
    salt_root = f"saver-output-isolation:{target_id}:{root_id}"
    external_salt = f"{salt_root}:external"
    reference_salt = f"{salt_root}:reference"
    filler_block_limit = min(
        64,
        (int(args.max_model_len) - 1) // int(args.block_size),
    )
    prime_block_counts = []
    remaining_prime_blocks = expected_cached_blocks
    while remaining_prime_blocks:
        prime_blocks = min(64, remaining_prime_blocks)
        prime_block_counts.append(prime_blocks)
        remaining_prime_blocks -= prime_blocks
    prime_prompt_tokens = []
    accumulated_prime_blocks = 0
    for prime_blocks in prime_block_counts:
        accumulated_prime_blocks += prime_blocks
        prime_prompt_tokens.append(accumulated_prime_blocks * block_tokens)

    filler_block_counts = []
    remaining_filler_blocks = int(args.gpu_blocks)
    while remaining_filler_blocks:
        filler_blocks = min(filler_block_limit, remaining_filler_blocks)
        filler_block_counts.append(filler_blocks)
        remaining_filler_blocks -= filler_blocks
    filler_prompt_tokens = [
        filler_blocks * int(args.block_size)
        for filler_blocks in filler_block_counts
    ]
    fillers = []
    filler_token_offset = 0
    for index, prompt_tokens in enumerate(filler_prompt_tokens):
        filler_token_ids = [
            target_token_ids[
                (filler_token_offset + token_offset) % len(target_token_ids)
            ]
            for token_offset in range(prompt_tokens)
        ]
        filler_token_offset += prompt_tokens
        filler = _request_with_prompt_token_ids(
            target,
            filler_token_ids,
            request_id=f"probe-filler-{index}-{target_id}-{root_id}",
            output_tokens=1,
            cache_salt=f"{salt_root}:filler:{index}",
            kv_transfer_params={"max_offload_tokens": 0},
        )
        fillers.append(filler)

    external_prime_steps = []
    reference_prime_steps = []
    for index, prompt_tokens in enumerate(prime_prompt_tokens):
        external_prime = _request_with_prompt_token_ids(
            target,
            target_token_ids[:prompt_tokens],
            request_id=f"probe-external-prime-{index}-{target_id}-{root_id}",
            output_tokens=1,
            cache_salt=external_salt,
        )
        external_prime_steps.append(external_prime)
        reference_prime = _request_with_prompt_token_ids(
            target,
            target_token_ids[:prompt_tokens],
            request_id=f"probe-reference-prime-{index}-{target_id}-{root_id}",
            output_tokens=1,
            cache_salt=reference_salt,
        )
        reference_prime_steps.append(reference_prime)
    external = _request_with_prompt_token_ids(
        target,
        target_token_ids,
        request_id=f"probe-external-{target_id}-{root_id}",
        cache_salt=external_salt,
    )
    gpu_reference = _request_with_prompt_token_ids(
        target,
        target_token_ids,
        request_id=f"probe-gpu-reference-{target_id}-{root_id}",
        cache_salt=reference_salt,
    )
    external_reuse: dict[str, Any] = {}
    if len(prime_block_counts) > 1:
        external_reuse = _request_with_prompt_token_ids(
            target,
            target_token_ids[:target_cache_boundary],
            request_id=f"probe-external-reuse-{target_id}-{root_id}",
            output_tokens=1,
            cache_salt=external_salt,
        )

    rows: dict[str, Any] = {}

    def result(error: str | None = None) -> dict[str, Any]:
        isolation = {
            "comparison_mode": "cold_root_external_vs_same_boundary_gpu_reference",
            "target_request_id": target_id,
            "root_request_id": root_id,
            "expected_source": expected_source,
            "target_cached_tokens": target_cached_tokens,
            "target_cached_blocks": target_cached_blocks,
            "block_tokens": block_tokens,
            "measured_target_boundary_matches": (
                measured.get("cached_tokens") == target_cached_tokens
            ),
            "external_reset": True,
            "prime_block_counts": prime_block_counts,
            "prime_prompt_tokens": prime_prompt_tokens,
            "filler_block_counts": filler_block_counts,
            "filler_prompt_tokens": filler_prompt_tokens,
            "measured_target": dict(measured),
            "external_prime_steps": rows.get("external_prime_steps", []),
            "external_reuse": rows.get("external_reuse", {}),
            "fillers": rows.get("fillers", []),
            "external_row": rows.get("external", {}),
            "reference_prime_steps": rows.get("reference_prime_steps", []),
            "gpu_reference": rows.get("gpu_reference", {}),
        }
        if error is not None:
            isolation["error"] = error
        return isolation

    isolation_requests = (
        *external_prime_steps,
        *(item for item in (external_reuse,) if item),
        *fillers,
        external,
        *reference_prime_steps,
        gpu_reference,
    )
    if any(
        int(item["prompt_tokens"]) + int(item["output_tokens"])
        > int(args.max_model_len)
        for item in isolation_requests
    ):
        return result("output_isolation_request_exceeds_max_model_len")

    try:
        reset_succeeded = _reset_gpu_prefix_cache(args, reset_external=True)
    except OSError as exc:
        return result(
            f"external_cache_reset_failed: {type(exc).__name__}: {exc}"
        )
    if reset_succeeded is not True:
        return result("external_cache_reset_failed")

    async with aiohttp.ClientSession(timeout=timeout) as session:
        rows["external_prime_steps"] = []
        for prime_step in external_prime_steps:
            started_ns = time.time_ns()
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=prime_step,
            )
            rows["external_prime_steps"].append(row)
            if not row["success"]:
                return result("external_isolation_request_failed")
            try:
                await wait_for_quiescence(row["request_id"], started_ns)
            except Exception as exc:  # noqa: BLE001
                return result(
                    "external_isolation_quiescence_failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        if external_reuse:
            try:
                reset_succeeded = _reset_gpu_prefix_cache(args)
            except OSError as exc:
                return result(
                    f"gpu_prefix_cache_reset_failed: {type(exc).__name__}: {exc}"
                )
            if reset_succeeded is not True:
                return result("gpu_prefix_cache_reset_failed")
            started_ns = time.time_ns()
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=external_reuse,
            )
            rows["external_reuse"] = row
            if not row["success"]:
                return result("external_isolation_request_failed")
            try:
                await wait_for_quiescence(row["request_id"], started_ns)
            except Exception as exc:  # noqa: BLE001
                return result(
                    "external_isolation_quiescence_failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        rows["fillers"] = []
        for filler in fillers:
            started_ns = time.time_ns()
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=filler,
            )
            rows["fillers"].append(row)
            if not row["success"]:
                return result("external_isolation_request_failed")
            try:
                await wait_for_quiescence(row["request_id"], started_ns)
            except Exception as exc:  # noqa: BLE001
                return result(
                    "external_isolation_quiescence_failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        started_ns = time.time_ns()
        row = await _completion(
            session,
            url=f"http://{args.host}:{args.port}/v1/completions",
            model=model,
            request=external,
        )
        rows["external"] = row
        if not row["success"]:
            return result("external_isolation_request_failed")
        try:
            await wait_for_quiescence(row["request_id"], started_ns)
        except Exception as exc:  # noqa: BLE001
            return result(
                "external_isolation_quiescence_failed: "
                f"{type(exc).__name__}: {exc}"
            )

        try:
            reset_succeeded = _reset_gpu_prefix_cache(args)
        except OSError as exc:
            return result(f"gpu_prefix_cache_reset_failed: {type(exc).__name__}: {exc}")
        if reset_succeeded is not True:
            return result("gpu_prefix_cache_reset_failed")

        rows["reference_prime_steps"] = []
        for reference_prime in reference_prime_steps:
            started_ns = time.time_ns()
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=reference_prime,
            )
            rows["reference_prime_steps"].append(row)
            if not row["success"]:
                return result("gpu_reference_request_failed")
            try:
                await wait_for_quiescence(row["request_id"], started_ns)
            except Exception as exc:  # noqa: BLE001
                return result(
                    "gpu_reference_quiescence_failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        started_ns = time.time_ns()
        row = await _completion(
            session,
            url=f"http://{args.host}:{args.port}/v1/completions",
            model=model,
            request=gpu_reference,
        )
        rows["gpu_reference"] = row
        if not row["success"]:
            return result("gpu_reference_request_failed")
        try:
            await wait_for_quiescence(row["request_id"], started_ns)
        except Exception as exc:  # noqa: BLE001
            return result(
                "gpu_reference_quiescence_failed: "
                f"{type(exc).__name__}: {exc}"
            )
    return result()


def qualify_output_isolation(
    isolation: dict[str, Any] | None,
    saver_metrics: dict[str, Any],
) -> dict[str, Any] | None:
    """Qualify only the independent external recovery comparison."""
    if isolation is None:
        return None
    external_prime_steps = isolation.get("external_prime_steps", [])
    external_reuse = isolation.get("external_reuse", {})
    fillers = isolation.get("fillers", [])
    external_row = isolation.get("external_row", {})
    reference_prime_steps = isolation.get("reference_prime_steps", [])
    reference = isolation.get("gpu_reference", {})
    measured_target = isolation.get("measured_target", {})
    external_prime_steps = (
        external_prime_steps if isinstance(external_prime_steps, list) else []
    )
    reference_prime_steps = (
        reference_prime_steps
        if isinstance(reference_prime_steps, list)
        else []
    )
    fillers = fillers if isinstance(fillers, list) else []
    request_ids = {
        str(row.get("request_id") or "")
        for row in (
            external_row,
            reference,
            measured_target,
            *external_prime_steps,
            external_reuse,
            *reference_prime_steps,
            *fillers,
        )
        if isinstance(row, dict) and row.get("request_id")
    }
    expected_cached_tokens = int(isolation["target_cached_tokens"])
    expected_cached_blocks = int(isolation["target_cached_blocks"])
    expected_positions = set(range(expected_cached_blocks))
    expected_source = isolation.get("expected_source")
    sources_by_request: dict[str, set[str]] = {}
    positions_by_request: dict[str, set[int]] = {}
    signatures_by_request: dict[str, list[dict[str, Any]]] = {}
    external = saver_metrics.get("external_gpu_loads", {})
    telemetry_valid = isinstance(external, dict) and external.get("valid") is True

    def record_signature(signature: dict[str, Any]) -> None:
        request_id = resolve_canonical_request_id(
            str(signature.get("request_id") or ""), request_ids
        )
        if request_id is None:
            return
        signatures_by_request.setdefault(request_id, []).append(signature)
        positions = positions_by_request.setdefault(request_id, set())
        for field in ("key_sources", "key_position_pairs"):
            for item in signature.get(field, []):
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("logical_position"), int)
                    and not isinstance(item.get("logical_position"), bool)
                ):
                    positions.add(int(item["logical_position"]))
        sources_by_request.setdefault(request_id, set()).update(
            str(item["source"])
            for item in signature.get("key_sources", [])
            if isinstance(item, dict) and item.get("source")
        )

    if telemetry_valid:
        for signature in external.get("completed_request_signatures", []):
            record_signature(signature)

    def complete_external_signature(signature: dict[str, Any]) -> bool:
        if signature.get("position_scope") != "full_prefix":
            return False
        expected_groups = int(signature.get("expected_kv_groups", 0) or 0)
        if expected_groups <= 0:
            return False
        groups_by_position: dict[int, set[int]] = {}
        for item in signature.get("key_sources", []):
            if not isinstance(item, dict):
                return False
            position = item.get("logical_position")
            group = item.get("group_index")
            if (
                not isinstance(position, int)
                or isinstance(position, bool)
                or not isinstance(group, int)
                or isinstance(group, bool)
                or item.get("source") not in {"cpu_primary", "ssd_promotion"}
            ):
                return False
            groups_by_position.setdefault(position, set()).add(group)
        return (
            set(groups_by_position) == expected_positions
            and all(
                groups == set(range(expected_groups))
                for groups in groups_by_position.values()
            )
        )

    def signatures_for(row: Any) -> list[dict[str, Any]]:
        if not isinstance(row, dict):
            return []
        return signatures_by_request.get(str(row.get("request_id") or ""), [])

    def complete_external_load(row: Any) -> bool:
        return any(complete_external_signature(signature) for signature in signatures_for(row))

    external_sources = sources_by_request.get(
        str(external_row.get("request_id") or ""), set()
    )
    external_prime_sources = set().union(
        *(
            sources_by_request.get(str(row.get("request_id") or ""), set())
            for row in external_prime_steps
        )
    )
    filler_sources = set().union(
        *(
            sources_by_request.get(str(row.get("request_id") or ""), set())
            for row in fillers
        )
    )
    reference_prime_sources = set().union(
        *(
            sources_by_request.get(str(row.get("request_id") or ""), set())
            for row in reference_prime_steps
        )
    )
    external_reuse_sources = sources_by_request.get(
        str(external_reuse.get("request_id") or ""), set()
    )
    reference_sources = sources_by_request.get(
        str(reference.get("request_id") or ""), set()
    )
    unexpected_sources = (
        external_prime_sources
        | filler_sources
        | reference_prime_sources
        | reference_sources
    )
    observed_external_positions = {
        str(row.get("request_id") or ""): sorted(
            positions_by_request.get(str(row.get("request_id") or ""), set())
        )
        for row in (
            *fillers,
            external_row,
            *external_prime_steps,
            external_reuse,
            *reference_prime_steps,
            reference,
        )
        if isinstance(row, dict) and row.get("request_id")
    }
    planned_filler_prompt_tokens = isolation.get("filler_prompt_tokens")
    fillers_qualified = (
        len(fillers) == len(planned_filler_prompt_tokens or [])
        and isinstance(planned_filler_prompt_tokens, list)
        and [row.get("prompt_tokens") for row in fillers]
        == planned_filler_prompt_tokens
        and all(
            row.get("success") is True and row.get("cached_tokens") == 0
            for row in fillers
        )
    )
    planned_prime_prompt_tokens = isolation.get("prime_prompt_tokens")
    growth_reuse_required = len(isolation.get("prime_block_counts") or []) > 1

    def external_reuse_qualified(row: Any) -> bool:
        if not growth_reuse_required:
            return True
        return bool(
            isinstance(row, dict)
            and row.get("success") is True
            and row.get("prompt_tokens") == expected_cached_tokens
            and row.get("cached_tokens") == expected_cached_tokens
            and row.get("output_tokens") == 1
            and positions_by_request.get(str(row.get("request_id") or ""), set())
            == expected_positions
            and bool(external_reuse_sources)
            and complete_external_load(row)
        )

    def growth_prime_qualified(steps: Any) -> bool:
        if (
            not isinstance(steps, list)
            or not steps
            or not isinstance(planned_prime_prompt_tokens, list)
            or len(steps) != len(planned_prime_prompt_tokens)
        ):
            return False
        previous_tokens = 0
        for row, prompt_tokens in zip(
            steps, planned_prime_prompt_tokens, strict=True
        ):
            if not (
                row.get("success") is True
                and row.get("prompt_tokens") == prompt_tokens
                and row.get("output_tokens") == 1
                and row.get("cached_tokens") == previous_tokens
                and isinstance(prompt_tokens, int)
                and prompt_tokens > 0
                and prompt_tokens % int(isolation["block_tokens"]) == 0
            ):
                return False
            previous_tokens = prompt_tokens
        return previous_tokens == expected_cached_tokens

    prelude_qualified = (
        growth_prime_qualified(external_prime_steps)
        and external_reuse_qualified(external_reuse)
        and fillers_qualified
        and growth_prime_qualified(reference_prime_steps)
        and reference.get("success") is True
        and reference.get("cached_tokens") == expected_cached_tokens
    )
    external_boundary_qualified = (
        external_row.get("success") is True
        and prelude_qualified
        and external_row.get("cached_tokens") == expected_cached_tokens
        and external_row.get("prompt_tokens") == reference.get("prompt_tokens")
        and external_row.get("output_tokens") == reference.get("output_tokens")
        and external_row.get("text") == reference.get("text")
    )
    external_positions = positions_by_request.get(
        str(external_row.get("request_id") or ""), set()
    )
    external_qualified = (
        telemetry_valid
        and external_boundary_qualified
        and external_positions == expected_positions
        and bool(external_sources)
        and complete_external_load(external_row)
        and (
            expected_source not in {"cpu_primary", "ssd_promotion"}
            or external_sources == {expected_source}
        )
        and not unexpected_sources
    )
    source_matches_expected = (
        expected_source not in {"cpu_primary", "ssd_promotion"}
        or external_sources == {expected_source}
    )
    invalid_reasons: list[str] = []
    if not telemetry_valid:
        invalid_reasons.append("external_load_telemetry_invalid")
    if not prelude_qualified:
        invalid_reasons.append("isolation_prelude_invalid")
    if not external_boundary_qualified:
        invalid_reasons.append("external_gpu_reference_mismatch")
    if external_boundary_qualified and not complete_external_load(external_row):
        invalid_reasons.append("external_gpu_load_incomplete")
    if not source_matches_expected:
        invalid_reasons.append("external_source_mismatch")
    if unexpected_sources:
        invalid_reasons.append("gpu_reference_used_external_load")
    if not external_positions == expected_positions:
        invalid_reasons.append("external_positions_incomplete")
    return {
        **isolation,
        "observed_external_sources": sorted(external_sources),
        "observed_external_positions": observed_external_positions,
        "observed_prime_sources": sorted(
            external_prime_sources | filler_sources | reference_prime_sources
        ),
        "observed_reference_sources": sorted(reference_prime_sources | reference_sources),
        "observed_target_sources": [],
        "telemetry_valid": telemetry_valid,
        "boundary_qualified": external_boundary_qualified,
        "source_qualified": complete_external_load(external_row)
        and source_matches_expected,
        "external_qualified": external_qualified,
        "qualification_path": "strict_external" if external_qualified else None,
        "invalid_reasons": invalid_reasons,
        "valid": external_qualified,
    }


def _reference_result_path(path: Path) -> Path:
    if path.is_dir():
        return path / "result.json"
    if path.name == "result.json":
        return path
    return path.with_name("result.json")


def compare_common_execution_contract(
    reference_path: Path | None,
    current_contract: dict[str, Any] | None = None,
    *,
    current_inputs: Path | None = None,
) -> dict[str, Any]:
    if reference_path is None:
        return {
            "reference": None,
            "comparison_executed": None,
            "contract_match": None,
            "diagnostic_only": True,
        }
    result_path = _reference_result_path(reference_path)
    if not result_path.is_file():
        return {
            "reference": str(reference_path),
            "comparison_executed": False,
            "contract_match": False,
            "diagnostic_only": True,
            "error": "reference_result_missing",
        }
    try:
        reference_summary = json.loads(
            result_path.read_text(encoding="utf-8")
        )
        reference = _execution_comparison_fields(
            reference_summary["common_execution_contract"],
            result_path.parent / "inputs",
        )
        current = _execution_comparison_fields(current_contract, current_inputs)
    except (OSError, ValueError, KeyError) as exc:
        return {
            "reference": str(reference_path),
            "comparison_executed": False,
            "contract_match": False,
            "diagnostic_only": True,
            "error": f"reference_result_unreadable: {type(exc).__name__}",
        }
    return {
        "reference": str(reference_path),
        "contract_match": reference == current,
        "comparison_executed": True,
        "diagnostic_only": True,
    }


def _execution_comparison_fields(
    contract: dict[str, Any] | None, inputs_dir: Path | None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Compare legacy inline inputs and current saved inputs as the same objects."""
    if contract is None:
        raise ValueError("common execution contract is missing")
    version = contract["schema_version"]
    if version == "saver.native-common-execution-contract.v1":
        rows, manifest, events = (
            contract["trace"], contract["manifest"], contract["events"]
        )
    elif version == "saver.native-common-execution-contract.v2":
        if inputs_dir is None:
            raise ValueError("saved execution inputs are required")
        files = read_native_input_files(
            trace_path=inputs_dir / "requests.jsonl",
            manifest_path=inputs_dir / "manifest.json",
            event_path=inputs_dir / "events.jsonl",
        )
        rows, manifest, events = files.rows(), files.manifest(), files.events()
    else:
        raise ValueError("unknown common execution contract version")
    common_manifest = dict(manifest)
    if "business_workload" in common_manifest:
        common_manifest["business_workload"] = {
            key: value for key, value in common_manifest["business_workload"].items()
            if key != "benchmark_arms"
        }
    metadata = {
        key: value for key, value in contract.items()
        if key not in {"schema_version", "inputs", "trace", "manifest", "events"}
    }
    return metadata, rows, common_manifest, events


def compare_reference_outputs(
    reference_path: Path | None,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if reference_path is None:
        return {
            "required": False,
            "valid": all(row.get("success") is True for row in rows),
            "invalid_reasons": [],
            "comparison_mode": "native_successful_completions",
        }
    request_path = _reference_result_path(reference_path).parent / "requests.jsonl"
    if not request_path.is_file():
        return {
            "required": True,
            "valid": False,
            "invalid_reasons": ["reference_requests_missing"],
            "comparison_mode": "same_trace_native_reference",
        }
    reference_rows = {
        str(row["request_id"]): row
        for row in (
            json.loads(line)
            for line in request_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    mismatches = [
        str(row["request_id"])
        for row in rows
        if str(row["request_id"]) not in reference_rows
        or row.get("success") is not True
        or row.get("text") != reference_rows[str(row["request_id"])].get("text")
        or row.get("prompt_tokens")
        != reference_rows[str(row["request_id"])].get("prompt_tokens")
        or row.get("output_tokens")
        != reference_rows[str(row["request_id"])].get("output_tokens")
    ]
    return {
        "required": True,
        "valid": not mismatches and len(reference_rows) == len(rows),
        "invalid_reasons": [] if not mismatches else ["output_mismatch"],
        "comparison_mode": "same_trace_native_reference",
        "mismatch_request_ids": mismatches,
    }


def build_common_execution_contract(
    *,
    profile: NativeRunProfile,
    geometry: Any,
    snapshot: NativeInputSnapshot,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe common settings; canonical inputs are stored once in inputs/."""
    return {
        "schema_version": "saver.native-common-execution-contract.v2",
        "inputs": "inputs/",
        "model": {
            "model_path": profile.model_path,
            "served_model_name": profile.served_model_name,
            "vllm_version": profile.vllm_version,
            "model_routes": [route.as_dict() for route in profile.model_routes],
        },
        "geometry": {
            **geometry.as_dict(),
            "max_concurrency": profile.max_concurrency,
            "worker_world_size": profile.worker_world_size,
            "gpu_memory_utilization": profile.gpu_memory_utilization,
            "active_kv_streaming": profile.active_kv_streaming,
            "active_kv_scratch_blocks": profile.active_kv_scratch_blocks,
        },
        "arrival": manifest.get("arrival_process"),
        "sampling": manifest.get("sampling"),
        "tokenized_measurement": snapshot.measurement.as_dict(),
    }


def build_run_contract(
    *,
    arm: BenchmarkArm,
    profile: NativeRunProfile,
    snapshot: NativeInputSnapshot,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the exact registry-owned policy and common execution contract."""

    business = manifest.get("business_workload")
    if not isinstance(business, Mapping):
        raise TypeError("native manifest has no business-workload contract")
    validate_benchmark_arm_registry(business.get("benchmark_arms"))
    profile.validate()
    if (
        snapshot.arm_id != arm.arm_id
        or snapshot.scenario_id != business.get("catalog_id")
        or snapshot.point_id != manifest.get("point_id")
    ):
        raise ValueError("native run contract inputs do not share one workload point")
    arm_contract = arm.contract()
    contract = {
        "schema_version": "saver.native-run-contract.v3",
        "benchmark_arm_id": arm.arm_id,
        "benchmark_arm_contract": arm_contract,
        "run_profile": profile.as_dict(),
        "scenario_id": snapshot.scenario_id,
        "point_id": snapshot.point_id,
        "axis_selection": business.get("axis_selection"),
        "reportable": business.get("reportable") is True,
    }
    for field in (
        "backend",
        "prefix_caching",
        "policy",
        "request_preemption_policy",
        "expert_roster",
        "prefix_closure_mode",
    ):
        value = arm_contract[field]
        contract[field] = list(value) if isinstance(value, tuple) else value
    validate_bound_arm(arm.arm_id, contract)
    return contract


def evaluate_tier_pressure_qualification(
    manifest: dict[str, Any],
    requests: list[dict[str, Any]],
    saver_metrics: dict[str, Any],
    scored_request_ids: set[str],
) -> dict[str, Any] | None:
    contract = manifest.get("resource_pool", {}).get("tier_pressure_contract")
    if not isinstance(contract, dict):
        return None
    expected_zones = contract.get("expected_zone_by_phase", {})
    request_phases = {str(request.get("phase") or "") for request in requests}
    active_expected_zones = {
        str(phase): str(zone)
        for phase, zone in expected_zones.items()
        if str(phase) in request_phases
    }
    zone_depth = {"gpu": 0, "cpu": 1, "ssd": 2, "overflow": 3}
    deepest_expected_zone = max(
        (zone_depth.get(zone, -1) for zone in active_expected_zones.values()),
        default=-1,
    )
    requires_cpu_store = deepest_expected_zone >= zone_depth["cpu"]
    requires_ssd_store = deepest_expected_zone >= zone_depth["ssd"]
    expected_sources = {
        str(phase): (
            "ssd_promotion"
            if zone in {"ssd", "overflow"}
            else "cpu_primary"
            if zone == "cpu"
            else None
        )
        for phase, zone in expected_zones.items()
        if zone in {"cpu", "ssd", "overflow"} and str(phase) in request_phases
    }
    canonical_ids = {str(request["request_id"]) for request in requests}
    phase_by_id = {
        str(request["request_id"]): str(request.get("phase") or "")
        for request in requests
    }
    store_count = int(
        saver_metrics.get("event_successes", {}).get("ssd_store_complete", 0) or 0
    )
    cpu_store_count = int(
        saver_metrics.get("event_successes", {}).get("cpu_store_complete", 0) or 0
    )
    store_path = saver_metrics.get("tier_store_path", {})
    store_overlap = int(store_path.get("cpu_ssd_overlap_key_blocks", 0) or 0)
    geometry = saver_metrics.get("cache_geometry", {})
    requested_geometry = contract.get("capacity_blocks", {})
    physical_qualification = contract.get("physical_qualification", {})
    require_recall_external = bool(
        isinstance(physical_qualification, dict)
        and physical_qualification.get("recall_requires_completed_external_load")
        is True
    )
    external = saver_metrics.get("external_gpu_loads")
    external_valid = isinstance(external, dict) and external.get("valid") is True
    signatures = (
        external.get("completed_request_signatures", []) if external_valid else []
    )
    observed_by_phase: dict[str, set[str]] = {
        phase: set() for phase in expected_sources
    }
    completed_external_recall_ids: set[str] = set()
    for signature in signatures:
        request_id = resolve_canonical_request_id(
            str(signature.get("request_id") or ""), canonical_ids
        )
        if request_id is None:
            continue
        if request_id not in scored_request_ids:
            continue
        key_sources = signature.get("key_sources", [])
        phase = phase_by_id[request_id]
        # completed_request_signatures already contains only successful,
        # complete physical KV-group loads from the metrics reducer.
        expected = expected_sources.get(phase)
        if expected is not None and any(
            isinstance(source, dict) and source.get("source") == expected
            for source in key_sources
        ):
            observed_by_phase[phase].add(request_id)
            completed_external_recall_ids.add(request_id)
    ssd_recall_ids = sorted(
        request_id
        for phase, request_ids in observed_by_phase.items()
        if expected_sources[phase] == "ssd_promotion"
        for request_id in request_ids
    )
    invalid_reasons: list[str] = []
    if geometry.get("valid") is not True:
        invalid_reasons.append("cache_geometry_not_observed")
    elif any(
        int(geometry.get(f"{tier}_logical_blocks", -1)) != int(blocks)
        for tier, blocks in requested_geometry.items()
    ):
        invalid_reasons.append("cache_geometry_mismatch")
    if requires_cpu_store and cpu_store_count <= 0:
        invalid_reasons.append("cpu_store_not_observed")
    if requires_ssd_store and store_count <= 0:
        invalid_reasons.append("ssd_store_not_observed")
    if requires_ssd_store and store_overlap <= 0:
        invalid_reasons.append("cpu_ssd_store_path_not_observed")
    if (
        require_recall_external
        and deepest_expected_zone >= zone_depth["cpu"]
        and not completed_external_recall_ids
    ):
        invalid_reasons.append("recall_completed_external_load_not_observed")
    return {
        "schema_version": "saver.tier-pressure-qualification.v1",
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "nominal_contract": contract,
        "active_expected_zones": active_expected_zones,
        "deepest_expected_zone": (
            None
            if deepest_expected_zone < 0
            else next(
                zone
                for zone, depth in zone_depth.items()
                if depth == deepest_expected_zone
            )
        ),
        "required_store_path": {
            "cpu": requires_cpu_store,
            "ssd": requires_ssd_store,
            "cpu_to_ssd_overlap": requires_ssd_store,
        },
        "observed_geometry": geometry,
        "cpu_store_complete_count": cpu_store_count,
        "ssd_store_complete_count": store_count,
        "cpu_ssd_store_overlap_key_blocks": store_overlap,
        "ssd_recall_request_ids": ssd_recall_ids,
        "completed_external_recall_request_ids": sorted(completed_external_recall_ids),
        "observed_request_ids_by_phase": {
            phase: sorted(request_ids)
            for phase, request_ids in observed_by_phase.items()
        },
    }


def build_output_qualification(
    manifest: dict[str, Any],
    probe_run: dict[str, Any] | None = None,
    saver_metrics: dict[str, Any] | None = None,
    isolation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Qualify the independent controlled output isolation only."""
    probe = manifest.get("output_probe")
    required = isinstance(probe, dict) and probe.get("required") is True
    if not required:
        return {
            "required": False,
            "valid": True,
            "invalid_reasons": [],
            "contract": probe if isinstance(probe, dict) else None,
        }

    target_id = str(probe.get("target_request_id") or "")
    target_cached_tokens = probe.get("target_cached_tokens")
    target_cached_blocks = probe.get("target_cached_blocks")
    if not isinstance(isolation, dict):
        return {
            "required": True,
            "valid": False,
            "invalid_reasons": ["output_isolation_missing"],
            "contract": probe,
            "target_request_id": target_id,
            "target_cached_tokens": target_cached_tokens,
            "target_cached_blocks": target_cached_blocks,
        }

    qualified = isolation
    invalid_reasons = list(qualified.get("invalid_reasons", []))
    if qualified.get("valid") is not True and not invalid_reasons:
        invalid_reasons.append("output_isolation_invalid")
    measured_target = qualified.get("measured_target", {})
    reference = qualified.get("gpu_reference", {})
    return {
        "required": True,
        "valid": qualified.get("valid") is True and not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "contract": probe,
        "target_request_id": target_id,
        "target_cached_tokens": target_cached_tokens,
        "target_cached_blocks": target_cached_blocks,
        "target_boundary_matches": (
            measured_target.get("cached_tokens") == target_cached_tokens
        ),
        "reference_cached_tokens": reference.get("cached_tokens"),
        "external_matches_reference": qualified.get("boundary_qualified") is True,
        "observed_external_sources": qualified.get("observed_external_sources", []),
        "observed_external_positions": qualified.get("observed_external_positions", {}),
        "isolation": qualified,
    }


def qualify_output_probe(
    manifest: dict[str, Any], probe_run: dict[str, Any] | None
) -> dict[str, Any]:
    """Qualify one arm against its own same-boundary GPU-resident probe."""
    probe = manifest.get("output_probe")
    required = isinstance(probe, dict) and probe.get("required") is True
    if not required:
        return {
            "required": False,
            "valid": True,
            "invalid_reasons": [],
            "contract": probe if isinstance(probe, dict) else None,
        }
    if not isinstance(probe_run, dict):
        return {
            "required": True,
            "valid": False,
            "invalid_reasons": ["output_probe_missing"],
            "contract": probe,
        }
    measured = probe_run.get("measured_target")
    reference_rows = probe_run.get("reference_rows")
    reference = (
        reference_rows[-1]
        if isinstance(reference_rows, list) and reference_rows
        else None
    )
    valid = bool(
        probe_run.get("error") is None
        and isinstance(measured, dict)
        and isinstance(reference, dict)
        and measured.get("success") is True
        and reference.get("success") is True
        and measured.get("text") == reference.get("text")
        and measured.get("prompt_tokens") == reference.get("prompt_tokens")
        and measured.get("output_tokens") == reference.get("output_tokens")
    )
    return {
        "required": True,
        "valid": valid,
        "invalid_reasons": [] if valid else ["gpu_reference_output_mismatch"],
        "contract": probe,
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "target_request_id": probe_run.get("target_request_id"),
        "measured_cached_tokens": (
            measured.get("cached_tokens") if isinstance(measured, dict) else None
        ),
        "reference_cached_tokens": (
            reference.get("cached_tokens") if isinstance(reference, dict) else None
        ),
    }


def _atomic_text_write(path: Path, writer: Callable[[TextIO], None]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    def write(stream: TextIO) -> None:
        json.dump(
            payload,
            stream,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        stream.write("\n")

    _atomic_text_write(path, write)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    def write(stream: TextIO) -> None:
        for row in rows:
            json.dump(row, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")

    _atomic_text_write(path, write)


def _write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _stable_file_bytes(path: Path) -> bytes:
    before = path.lstat()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"native metric cut contains a non-regular file: {path}")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        payload = stream.read()
        after = os.fstat(stream.fileno())
    path_after = path.lstat()
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )
    if (
        identity(before) != identity(opened)
        or identity(before) != identity(after)
        or identity(before) != identity(path_after)
        or len(payload) != before.st_size
    ):
        raise RuntimeError(f"native metric file changed while reading: {path}")
    return payload


def _copy_stable_metric_cut(
    source: Path,
    destination: Path,
    *,
    timeout_s: float = 10.0,
) -> None:
    """Freeze one exact formal-event namespace while the probe server stays live."""

    if destination.exists():
        raise ValueError("formal metric cut destination must not exist")
    deadline = time.monotonic() + timeout_s
    while True:
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            temporary.mkdir()
            before = tuple(
                (path.name, path.lstat())
                for path in sorted(source.iterdir(), key=lambda item: item.name)
            )
            if not before:
                raise ValueError("formal native metric namespace is empty")
            for name, _stat in before:
                _write_bytes(temporary / name, _stable_file_bytes(source / name))
            after = tuple(
                (path.name, path.lstat())
                for path in sorted(source.iterdir(), key=lambda item: item.name)
            )
            stable = len(before) == len(after) and all(
                left_name == right_name
                and (
                    left_stat.st_dev,
                    left_stat.st_ino,
                    left_stat.st_size,
                    left_stat.st_mtime_ns,
                    left_stat.st_ctime_ns,
                )
                == (
                    right_stat.st_dev,
                    right_stat.st_ino,
                    right_stat.st_size,
                    right_stat.st_mtime_ns,
                    right_stat.st_ctime_ns,
                )
                for (left_name, left_stat), (right_name, right_stat) in zip(
                    before, after, strict=True
                )
            )
            if stable:
                os.replace(temporary, destination)
                return
        except (FileNotFoundError, RuntimeError):
            pass
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        if time.monotonic() >= deadline:
            raise TimeoutError("formal native metric namespace did not become stable")
        time.sleep(0.05)


def wait_for_native_event_barrier(
    proc: subprocess.Popen,
    metrics_dir: Path,
    run_id: str,
    expected_request_ids: Iterable[str],
    aggregate: Callable[..., dict[str, Any]],
    *,
    expected_worker_world_size: int = 1,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Wait for one flushed server-side terminal event per formal request."""

    expected = set(expected_request_ids)
    deadline = time.monotonic() + timeout_s
    last_missing = set(expected)
    last_unknown: set[str] = set()
    last_quiescence_available = False
    while True:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited before the native event barrier")
        summary = aggregate(
            metrics_dir,
            run_id,
            expected_worker_world_size=expected_worker_world_size,
        )
        terminal = summary.get("native_request_terminals")
        quiescence = summary.get("native_run_quiescence")
        raw_ids = terminal.get("request_ids", []) if isinstance(terminal, dict) else []
        resolved: list[str] = []
        unknown: set[str] = set()
        for raw_id in raw_ids:
            request_id = resolve_canonical_request_id(str(raw_id), expected)
            if request_id is None:
                unknown.add(str(raw_id))
            else:
                resolved.append(request_id)
        last_missing = expected.difference(resolved)
        last_unknown = unknown
        terminal_timestamp = (
            terminal.get("last_timestamp_ns")
            if isinstance(terminal, dict)
            else None
        )
        quiescence_timestamp = (
            quiescence.get("last_timestamp_ns")
            if isinstance(quiescence, dict)
            else None
        )
        last_quiescence_available = bool(
            isinstance(quiescence, dict)
            and quiescence.get("valid") is True
            and isinstance(terminal_timestamp, int)
            and isinstance(quiescence_timestamp, int)
            and quiescence_timestamp >= terminal_timestamp
        )
        if (
            isinstance(terminal, dict)
            and terminal.get("valid") is True
            and not summary.get("parse_errors")
            and not unknown
            and len(resolved) == len(set(resolved)) == len(expected)
            and set(resolved) == expected
            and last_quiescence_available
        ):
            return summary
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "native request terminal barrier timed out: "
                f"missing={sorted(last_missing)}, unknown={sorted(last_unknown)}, "
                f"quiescent={last_quiescence_available}"
            )
        time.sleep(0.05)


def _prepare_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError("native output path is not a directory")
        if next(output_dir.iterdir(), None) is not None:
            raise ValueError("native output directory must be empty")
    else:
        output_dir.mkdir(parents=True)


def _scored_request_ids(schedule: ExecutionSchedule) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    for window in schedule.windows:
        if not window.score:
            continue
        request_ids = tuple(
            schedule.requests[index].request_id
            for index in range(window.request_start_index, window.request_end_index)
        )
        if not request_ids or window.window_id in result:
            raise ValueError("native scored-window schedule is invalid")
        result[window.window_id] = request_ids
    if not result:
        raise ValueError("native business workload contains no scored windows")
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.model_path = args.model_path.resolve()
    output_dir = args.output_dir.resolve()
    _prepare_output_dir(output_dir)
    metrics_dir = output_dir / "runtime-events"
    metrics_dir.mkdir(exist_ok=True)
    formal_metrics_dir = output_dir / "events"
    ssd_root = (output_dir / "ssd").resolve()
    run_id = f"native-{time.time_ns()}"
    identity = git_identity()
    server_log = output_dir / "server.log"
    repo = Path(__file__).resolve().parents[2]
    manifest_path = (args.manifest or args.trace.with_name("manifest.json")).resolve()
    event_path = (args.events or args.trace.with_name("events.jsonl")).resolve()
    input_files = read_native_input_files(
        trace_path=args.trace.resolve(),
        manifest_path=manifest_path,
        event_path=event_path,
    )
    candidate_manifest = input_files.manifest()

    from transformers import AutoTokenizer

    if args.live_progress:
        print("[SAVER progress] 正在准备分词器与业务轨迹…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        local_files_only=True,
    )
    arm = arm_by_id(args.arm)
    registered_workload = regenerate_registered_workload(
        candidate_manifest,
        tokenizer,
    )
    profile, geometry, profile_evidence = build_native_run_profile(
        manifest=candidate_manifest,
        model_path=args.model_path.resolve(),
        repo=repo,
        ssd_root=ssd_root,
        logical_block_bytes=args.logical_block_bytes,
        served_model_name=args.served_model_name,
        host=args.host,
        port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        git_commit=identity["commit"],
        git_dirty=identity["dirty"],
        streaming_enabled=bool(getattr(args, "enable_streaming", False)),
    )
    _bind_formal_runtime_args(
        args,
        arm=arm,
        profile=profile,
        ssd_root=ssd_root,
    )
    snapshot = build_native_input_snapshot(
        input_files=input_files,
        registered_workload=registered_workload,
        arm_id=arm.arm_id,
        run_profile=profile,
        tokenizer=tokenizer,
    )
    requests, manifest = snapshot.execution_inputs()
    _materialize_prompt_token_ids(requests, tokenizer)
    inputs_dir = output_dir / "inputs"
    inputs_dir.mkdir()
    _write_bytes(inputs_dir / "requests.jsonl", snapshot.trace_bytes)
    _write_bytes(inputs_dir / "manifest.json", snapshot.manifest_bytes)
    _write_bytes(inputs_dir / "events.jsonl", snapshot.event_bytes)
    schedule = build_execution_schedule(requests, manifest)
    if args.live_progress:
        print(
            f"[SAVER progress] 轨迹就绪：{len(requests)} 个请求，"
            f"{len(schedule.windows)} 个压力窗口",
            flush=True,
        )
    scored_ids_by_window = _scored_request_ids(schedule)
    scored_request_ids = tuple(
        request_id
        for request_ids in scored_ids_by_window.values()
        for request_id in request_ids
    )
    validate_native_geometry(args, requests)
    command = build_server_command(args, metrics_dir=metrics_dir, run_id=run_id)
    run_contract = build_run_contract(
        arm=arm,
        profile=profile,
        snapshot=snapshot,
        manifest=manifest,
    )
    correctness_contract = {
        "schema_version": "saver.native-correctness-contract.v2",
        "registered_workload": registered_workload.as_dict(),
        "run_profile": profile.as_dict(),
        "tokenized_trace_measurement": snapshot.measurement.as_dict(),
    }
    common_execution_contract = build_common_execution_contract(
        profile=profile,
        geometry=geometry,
        snapshot=snapshot,
        manifest=manifest,
    )

    env = os.environ.copy()
    # The formal server must import the repository under test, not an arbitrary
    # caller-provided checkout that happened to be present on PYTHONPATH.
    env["PYTHONPATH"] = str(repo)
    env.update(
        {
            "SAVER_GIT_COMMIT": identity["commit"],
            "SAVER_GIT_DIRTY": "1" if identity["dirty"] else "0",
            "SAVER_MODEL_ID": str(args.model_path),
            "SAVER_SERVER_PORT": str(args.port),
            "VLLM_SERVER_DEV_MODE": "1",
        }
    )
    backend_configuration: dict[str, Any] = {}
    if arm.backend == "lmcache":
        for name in tuple(env):
            if name.startswith("LMCACHE_"):
                del env[name]
        env.update(
            {
                "LMCACHE_CHUNK_SIZE": "256",
                "LMCACHE_LOCAL_CPU": "True",
                "LMCACHE_MAX_LOCAL_CPU_SIZE": f"{args.cpu_bytes / 1024**3:.9f}",
                "LMCACHE_LOCAL_DISK": f"file://{args.ssd_root}",
                "LMCACHE_MAX_LOCAL_DISK_SIZE": f"{args.ssd_bytes / 1024**3:.9f}",
            }
        )
        backend_configuration = {
            "connector": "LMCacheConnectorV1",
            "chunk_size_tokens": 256,
            "cpu_capacity_bytes": args.cpu_bytes,
            "local_disk": str(args.ssd_root),
            "disk_capacity_bytes": args.ssd_bytes,
        }
    resources: dict[str, Any] = {}
    resource_samples: list[dict[str, Any]] = []
    resource_sampler: SystemMetricsSampler | None = None
    output_probe_run: dict[str, Any] | None = None
    output_isolation_run: dict[str, Any] | None = None
    measured_saver_metrics: dict[str, Any] = {}
    backend_metrics: dict[str, Any] = {}
    event_barrier: dict[str, Any] = {}
    from src.integration.vllm.offloading.metrics import aggregate_metrics

    _ensure_server_port_free(args.host, args.port)
    if args.live_progress:
        print("[SAVER progress] 正在启动模型服务，首次加载通常最慢…", flush=True)
    with server_log.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            _wait_for_server(
                proc,
                args.host,
                args.port,
                args.startup_timeout,
                live_progress=args.live_progress,
            )
            if args.live_progress:
                print("[SAVER progress] 模型服务已就绪，开始请求回放", flush=True)
            resource_sampler = SystemMetricsSampler(
                proc.pid,
                interval_s=args.resource_sample_interval_s,
                storage_root=args.ssd_root,
            )
            resource_sampler.start()
            results = asyncio.run(replay(args, schedule))
            if args.live_progress:
                print("[SAVER progress] 请求已完成，正在排空缓存事件并汇总结果…", flush=True)
            backend_metrics = read_backend_metrics(args.host, args.port)
            barrier_metrics = wait_for_native_event_barrier(
                proc,
                metrics_dir,
                run_id,
                (request["request_id"] for request in requests),
                aggregate_metrics,
                expected_worker_world_size=profile.worker_world_size,
            ) if arm.backend == "saver" else None
            saver_formal = arm.backend == "saver"
            if not saver_formal:
                event_barrier = {
                    "schema_version": "saver.client-completion-barrier.v1",
                    "valid": proc.poll() is None and len(results) == len(requests),
                    "request_count": len(requests),
                    "terminal_request_ids": [row["request_id"] for row in results],
                }
            if saver_formal:
                _copy_stable_metric_cut(metrics_dir, formal_metrics_dir)
                measured_saver_metrics = aggregate_metrics(
                formal_metrics_dir,
                run_id,
                expected_worker_world_size=profile.worker_world_size,
                )
            if saver_formal and any(
                measured_saver_metrics.get(field) != barrier_metrics.get(field)
                for field in (
                    "native_request_terminals",
                    "native_run_quiescence",
                )
            ):
                raise RuntimeError("formal event cut changed the terminal barrier")
            raw_terminal_ids = measured_saver_metrics[
                "native_request_terminals"
            ]["request_ids"] if saver_formal else []
            canonical_request_ids = {
                str(request["request_id"]) for request in requests
            }
            canonical_terminal_ids = []
            for raw_request_id in raw_terminal_ids:
                canonical_request_id = resolve_canonical_request_id(
                    str(raw_request_id), canonical_request_ids
                )
                if canonical_request_id is None:
                    raise RuntimeError("formal terminal request ID cannot be resolved")
                canonical_terminal_ids.append(canonical_request_id)
            if len(canonical_terminal_ids) != len(set(canonical_terminal_ids)):
                raise RuntimeError("formal terminal request IDs are not one-to-one")
            if saver_formal:
                event_barrier = {
                "schema_version": "saver.native-event-barrier.v1",
                "valid": True,
                "request_count": len(requests),
                "terminal_request_ids": sorted(canonical_terminal_ids),
                "raw_terminal_request_ids": raw_terminal_ids,
                "quiescence": measured_saver_metrics["native_run_quiescence"],
                "event_namespace": "events",
                "probe_namespace": "runtime-events-after-formal-cut",
            }
            resources = resource_sampler.stop()
            resource_samples = list(resource_sampler.samples)
            resource_sampler = None
            output_probe_run = asyncio.run(
                run_output_probe(
                    args,
                    requests,
                    results,
                    manifest,
                )
            )

            async def wait_for_probe_quiescence(
                request_id: str,
                started_ns: int,
            ) -> dict[str, Any]:
                return await wait_for_native_request_quiescence(
                    proc,
                    metrics_dir,
                    run_id,
                    request_id,
                    aggregate_metrics,
                    expected_worker_world_size=profile.worker_world_size,
                    started_ns=started_ns,
                    timeout_s=args.request_timeout,
                )

            if saver_formal:
                output_isolation_run = asyncio.run(
                run_output_isolation(
                    args,
                    requests,
                    output_probe_run,
                    wait_for_quiescence=wait_for_probe_quiescence,
                )
                )
        finally:
            if resource_sampler is not None:
                resources = resource_sampler.stop()
                resource_samples = list(resource_sampler.samples)
            _stop_server(proc)

    common_execution_comparison = compare_common_execution_contract(
        args.reference_result,
        common_execution_contract if args.reference_result else None,
        current_inputs=inputs_dir,
    )
    probe_saver_metrics = (
        aggregate_metrics(
            metrics_dir,
            run_id,
            expected_worker_world_size=profile.worker_world_size,
        )
        if arm.backend == "saver"
        else {}
    )
    output_isolation_run = (
        qualify_output_isolation(output_isolation_run, probe_saver_metrics)
        if arm.backend == "saver"
        else None
    )
    server_process_identity = (
        validate_native_server_process_identity(
            measured_saver_metrics.get("identity") or {},
            model_path=args.model_path,
            repo=repo,
            server_port=args.port,
            git=identity,
        )
        if arm.backend == "saver"
        else {
            "valid": True,
            "backend": arm.backend,
            "server_argv": command,
            "model_path": str(args.model_path),
            "server_port": args.port,
        }
    )
    _write_jsonl(output_dir / "requests.jsonl", results)
    _write_jsonl(output_dir / "resource-samples.jsonl", resource_samples)
    if output_probe_run is not None:
        _write_json(output_dir / "output-probe.json", output_probe_run)
    if output_isolation_run is not None:
        _write_json(output_dir / "output-isolation.json", output_isolation_run)
    output_qualification = (
        build_output_qualification(
            manifest, output_probe_run, probe_saver_metrics, output_isolation_run
        )
        if arm.backend == "saver"
        else qualify_output_probe(manifest, output_probe_run)
    )
    # The scored denominator comes from the loaded v3 trace. Runtime outputs
    # can schedule dependent turns but must never rewrite reuse eligibility.
    metric_requests = requests
    tier_pressure = (
        evaluate_tier_pressure_qualification(
            manifest, metric_requests, measured_saver_metrics, scored_request_ids
        )
        if arm.backend == "saver"
        else None
    )
    raw = {
        "cached_tokens": [row["cached_tokens"] for row in results],
        "errors": [row["error"] for row in results],
        "input_lens": [row["prompt_tokens"] for row in results],
        "output_lens": [row["output_tokens"] for row in results],
    }
    physical = (
        build_native_physical_prefix_reuse(
            raw,
            metric_requests,
            measured_saver_metrics,
            active_kv_streaming=profile.active_kv_streaming,
        )
        if arm.backend == "saver"
        else build_api_physical_prefix_reuse(raw, metric_requests)
    )
    scored_physical = select_physical_prefix_reuse(
        physical,
        scored_request_ids,
        window_id="all-scored-windows",
    )
    scored_external_kv_access_latency_us = build_native_external_kv_access_latency(
        metric_requests, measured_saver_metrics, request_ids=scored_request_ids
    )
    scored_windows: dict[str, Any] = {}
    for window_id, request_ids in scored_ids_by_window.items():
        window_request_ids = set(request_ids)
        window_rows = [
            row for row in results if row["request_id"] in window_request_ids
        ]
        successful_window_rows = [
            row for row in window_rows if row["success"]
        ]
        window_duration = max(
            max(row["finished"] for row in window_rows)
            - min(row["started"] for row in window_rows),
            1e-9,
        )
        window_total_tokens = sum(
            row["prompt_tokens"] + row["output_tokens"]
            for row in successful_window_rows
        )
        scored_windows[window_id] = {
            "request_ids": list(request_ids),
            "requests": {
                "total": len(window_rows),
                "successful": len(successful_window_rows),
                "failed": len(window_rows) - len(successful_window_rows),
                "duration_s": window_duration,
                "total_token_throughput": (
                    window_total_tokens / window_duration
                ),
                "mean_ttft_ms": (
                    1000.0
                    * sum(row["slo_ttft_s"] for row in successful_window_rows)
                    / len(successful_window_rows)
                    if successful_window_rows
                    else None
                ),
            },
            "physical_prefix_reuse": select_physical_prefix_reuse(
                physical,
                request_ids,
                window_id=window_id,
            ),
            "external_kv_access_latency_us": (
                build_native_external_kv_access_latency(
                    metric_requests,
                    measured_saver_metrics,
                    request_ids=request_ids,
                )
            ),
        }

    scored_rows = [row for row in results if row["request_id"] in scored_request_ids]
    scored_first = min(row["started"] for row in scored_rows)
    scored_last = max(row["finished"] for row in scored_rows)
    scored_duration = max(scored_last - scored_first, 1e-9)
    scored_successful_rows = [row for row in scored_rows if row["success"]]
    scored_input_tokens = sum(
        row["prompt_tokens"] for row in scored_successful_rows
    )
    scored_output_tokens = sum(
        row["output_tokens"] for row in scored_successful_rows
    )
    scored_total_tokens = scored_input_tokens + scored_output_tokens
    scored_requests = {
        "total": len(scored_rows),
        "successful": len(scored_successful_rows),
        "failed": len(scored_rows) - len(scored_successful_rows),
        "duration_s": scored_duration,
        "request_throughput": len(scored_successful_rows) / scored_duration,
        "input_token_throughput": scored_input_tokens / scored_duration,
        "output_token_throughput": scored_output_tokens / scored_duration,
        "total_token_throughput": scored_total_tokens / scored_duration,
        "successful_input_tokens": scored_input_tokens,
        "successful_output_tokens": scored_output_tokens,
        "successful_total_tokens": scored_total_tokens,
    }
    first = min(row["started"] for row in results)
    last = max(row["finished"] for row in results)
    duration = max(last - first, 1e-9)
    successful = sum(bool(row["success"]) for row in results)
    successful_rows = [row for row in results if row["success"]]
    input_tokens = sum(row["prompt_tokens"] for row in successful_rows)
    output_tokens = sum(row["output_tokens"] for row in successful_rows)
    total_tokens = sum(
        row["prompt_tokens"] + row["output_tokens"] for row in successful_rows
    )
    slo_observations_complete = bool(results) and all(
        isinstance(row.get("slo_ttft_s"), (int, float))
        and float(row["slo_ttft_s"]) > 0
        and isinstance(row.get("slo_e2e_s"), (int, float))
        and float(row["slo_e2e_s"]) > 0
        for row in results
    )
    summary = {
        "schema_version": "saver.native-run.v3",
        "arm_id": arm.arm_id,
        "backend": arm.backend,
        "policy": arm.policy,
        "request_preemption_policy": arm.request_preemption_policy,
        "run_contract": run_contract,
        "correctness_contract": correctness_contract,
        "common_execution_contract": common_execution_contract,
        "registered_workload": registered_workload.as_dict(),
        "run_profile": profile.as_dict(),
        "runtime_geometry": geometry.as_dict(),
        "workload_contract": {
            key: manifest["business_workload"][key]
            for key in (
                "schema_version",
                "catalog_id",
                "reportable",
                "axis_selection",
                "tier_profile",
                "working_set_grid",
                "working_set",
                "static_eligibility",
                "benchmark_arms",
            )
        },
        "tokenized_trace_measurement": snapshot.measurement.as_dict(),
        "input_event_count": snapshot.event_count,
        "git": identity,
        "profile_evidence": profile_evidence,
        "server_process_identity": server_process_identity,
        "argv": sys.argv,
        "server_argv": command,
        "artifacts": {
            "input_snapshot": str(inputs_dir.resolve()),
            "trace": str((inputs_dir / "requests.jsonl").resolve()),
            "manifest": str((inputs_dir / "manifest.json").resolve()),
            "input_events": str((inputs_dir / "events.jsonl").resolve()),
            "requests": str((output_dir / "requests.jsonl").resolve()),
            "resource_samples": str(
                (output_dir / "resource-samples.jsonl").resolve()
            ),
            "events": str(formal_metrics_dir.resolve()),
            "runtime_events": str(metrics_dir.resolve()),
            "server_log": str(server_log.resolve()),
            "result": str((output_dir / "result.json").resolve()),
            "output_probe": (
                str((output_dir / "output-probe.json").resolve())
                if output_probe_run is not None
                else None
            ),
            "output_isolation": (
                str((output_dir / "output-isolation.json").resolve())
                if output_isolation_run is not None
                else None
            ),
        },
        "requests": {
            "total": len(results),
            "successful": successful,
            "failed": len(results) - successful,
            "duration_s": duration,
            "request_throughput": successful / duration,
            "input_token_throughput": input_tokens / duration,
            "output_token_throughput": output_tokens / duration,
            "total_token_throughput": total_tokens / duration,
            "successful_input_tokens": input_tokens,
            "successful_output_tokens": output_tokens,
            "successful_total_tokens": total_tokens,
            "slo_observations_complete": slo_observations_complete,
            "max_dispatch_lag_ms": max(row["dispatch_lag_ms"] for row in results),
        },
        "scored_requests": scored_requests,
        "throughput": {
            "headline": scored_requests["total_token_throughput"],
            "headline_window": "all-scored-windows",
            "all_formal_auxiliary": total_tokens / duration,
        },
        "common_execution_comparison": common_execution_comparison,
        "output_qualification": output_qualification,
        "output_isolation": output_isolation_run,
        "physical_prefix_reuse": physical,
        "scored_physical_prefix_reuse": scored_physical,
        "scored_external_kv_access_latency_us": (
            scored_external_kv_access_latency_us
        ),
        "scored_windows": scored_windows,
        "resources": resources,
        "event_barrier": event_barrier,
        "saver": measured_saver_metrics,
        "backend_metrics": backend_metrics,
        "backend_configuration": backend_configuration,
        "request_preemption": measured_saver_metrics.get(
            "request_preemption", {}
        ),
    }
    summary["request_performance"] = summarize_request_performance(results)
    summary["gpu_apc_hooks"] = summarize_gpu_apc_hooks(measured_saver_metrics)
    if tier_pressure is not None:
        summary["tier_pressure_qualification"] = tier_pressure
    _write_json(output_dir / "result.json", summary)
    if args.live_progress:
        print("[SAVER progress] 演示运行完成，结果已写入 result.json（结果文件）", flush=True)
    return summary


def native_result_succeeded(result: dict[str, Any]) -> bool:
    if int(result.get("requests", {}).get("failed", 0)):
        return False
    if result.get("scored_physical_prefix_reuse", {}).get("valid") is not True:
        return False
    if result.get("event_barrier", {}).get("valid") is not True:
        return False
    if result.get("server_process_identity", {}).get("valid") is not True:
        return False
    comparison = result.get("common_execution_comparison", {})
    if isinstance(comparison, dict) and comparison.get("reference") is not None:
        if (
            comparison.get("comparison_executed") is not True
            or comparison.get("contract_match") is not True
        ):
            return False
    output = result.get("output_qualification", {})
    if output.get("required") is True and output.get("valid") is not True:
        return False
    tier = result.get("tier_pressure_qualification")
    return not isinstance(tier, dict) or tier.get("valid") is True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--arm",
        choices=tuple(BENCHMARK_ARMS),
        required=True,
        help="select one exact registry-owned benchmark arm",
    )
    parser.add_argument(
        "--logical-block-bytes",
        type=int,
        required=True,
        help="calibrated bytes for one complete logical KV block across groups",
    )
    parser.add_argument("--reference-result", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="saver-model")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--live-progress", action="store_true")
    parser.add_argument(
        "--enable-streaming",
        action="store_true",
        help=(
            "allow single-request KV streaming when its prompt and output "
            "exceed the GPU KV capacity"
        ),
    )
    args = parser.parse_args(argv)
    if args.logical_block_bytes <= 0:
        parser.error("--logical-block-bytes must be positive")
    if not 1 <= args.port <= 65_535:
        parser.error("--port must be in [1, 65535]")
    if not 0.0 < args.gpu_memory_utilization <= 1.0:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    return args


def main() -> int:
    result = run(parse_args())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if native_result_succeeded(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
