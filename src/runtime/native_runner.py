"""Single native runner for canonical DDL-SAVER workloads."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from src.runtime.adaptive_metrics import (
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
    resolve_canonical_request_id,
)
from src.runtime.adaptive_trace import load_trace
from src.runtime.competition_metrics import (
    assess_regret2_replay,
    compare_offline_replays,
    summarize_gpu_apc_hooks,
    summarize_request_performance,
)
from src.runtime.prefix_reuse_metrics import (
    OfflineReplayConfig,
    replay_policies,
)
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
    for name in ("vllm", "torch"):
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
    )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": packages,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else "unavailable",
    }


def build_server_command(
    args: argparse.Namespace,
    *,
    metrics_dir: Path,
    run_id: str,
) -> list[str]:
    extra_config = {
        "spec_name": "SAVEROffloadingSpec",
        "spec_module_path": "src.integration.vllm.offloading.spec",
        "cpu_bytes_to_use": int(args.cpu_gb * 1024**3),
        "ssd_bytes_to_use": int(args.ssd_gb * 1024**3),
        "ssd_root": str(args.ssd_root),
        "ssd_persistence_mode": "run",
        "ssd_backing_mode": "deferred",
        "ssd_last_copy_admission": bool(args.ssd_last_copy_admission),
        "promotion_destructive_threshold_blocks": int(
            args.promotion_destructive_threshold_blocks
        ),
        "store_admission_mode": args.store_admission_mode,
        "policy_mode": args.policy,
        "prefix_closure_mode": str(args.prefix_closure_mode),
        "regret2_selection_semantics": args.regret2_selection_semantics,
        "regret2_loss_semantics": args.regret2_loss_semantics,
        "regret2_third_expert_prior": float(
            args.regret2_third_expert_prior
        ),
        "regret2_hot_path_profiling": bool(
            args.regret2_hot_path_profiling
        ),
        "expected_recovery_mode": str(args.expected_recovery_mode),
        "expected_recovery_direct_tiers": list(
            args.expected_recovery_direct_tiers
        ),
        "expected_recovery_direct_pareto": bool(
            args.expected_recovery_direct_pareto
        ),
        "expected_recovery_online_risk_budget": float(
            args.expected_recovery_online_risk_budget
        ),
        "expected_recovery_online_planner": str(
            args.expected_recovery_online_planner
        ),
        "expected_recovery_shadow": args.expected_recovery_mode == "shadow",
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
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--block-size",
        str(args.block_size),
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-request-id-headers",
        "--kv-transfer-config",
        json.dumps(transfer_config, separators=(",", ":")),
    ]
    if args.gpu_blocks is not None:
        command.extend(["--num-gpu-blocks-override", str(args.gpu_blocks)])
    for value in args.server_arg:
        command.append(value)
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
        and args.max_model_len > args.gpu_blocks * args.block_size
    ):
        raise ValueError(
            f"max model length {args.max_model_len} exceeds the "
            f"{args.gpu_blocks * args.block_size}-token GPU cache geometry"
        )


def _wait_for_server(proc: subprocess.Popen, host: str, port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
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
        "prompt": request["prompt"],
        "max_tokens": int(request["output_tokens"]),
        "temperature": 0.0,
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
    try:
        async with session.post(
            url,
            json=body,
            headers={"X-Request-Id": str(request["request_id"])},
        ) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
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
                            finish_reason = str(choice.get("finish_reason") or finish_reason)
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
    except Exception as exc:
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
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    import aiohttp

    offsets = arrival_offsets(requests, manifest, args.request_rate)
    started = time.monotonic()
    semaphore = asyncio.Semaphore(args.max_concurrency)
    results: list[dict[str, Any] | None] = [None] * len(requests)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    offset_by_id = {
        str(request["request_id"]): index for index, request in enumerate(requests)
    }
    terminal = {
        str(request["request_id"]): asyncio.Event() for request in requests
    }
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def dispatch(index: int, phase_started: float, phase_base: float) -> None:
            deadline = phase_started + offsets[index] - phase_base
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
            dependency = (
                results[offset_by_id[dependency_id]]
                if dependency_id
                else None
            )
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
                async with semaphore:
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
            results[index] = result
            terminal[request_id].set()

        phase_groups: list[list[int]] = []
        for index, request in enumerate(requests):
            if (
                not phase_groups
                or requests[phase_groups[-1][0]]["phase"] != request["phase"]
            ):
                phase_groups.append([])
            phase_groups[-1].append(index)
        for phase_index, indices in enumerate(phase_groups):
            phase_started = time.monotonic()
            phase_base = offsets[indices[0]]
            await asyncio.gather(
                *(dispatch(index, phase_started, phase_base) for index in indices)
            )
            for index in indices:
                assert results[index] is not None
                results[index]["phase_index"] = phase_index
    return [result for result in results if result is not None]


def materialized_reuse_boundaries(
    requests: list[dict[str, Any]],
    results: list[dict[str, Any]],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    """Include a completed dependency's generated continuation in reuse LCP."""
    request_by_id = {str(row["request_id"]): row for row in requests}
    result_by_id = {str(row["request_id"]): row for row in results}
    measured: list[dict[str, Any]] = []
    for request in requests:
        row = dict(request)
        dependency_id = str(
            request.get("depends_on_request_id")
            or request.get("parent_request_id")
            or ""
        )
        dependency = request_by_id.get(dependency_id)
        dependency_result = result_by_id.get(dependency_id)
        if dependency is not None and dependency_result is not None:
            materialized = tokenizer.encode(
                str(dependency["prompt"]) + str(dependency_result.get("text") or ""),
                add_special_tokens=False,
            )
            prompt = tokenizer.encode(str(request["prompt"]), add_special_tokens=False)
            lcp = 0
            for left, right in zip(materialized, prompt):
                if left != right:
                    break
                lcp += 1
            block_tokens = int(request["block_tokens"])
            row["eligible_reuse_tokens"] = max(
                int(request["eligible_reuse_tokens"]),
                lcp // block_tokens * block_tokens,
            )
        measured.append(row)
    return measured


def _model_for_request(args: argparse.Namespace, request: dict[str, Any]) -> str | None:
    route = str(request.get("model_route") or "")
    route_map = dict(
        value.split("=", 1) for value in getattr(args, "model_route", ())
    )
    if route in route_map:
        return route_map[route]
    if route in {"", "model-a"}:
        return args.served_model_name
    return None


def _prompt_token_ids(model_path: Path, prompt: str) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    return list(tokenizer.encode(prompt, add_special_tokens=False))


async def run_output_probe(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
    measured_results: list[dict[str, Any]],
    manifest: dict[str, Any],
    target_selection: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compare one measured target with its selected GPU reference."""
    probe = manifest.get("output_probe")
    if not isinstance(probe, dict) or probe.get("required") is not True:
        return None
    if isinstance(target_selection, dict) and target_selection.get("error"):
        return target_selection
    by_id = {str(row["request_id"]): row for row in measured_results}
    target_id = str(
        (target_selection or {}).get("target_request_id")
        or probe.get("target_request_id")
        or ""
    )
    target = next(
        (request for request in requests if str(request["request_id"]) == target_id),
        None,
    )
    if target is None:
        return {"target_request_id": target_id or None, "error": "probe_target_missing"}
    measured_target = by_id.get(target_id)
    if not isinstance(measured_target, dict) or measured_target.get("success") is not True:
        return {
            "target_request_id": target_id,
            "error": "measured_probe_target_failed",
        }
    cached_tokens = measured_target.get("cached_tokens")
    if not isinstance(cached_tokens, int) or cached_tokens <= 0:
        return {"target_request_id": target_id, "error": "target_cache_boundary_missing"}
    output_oracle_dir = getattr(args, "output_oracle_dir", None)
    if output_oracle_dir is None and getattr(args, "active_kv_streaming", False):
        return {
            "target_request_id": target_id,
            "comparison_mode": "measured_target_vs_inherited_gpu_reference",
            "error": "output_oracle_dir_required",
        }
    if output_oracle_dir is not None:
        oracle_rows = [
            json.loads(line)
            for line in (output_oracle_dir / "requests.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        oracle_result = json.loads(
            (output_oracle_dir / "result.json").read_text(encoding="utf-8")
        )
        oracle_target = next(
            (
                row
                for row in oracle_rows
                if str(row.get("request_id") or "") == target_id
            ),
            {},
        )
        oracle_physical_target = next(
            (
                row
                for row in oracle_result.get("physical_prefix_reuse", {}).get(
                    "per_request", []
                )
                if str(row.get("request_id") or "") == target_id
            ),
            {},
        )
        return {
            "target_request_id": target_id,
            "expected_source": probe.get("expected_source"),
            "comparison_mode": "measured_target_vs_inherited_gpu_reference",
            "measured_target": {
                **{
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
                "block_tokens": int(target["block_tokens"]),
            },
            "reference_target": oracle_target,
            "reference_physical_target": oracle_physical_target,
            "output_oracle_dir": str(output_oracle_dir),
        }

    model = _model_for_request(args, target)
    if model is None:
        return {"target_request_id": target_id, "error": "model_route_unmapped"}
    prompt_token_ids = _prompt_token_ids(args.model_path, str(target["prompt"]))
    if len(prompt_token_ids) != int(target["prompt_tokens"]):
        return {"target_request_id": target_id, "error": "probe_prompt_token_mismatch"}

    prime_source = target
    if target.get("scenario") in {
        "active_kv_parent_chain",
        "active_kv_shared_branch",
        "active_kv_tier_growing",
    }:
        parent_id = str(target.get("parent_request_id") or "")
        prime_source = next(
            (
                request
                for request in requests
                if str(request["request_id"]) == parent_id
            ),
            target,
        )
    prime_token_ids = _prompt_token_ids(
        args.model_path, str(prime_source["prompt"])
    )
    if len(prime_token_ids) != int(prime_source["prompt_tokens"]):
        return {"target_request_id": target_id, "error": "probe_prompt_token_mismatch"}

    import aiohttp

    salt = f"saver-output-reference:{manifest.get('point_id', 'point')}:{target_id}"
    prime = dict(prime_source)
    prime.update(
        {
            "request_id": f"probe-prime-{target_id}",
            "prompt": prime_token_ids,
            "prompt_tokens": len(prime_token_ids),
            # The cold request is the semantic oracle, not merely a cache
            # warmer.  Generate the full target length so a later GPU-local
            # divergence cannot be misattributed to an external KV load.
            "output_tokens": int(target["output_tokens"]),
            "cache_salt": salt,
        }
    )
    reference = dict(target)
    reference.update(
        {
            "request_id": f"probe-reference-{target_id}",
            "prompt": prompt_token_ids,
            "cache_salt": salt,
        }
    )
    probe_requests = [prime, reference]
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    rows = []
    try:
        reset_succeeded = _reset_gpu_prefix_cache(args)
    except OSError as exc:
        return {
            "target_request_id": target_id,
            "comparison_mode": (
                "measured_target_vs_same_boundary_gpu_reference"
            ),
            "error": "gpu_prefix_cache_reset_failed",
            "reset_error": f"{type(exc).__name__}: {exc}",
        }
    if reset_succeeded is not True:
        return {
            "target_request_id": target_id,
            "comparison_mode": (
                "measured_target_vs_same_boundary_gpu_reference"
            ),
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
        "target_request_id": target_id,
        "expected_source": probe.get("expected_source"),
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
        "reference_boundary_tokens": cached_tokens,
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


def _reset_gpu_prefix_cache(args: argparse.Namespace) -> bool:
    request = urllib.request.Request(
        f"http://{args.host}:{args.port}/reset_prefix_cache",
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


async def run_output_isolation(
    args: argparse.Namespace,
    requests: list[dict[str, Any]],
    probe_run: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Isolate text mismatches or a same-shape cached-boundary mismatch."""
    if not isinstance(probe_run, dict):
        return None
    if probe_run.get("comparison_mode") == (
        "measured_target_vs_inherited_gpu_reference"
    ):
        return None
    measured = probe_run.get("measured_target", {})
    reference_rows = probe_run.get("reference_rows", [])
    reference = reference_rows[1] if len(reference_rows) == 2 else {}
    text_mismatch = measured.get("text") != reference.get("text")
    boundary_mismatch = (
        measured.get("text") == reference.get("text")
        and measured.get("prompt_tokens") == reference.get("prompt_tokens")
        and measured.get("output_tokens") == reference.get("output_tokens")
        and isinstance(measured.get("cached_tokens"), int)
        and measured.get("cached_tokens", 0) > 0
        and isinstance(reference.get("cached_tokens"), int)
        and reference.get("cached_tokens", 0) > 0
        and measured.get("cached_tokens") != reference.get("cached_tokens")
    )
    if not text_mismatch and not boundary_mismatch:
        return None
    target_id = str(probe_run.get("target_request_id") or "")
    request_by_id = {
        str(request["request_id"]): request for request in requests
    }
    target = request_by_id.get(target_id)
    if target is None:
        return None
    model = _model_for_request(args, target)
    if model is None:
        return None

    import aiohttp

    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    if text_mismatch:
        item = dict(target)
        item.update(
            {
                "request_id": f"probe-external-{target_id}",
                "prompt": _prompt_token_ids(
                    args.model_path, str(target["prompt"])
                ),
            }
        )
        item.pop("cache_salt", None)
        _reset_gpu_prefix_cache(args)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            row = await _completion(
                session,
                url=f"http://{args.host}:{args.port}/v1/completions",
                model=model,
                request=item,
            )
        return {
            "comparison_mode": (
                "singleton_external_vs_same_boundary_gpu_reference"
            ),
            "expected_source": probe_run.get("expected_source"),
            "expected_cached_tokens": measured.get("cached_tokens"),
            "external_row": row,
            "gpu_reference": reference,
            "target_matches_gpu_reference": (
                row.get("text") == reference.get("text")
            ),
        }

    root = target
    root_child = None
    while root.get("parent_request_id"):
        root_child = root
        root = request_by_id[str(root["parent_request_id"])]
    model = _model_for_request(args, root)
    if model is None:
        return None
    block_tokens = int(root.get("block_tokens") or args.block_size)
    if root_child is None:
        # An independent-root trace still has a well-defined complete-block
        # boundary.  Synthesize the cold prime from that boundary instead of
        # requiring a materialized parent/child edge solely for qualification.
        child_token_ids = _prompt_token_ids(
            args.model_path, str(target["prompt"])
        )
        root_length = len(child_token_ids) // block_tokens * block_tokens
        if root_length <= 0 or root_length >= len(child_token_ids):
            return None
        root_token_ids = child_token_ids[:root_length]
        root_child = target
    else:
        root_token_ids = _prompt_token_ids(
            args.model_path, str(root["prompt"])
        )
        child_token_ids = _prompt_token_ids(
            args.model_path, str(root_child["prompt"])
        )
        root_length = len(root_token_ids)
    root_cache_boundary = root_length // block_tokens * block_tokens
    assert child_token_ids[:root_length] == root_token_ids
    probe_token_ids = child_token_ids[: root_length + 1]
    assert len(probe_token_ids) == root_length + 1
    root_id = str(root["request_id"])
    external = dict(root_child)
    external.update(
        {
            "request_id": f"probe-root-external-{target_id}-{root_id}",
            "prompt": probe_token_ids,
            "prompt_tokens": len(probe_token_ids),
            "output_tokens": int(root["output_tokens"]),
        }
    )
    external.pop("cache_salt", None)
    salt = f"saver-output-isolation:{target_id}:{root_id}"
    prime = dict(root)
    prime.update(
        {
            "request_id": f"probe-root-prime-{target_id}-{root_id}",
            "prompt": root_token_ids,
            "prompt_tokens": root_length,
            "output_tokens": 1,
            "cache_salt": salt,
        }
    )
    reference_item = dict(root_child)
    reference_item.update(
        {
            "request_id": f"probe-root-reference-{target_id}-{root_id}",
            "prompt": probe_token_ids,
            "prompt_tokens": len(probe_token_ids),
            "output_tokens": int(root["output_tokens"]),
            "cache_salt": salt,
        }
    )
    _reset_gpu_prefix_cache(args)

    rows = []
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for item in (external, prime, reference_item):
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
        "comparison_mode": "cold_root_external_vs_same_boundary_gpu_reference",
        "target_request_id": target_id,
        "root_request_id": root_id,
        "expected_cached_tokens": root_cache_boundary,
        "external_row": rows[0] if rows else {},
        "prime_row": rows[1] if len(rows) > 1 else {},
        "gpu_reference": rows[2] if len(rows) > 2 else {},
    }


def qualify_output_isolation(
    isolation: dict[str, Any] | None,
    saver_metrics: dict[str, Any],
) -> dict[str, Any] | None:
    """Qualify an isolation result without changing diagnostic semantics."""
    if isolation is None:
        return None
    external_row = isolation.get("external_row", {})
    prime = isolation.get("prime_row", {})
    reference = isolation.get("gpu_reference", {})
    request_ids = {
        str(row.get("request_id") or "")
        for row in (external_row, prime, reference)
        if row.get("request_id")
    }
    sources_by_request: dict[str, set[str]] = {}
    external = saver_metrics.get("external_gpu_loads", {})
    telemetry_valid = isinstance(external, dict) and external.get("valid") is True
    if telemetry_valid:
        for signature in external.get("completed_request_signatures", []):
            request_id = resolve_canonical_request_id(
                str(signature.get("request_id") or ""), request_ids
            )
            if request_id is None:
                continue
            sources_by_request.setdefault(request_id, set()).update(
                str(item["source"])
                for item in signature.get("key_sources", [])
                if isinstance(item, dict)
                and item.get("source") in {"cpu_primary", "ssd_promotion"}
            )
    external_sources = sources_by_request.get(
        str(external_row.get("request_id") or ""), set()
    )
    prime_sources = sources_by_request.get(
        str(prime.get("request_id") or ""), set()
    )
    reference_sources = sources_by_request.get(
        str(reference.get("request_id") or ""), set()
    )
    if isolation.get("comparison_mode") != (
        "cold_root_external_vs_same_boundary_gpu_reference"
    ):
        expected_cached_tokens = isolation.get("expected_cached_tokens")
        boundary_qualified = (
            external_row.get("success") is True
            and reference.get("success") is True
            and external_row.get("cached_tokens") == expected_cached_tokens
            and reference.get("cached_tokens") == expected_cached_tokens
            and external_row.get("prompt_tokens")
            == reference.get("prompt_tokens")
            and external_row.get("output_tokens")
            == reference.get("output_tokens")
        )
        expected_source = isolation.get("expected_source")
        if expected_source == "gpu_local":
            source_qualified = not external_sources and int(
                external_row.get("cached_tokens", 0) or 0
            ) > 0
        elif expected_source == "any_reused":
            source_qualified = int(
                external_row.get("cached_tokens", 0) or 0
            ) > 0
        elif expected_source == "any_external":
            source_qualified = bool(external_sources)
        else:
            source_qualified = expected_source in external_sources
        return {
            **isolation,
            "observed_external_sources": sorted(external_sources),
            "observed_reference_sources": sorted(reference_sources),
            "telemetry_valid": telemetry_valid,
            "boundary_qualified": boundary_qualified,
            "source_qualified": source_qualified,
            "valid": (
                isolation.get("target_matches_gpu_reference") is True
                and telemetry_valid
                and boundary_qualified
                and source_qualified
                and not reference_sources
            ),
        }

    boundary_qualified = (
        external_row.get("success") is True
        and prime.get("success") is True
        and reference.get("success") is True
        and prime.get("cached_tokens") == 0
        and external_row.get("cached_tokens")
        == isolation.get("expected_cached_tokens")
        and reference.get("cached_tokens")
        == isolation.get("expected_cached_tokens")
        and external_row.get("prompt_tokens") == reference.get("prompt_tokens")
        and external_row.get("output_tokens") == reference.get("output_tokens")
        and external_row.get("text") == reference.get("text")
    )
    source_qualified = bool(external_sources)
    return {
        **isolation,
        "observed_external_sources": sorted(external_sources),
        "observed_prime_sources": sorted(prime_sources),
        "observed_reference_sources": sorted(reference_sources),
        "telemetry_valid": telemetry_valid,
        "boundary_qualified": boundary_qualified,
        "source_qualified": source_qualified,
        "valid": (
            telemetry_valid
            and boundary_qualified
            and source_qualified
            and not prime_sources
            and not reference_sources
        ),
    }


def arrival_offsets(
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
    request_rate: float | None,
) -> list[float]:
    manifest_rate = float(manifest["arrival_process"]["request_rate"])
    offered_rate = manifest_rate if request_rate is None else request_rate
    if offered_rate <= 0:
        raise ValueError("request rate must be positive")
    scale = manifest_rate / offered_rate
    return [float(row["arrival_offset_ms"]) * scale / 1000.0 for row in requests]


def override_output_probe(manifest: dict[str, Any], args: argparse.Namespace) -> None:
    if args.output_probe_request_id is None and args.output_probe_source is None:
        return
    probe = dict(manifest["output_probe"])
    if args.output_probe_request_id is not None:
        probe["target_request_id"] = args.output_probe_request_id
    elif args.output_probe_source is not None:
        probe.pop("target_request_id", None)
    if args.output_probe_source is not None:
        probe["expected_source"] = args.output_probe_source
    probe["required"] = True
    manifest["output_probe"] = probe


def select_output_probe_target(
    manifest: dict[str, Any],
    requests: list[dict[str, Any]],
    measured_results: list[dict[str, Any]],
    saver_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Resolve a scored, successful measured target before issuing the probe."""
    probe = manifest.get("output_probe")
    if not isinstance(probe, dict) or probe.get("required") is not True:
        return {}
    score_phases = {str(phase) for phase in manifest.get("score_phases") or ()}
    request_by_id = {
        str(request["request_id"]): request for request in requests
    }
    capacity_contract = manifest.get("capacity_experiment")
    scored_request_ids = (
        {
            str(request_id)
            for request_id in capacity_contract.get("score_request_ids", ())
        }
        if isinstance(capacity_contract, dict)
        else set()
    )
    configured_id = str(probe.get("target_request_id") or "")
    if configured_id:
        target = request_by_id.get(configured_id)
        if target is None:
            return {"target_request_id": configured_id, "error": "probe_target_missing"}
        if scored_request_ids and configured_id not in scored_request_ids:
            return {
                "target_request_id": configured_id,
                "error": "probe_target_not_scored",
            }
        if str(target.get("phase") or "") not in score_phases:
            return {
                "target_request_id": configured_id,
                "error": "probe_target_not_in_score_phase",
            }
        return {"target_request_id": configured_id}

    successful = {
        str(row.get("request_id") or ""): row
        for row in measured_results
        if row.get("success") is True
    }
    external = saver_metrics.get("external_gpu_loads", {})
    sources_by_request: dict[str, set[str]] = {}
    if isinstance(external, dict) and external.get("valid") is True:
        for signature in external.get("completed_request_signatures", []):
            request_id = resolve_canonical_request_id(
                str(signature.get("request_id") or ""), set(successful)
            )
            if request_id is None:
                continue
            sources_by_request.setdefault(request_id, set()).update(
                str(item["source"])
                for item in signature.get("key_sources", [])
                if isinstance(item, dict)
                and item.get("source") in {"cpu_primary", "ssd_promotion"}
            )

    expected_source = str(probe.get("expected_source") or "")
    for request in requests:
        request_id = str(request["request_id"])
        if str(request.get("phase") or "") not in score_phases:
            continue
        if scored_request_ids and request_id not in scored_request_ids:
            continue
        measured = successful.get(request_id)
        if measured is None:
            continue
        sources = sources_by_request.get(request_id, set())
        cached = isinstance(measured.get("cached_tokens"), int) and int(
            measured["cached_tokens"]
        ) > 0
        if not cached:
            continue
        observed = (
            (expected_source == "gpu_local" and not sources)
            or expected_source == "any_reused"
            or (expected_source == "any_external" and bool(sources))
            or expected_source in sources
        )
        if observed:
            return {"target_request_id": request_id}
    return {"target_request_id": None, "error": "probe_source_target_not_observed"}


def _read_reference(path: Path) -> dict[str, str]:
    if path.is_dir():
        path = path / "requests.jsonl"
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {str(row["request_id"]): str(row["text"]) for row in rows}


def compare_outputs(
    results: list[dict[str, Any]],
    reference_path: Path | None,
    current_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if reference_path is None:
        return {"reference": None, "matching_requests": None, "all_match": None}
    contract_match: bool | None = None
    if current_contract is not None:
        result_path = reference_path / "result.json" if reference_path.is_dir() else None
        if result_path is None or not result_path.exists():
            contract_match = False
        else:
            reference_summary = json.loads(result_path.read_text(encoding="utf-8"))
            contract_match = reference_summary.get("run_contract") == current_contract
        if not contract_match:
            return {
                "reference": str(reference_path),
                "matching_requests": 0,
                "all_match": False,
                "contract_match": False,
                "diagnostic_only": True,
            }
    reference = _read_reference(reference_path)
    matching = 0
    for result in results:
        matches = reference.get(result["request_id"]) == result["text"]
        result["cross_run_text_match"] = matches
        result["reference_match"] = matches
        if matches:
            matching += 1
    return {
        "reference": str(reference_path),
        "matching_requests": matching,
        "all_match": matching == len(results) == len(reference),
        "contract_match": contract_match,
        "diagnostic_only": True,
    }


def build_run_contract(
    args: argparse.Namespace,
    trace_path: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    contract = {
        "trace_path": str(trace_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_point_id": str(manifest.get("point_id") or ""),
        "model_path": str(args.model_path.resolve()),
        "request_rate": float(
            manifest["arrival_process"]["request_rate"]
            if args.request_rate is None
            else args.request_rate
        ),
        "gpu_blocks": args.gpu_blocks,
        "cpu_gb": float(args.cpu_gb),
        "ssd_gb": float(args.ssd_gb),
        "block_size": int(args.block_size),
        "add_special_tokens": False,
        "max_model_len": int(args.max_model_len),
        "max_concurrency": int(args.max_concurrency),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "served_model_name": str(args.served_model_name),
        "model_route": list(getattr(args, "model_route", ())),
        "server_arg": list(args.server_arg),
        "store_admission_mode": str(args.store_admission_mode),
        "regret2_selection_semantics": str(
            args.regret2_selection_semantics
        ),
        "regret2_loss_semantics": str(args.regret2_loss_semantics),
        "regret2_third_expert_prior": float(
            args.regret2_third_expert_prior
        ),
        "ssd_last_copy_admission": bool(args.ssd_last_copy_admission),
        "promotion_destructive_threshold_blocks": int(
            args.promotion_destructive_threshold_blocks
        ),
        "expected_recovery_mode": str(args.expected_recovery_mode),
        "expected_recovery_direct_tiers": list(
            args.expected_recovery_direct_tiers
        ),
        "expected_recovery_direct_pareto": bool(
            args.expected_recovery_direct_pareto
        ),
        "expected_recovery_online_risk_budget": float(
            args.expected_recovery_online_risk_budget
        ),
        "expected_recovery_online_planner": str(
            args.expected_recovery_online_planner
        ),
    }
    if args.active_kv_streaming or args.active_kv_scratch_blocks:
        contract.update(
            {
                "active_kv_streaming": bool(args.active_kv_streaming),
                "active_kv_scratch_blocks": int(args.active_kv_scratch_blocks),
            }
        )
    if getattr(args, "allow_gpu_capacity_failure", False):
        contract["allow_gpu_capacity_failure"] = True
    return contract


def run_offline_replay(
    trace_path: Path,
    *,
    manifest_path: Path | None = None,
    event_path: Path | None = None,
    policies: tuple[str, ...] = (
        "lru",
        "last-copy",
        "current-chain",
        "regret2",
        "oracle",
    ),
    gpu_blocks: int = 160,
    cpu_blocks: int = 192,
    ssd_blocks: int = 224,
) -> dict[str, Any]:
    """Replay an emitted event stream without starting vLLM."""
    from src.runtime.adaptive_trace import build_event_stream, load_event_stream

    requests, manifest = load_trace(trace_path, manifest_path)
    events = load_event_stream(
        event_path,
        trace_path=trace_path,
        manifest=manifest,
    )
    if not events:
        events = build_event_stream(
            requests,
            block_tokens=int(manifest.get("block_tokens", 16)),
        )
    replay_results = replay_policies(
        events,
        policies=policies,
        config=OfflineReplayConfig(
            gpu_blocks=gpu_blocks,
            cpu_blocks=cpu_blocks,
            ssd_blocks=ssd_blocks,
        ),
        scored_windows=manifest.get("scored_windows"),
    )
    comparison = compare_offline_replays(replay_results)
    return {
        "schema_version": "saver.regret2-offline-run.v1",
        "trace": str(trace_path.resolve()),
        "event_count": len(events),
        "request_count": len(requests),
        "policies": replay_results,
        "comparison": comparison,
        "regret2_assessment": assess_regret2_replay(replay_results),
    }


def evaluate_tier_pressure_qualification(
    manifest: dict[str, Any],
    requests: list[dict[str, Any]],
    saver_metrics: dict[str, Any],
) -> dict[str, Any] | None:
    contract = manifest.get("resource_pool", {}).get("tier_pressure_contract")
    if not isinstance(contract, dict):
        return None
    expected_zones = contract.get("expected_zone_by_phase", {})
    request_phases = {str(request.get("phase") or "") for request in requests}
    expected_sources = {
        str(phase): (
            "ssd_promotion"
            if zone == "ssd"
            else "cpu_primary" if zone == "cpu" else None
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
        and physical_qualification.get(
            "recall_requires_completed_external_load"
        )
        is True
    )
    external = saver_metrics.get("external_gpu_loads")
    external_valid = isinstance(external, dict) and external.get("valid") is True
    signatures = external.get("completed_request_signatures", []) if external_valid else []
    observed_by_phase: dict[str, set[str]] = {phase: set() for phase in expected_sources}
    completed_external_recall_ids: set[str] = set()
    for signature in signatures:
        request_id = resolve_canonical_request_id(
            str(signature.get("request_id") or ""), canonical_ids
        )
        if request_id is None:
            continue
        key_sources = signature.get("key_sources", [])
        phase = phase_by_id[request_id]
        # completed_request_signatures already contains only successful,
        # complete physical KV-group loads from the metrics reducer.
        if phase in expected_sources:
            completed_external_recall_ids.add(request_id)
        expected = expected_sources.get(phase)
        if phase in expected_sources and (
            expected is None
            or any(
                isinstance(source, dict) and source.get("source") == expected
                for source in key_sources
            )
        ):
            observed_by_phase[phase].add(request_id)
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
    if cpu_store_count <= 0:
        invalid_reasons.append("cpu_store_not_observed")
    if store_count <= 0:
        invalid_reasons.append("ssd_store_not_observed")
    if store_overlap <= 0:
        invalid_reasons.append("cpu_ssd_store_path_not_observed")
    if require_recall_external and not completed_external_recall_ids:
        invalid_reasons.append("recall_completed_external_load_not_observed")
    return {
        "schema_version": "saver.tier-pressure-qualification.v1",
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "nominal_contract": contract,
        "observed_geometry": geometry,
        "cpu_store_complete_count": cpu_store_count,
        "ssd_store_complete_count": store_count,
        "cpu_ssd_store_overlap_key_blocks": store_overlap,
        "ssd_recall_request_ids": ssd_recall_ids,
        "completed_external_recall_request_ids": sorted(
            completed_external_recall_ids
        ),
        "observed_request_ids_by_phase": {
            phase: sorted(request_ids)
            for phase, request_ids in observed_by_phase.items()
        },
    }


def _build_inherited_output_qualification(
    manifest: dict[str, Any],
    probe_run: dict[str, Any],
    saver_metrics: dict[str, Any],
) -> dict[str, Any]:
    probe = manifest["output_probe"]
    invalid_reasons: list[str] = []
    if probe_run.get("error"):
        invalid_reasons.append("probe_request_failed")
    measured = probe_run.get("measured_target", {})
    reference = probe_run.get("reference_target", {})
    physical = probe_run.get("reference_physical_target", {})
    target_id = str(probe_run.get("target_request_id") or "")
    if measured.get("success") is not True:
        invalid_reasons.append("measured_target_failed")
    if reference.get("success") is not True:
        invalid_reasons.append("gpu_reference_target_failed")
    if (
        str(measured.get("request_id") or "") != target_id
        or str(reference.get("request_id") or "") != target_id
    ):
        invalid_reasons.append("gpu_reference_target_id_mismatch")

    reference_cached = reference.get("cached_tokens")
    measured_cached = measured.get("cached_tokens")
    if not isinstance(reference_cached, int) or reference_cached <= 0:
        invalid_reasons.append("gpu_reference_not_cached")
    if (
        physical.get("valid") is not True
        or str(physical.get("request_id") or "") != target_id
        or physical.get("external_tokens") != 0
        or physical.get("gpu_local_prefix_tokens") != reference_cached
    ):
        invalid_reasons.append("gpu_reference_not_gpu_resident")
    if measured_cached != reference_cached:
        invalid_reasons.append("gpu_reference_cache_boundary_mismatch")

    target_matches_reference = (
        str(reference.get("request_id") or "") == target_id
        and reference.get("text") == measured.get("text")
        and reference.get("prompt_tokens") == measured.get("prompt_tokens")
        and reference.get("output_tokens") == measured.get("output_tokens")
    )
    if not target_matches_reference:
        invalid_reasons.append("target_output_mismatch")

    active_signature: dict[str, Any] | None = None
    resident_signatures: list[dict[str, Any]] = []
    if probe.get("expected_source") == "active_cpu_stream":
        active = saver_metrics.get("active_kv_streaming", {})
        if isinstance(active, dict) and active.get("valid") is True:
            active_signature = next(
                (
                    signature
                    for signature in active.get(
                        "completed_request_signatures", []
                    )
                    if resolve_canonical_request_id(
                        str(signature.get("request_id") or ""), {target_id}
                    )
                    == target_id
                ),
                None,
            )
            block_tokens = int(measured.get("block_tokens", 0) or 0)
            source_blocks = (
                measured_cached // block_tokens
                if isinstance(measured_cached, int) and block_tokens > 0
                else -1
            )
            if (
                active_signature is None
                or active_signature.get("success") is not True
                or not isinstance(measured_cached, int)
                or block_tokens <= 0
                or measured_cached % block_tokens
                or active_signature.get("source_blocks") != source_blocks
                or int(active_signature.get("completed_layers", 0) or 0) <= 0
                or int(active_signature.get("h2d_bytes", 0) or 0) <= 0
            ):
                active_signature = None

        external = saver_metrics.get("external_gpu_loads", {})
        if isinstance(external, dict) and external.get("valid") is True:
            resident_signatures = [
                signature
                for signature in external.get("completed_request_signatures", [])
                if resolve_canonical_request_id(
                    str(signature.get("request_id") or ""), {target_id}
                )
                == target_id
            ]
        resident_sources = [
            item
            for signature in resident_signatures
            for item in signature.get("key_sources", [])
            if isinstance(item, dict)
        ]
        resident_positions = {
            int(item["logical_position"])
            for item in resident_sources
            if isinstance(item.get("logical_position"), int)
        }
        block_tokens = int(measured.get("block_tokens", 0) or 0)
        resident_complete = (
            bool(resident_signatures)
            and all(
                signature.get("position_scope") == "full_prefix"
                for signature in resident_signatures
            )
            and all(item.get("source") == "cpu_primary" for item in resident_sources)
            and isinstance(measured_cached, int)
            and len(resident_positions) * block_tokens == measured_cached
        )
        if active_signature is None and not resident_complete:
            invalid_reasons.append("active_streaming_target_not_completed")

    return {
        "required": True,
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "contract": probe,
        "target_request_id": target_id,
        "reference_cached_tokens": reference_cached,
        "target_matches_reference": target_matches_reference,
        "observed_target_sources": (
            ["active_cpu_stream"]
            if active_signature is not None
            else (["cpu_primary"] if resident_complete else [])
        ),
        "active_streaming_signature": active_signature,
        "resident_external_signatures": resident_signatures,
        "reference_physical_target": physical,
    }


def build_output_qualification(
    manifest: dict[str, Any],
    probe_run: dict[str, Any] | None = None,
    saver_metrics: dict[str, Any] | None = None,
    isolation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a measured target against its selected GPU reference."""
    probe = manifest.get("output_probe")
    required = isinstance(probe, dict) and probe.get("required") is True
    if not required:
        return {
            "required": False,
            "valid": True,
            "invalid_reasons": [],
            "contract": probe if isinstance(probe, dict) else None,
        }
    if (
        isinstance(probe_run, dict)
        and probe_run.get("comparison_mode")
        == "measured_target_vs_inherited_gpu_reference"
    ):
        return _build_inherited_output_qualification(
            manifest,
            probe_run,
            saver_metrics or {},
        )
    invalid_reasons: list[str] = []
    reference_rows = (
        probe_run.get("reference_rows", []) if isinstance(probe_run, dict) else []
    )
    measured_target = (
        probe_run.get("measured_target", {}) if isinstance(probe_run, dict) else {}
    )
    if len(reference_rows) != 2 or not all(
        row.get("success") is True for row in reference_rows
    ):
        invalid_reasons.append("probe_request_failed")
    if not isinstance(measured_target, dict) or measured_target.get("success") is not True:
        invalid_reasons.append("measured_target_failed")
        measured_target = {}
    prime = reference_rows[0] if reference_rows else {}
    reference = reference_rows[1] if len(reference_rows) > 1 else {}
    capacity_contract = manifest.get("capacity_experiment")
    fixed_precision_relative = (
        probe.get("qualification_mode") == "fixed_precision_relative"
        and isinstance(capacity_contract, dict)
        and capacity_contract.get("schema_version")
        == "saver.capacity-single-variable.v1"
        and capacity_contract.get("invariant_id")
        == "fixed-6-score-roots-equal-pressure-5-phases-v5"
    )
    if not isinstance(reference.get("cached_tokens"), int) or reference.get(
        "cached_tokens", 0
    ) <= 0:
        invalid_reasons.append("gpu_reference_not_cached")
    if reference_rows and reference_rows[0].get("cached_tokens") != 0:
        invalid_reasons.append("gpu_reference_prime_not_cold")
    if (
        isinstance(probe_run, dict)
        and "reference_boundary_tokens" in probe_run
        and reference.get("cached_tokens") != measured_target.get("cached_tokens")
    ):
        invalid_reasons.append("gpu_reference_cache_boundary_mismatch")
    output_fields = ("text", "prompt_tokens", "output_tokens")
    prime_matches_target = bool(prime) and bool(measured_target) and all(
        prime.get(field) == measured_target.get(field) for field in output_fields
    )
    prime_matches_reference = bool(prime) and bool(reference) and all(
        prime.get(field) == reference.get(field) for field in output_fields
    )
    target_output_matches_reference = (
        bool(measured_target)
        and bool(reference)
        and all(
            measured_target.get(field) == reference.get(field)
            for field in output_fields
        )
    )
    relative_target_matches_reference = (
        target_output_matches_reference
        and measured_target.get("cached_tokens") == reference.get("cached_tokens")
    )
    if fixed_precision_relative:
        if measured_target and reference and not relative_target_matches_reference:
            invalid_reasons.append("target_output_mismatch")
    else:
        if prime and measured_target and not prime_matches_target:
            invalid_reasons.append("target_output_mismatch")
        if prime and reference and not prime_matches_reference:
            invalid_reasons.append("gpu_reference_output_mismatch")

    source_by_request: dict[str, set[str]] = {}
    expected_source = probe.get("expected_source")
    external = (saver_metrics or {}).get("external_gpu_loads")
    if not isinstance(external, dict) or external.get("valid") is not True:
        invalid_reasons.append("external_load_telemetry_invalid")
    else:
        probe_ids = {
            str(row.get("request_id") or "")
            for row in (*reference_rows, measured_target)
            if row.get("request_id")
        }
        for signature in external.get("completed_request_signatures", []):
            request_id = resolve_canonical_request_id(
                str(signature.get("request_id") or ""), probe_ids
            )
            if request_id is None:
                continue
            source_by_request.setdefault(request_id, set()).update(
                str(item["source"])
                for item in signature.get("key_sources", [])
                if isinstance(item, dict)
                and item.get("source") in {"cpu_primary", "ssd_promotion"}
            )
        reference_sources = source_by_request.get(
            str(reference.get("request_id") or ""), set()
        )
        prime_sources = source_by_request.get(
            str(prime.get("request_id") or ""), set()
        )
        target_sources = source_by_request.get(
            str(measured_target.get("request_id") or ""), set()
        )
        if reference_sources:
            invalid_reasons.append("gpu_reference_used_external_load")
        if prime_sources:
            invalid_reasons.append("gpu_reference_prime_used_external_load")
        if expected_source == "gpu_local":
            if target_sources:
                invalid_reasons.append("gpu_target_used_external_load")
            if not isinstance(
                measured_target.get("cached_tokens"), int
            ) or measured_target.get("cached_tokens", 0) <= 0:
                invalid_reasons.append("gpu_target_not_cached")
        elif expected_source == "any_reused":
            if not target_sources and (
                not isinstance(measured_target.get("cached_tokens"), int)
                or measured_target.get("cached_tokens", 0) <= 0
            ):
                invalid_reasons.append("target_reuse_not_observed")
        elif expected_source == "any_external":
            if not target_sources:
                invalid_reasons.append("target_external_load_not_observed")
        else:
            if not target_sources:
                invalid_reasons.append("target_external_load_not_observed")
            if expected_source and expected_source not in target_sources:
                invalid_reasons.append("target_external_source_mismatch")
    if (
        invalid_reasons == ["gpu_reference_cache_boundary_mismatch"]
        and isolation is not None
        and isolation.get("comparison_mode")
        == "cold_root_external_vs_same_boundary_gpu_reference"
        and isolation.get("valid") is True
    ):
        invalid_reasons.clear()
    return {
        "required": True,
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "contract": probe if isinstance(probe, dict) else None,
        "target_request_id": (
            probe_run.get("target_request_id")
            if isinstance(probe_run, dict)
            else None
        ),
        "reference_cached_tokens": reference.get("cached_tokens"),
        "target_matches_reference": (
            relative_target_matches_reference
            if fixed_precision_relative
            else target_output_matches_reference
        ),
        "cold_prime_output_diagnostic": {
            "diagnostic_only": fixed_precision_relative,
            "matches_measured_target": prime_matches_target,
            "matches_gpu_reference": prime_matches_reference,
        },
        "observed_target_sources": sorted(
            source_by_request.get(
                str(measured_target.get("request_id") or ""), set()
            )
        ),
        "external_sources": {
            request_id: sorted(sources)
            for request_id, sources in source_by_request.items()
        },
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = output_dir / "events"
    metrics_dir.mkdir(exist_ok=True)
    args.ssd_root = (args.ssd_root or output_dir / "ssd").resolve()
    run_id = f"native-{time.time_ns()}"
    identity = git_identity()
    server_log = output_dir / "server.log"
    env = os.environ.copy()
    repo = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(
        {
            "SAVER_GIT_COMMIT": identity["commit"],
            "SAVER_GIT_DIRTY": "1" if identity["dirty"] else "0",
            "SAVER_MODEL_ID": str(args.model_path),
            "SAVER_SERVER_PORT": str(args.port),
            "VLLM_SERVER_DEV_MODE": "1",
        }
    )
    manifest_path = args.manifest or args.trace.with_name("manifest.json")
    requests, manifest = load_trace(args.trace, args.manifest)
    scored_windows = manifest.get("scored_windows")
    expected_recovery_scored_request_ids = (
        None
        if scored_windows is None
        else {
            str(request_id)
            for window in scored_windows
            if isinstance(window, dict) and window.get("score") is True
            for request_id in window.get("request_ids", ())
        }
    )
    override_output_probe(manifest, args)
    validate_native_geometry(args, requests)
    command = build_server_command(args, metrics_dir=metrics_dir, run_id=run_id)
    run_contract = build_run_contract(args, args.trace, manifest_path, manifest)
    resources: dict[str, Any] = {}
    resource_sampler: SystemMetricsSampler | None = None
    output_probe_run: dict[str, Any] | None = None
    output_isolation_run: dict[str, Any] | None = None
    measured_saver_metrics: dict[str, Any] = {}
    from src.integration.vllm.offloading.metrics import aggregate_metrics

    _ensure_server_port_free(args.host, args.port)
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
            _wait_for_server(proc, args.host, args.port, args.startup_timeout)
            resource_sampler = SystemMetricsSampler(
                proc.pid,
                interval_s=args.resource_sample_interval_s,
            )
            resource_sampler.start()
            results = asyncio.run(replay(args, requests, manifest))
            resources = resource_sampler.stop()
            resource_sampler = None
            time.sleep(0.15)
            measured_saver_metrics = aggregate_metrics(
                metrics_dir,
                run_id,
                expected_recovery_scored_request_ids=(
                    expected_recovery_scored_request_ids
                ),
            )
            probe_target = select_output_probe_target(
                manifest,
                requests,
                results,
                measured_saver_metrics,
            )
            if probe_target.get("target_request_id"):
                manifest["output_probe"]["target_request_id"] = probe_target[
                    "target_request_id"
                ]
            output_probe_run = asyncio.run(
                run_output_probe(
                    args,
                    requests,
                    results,
                    manifest,
                    probe_target,
                )
            )
            output_isolation_run = asyncio.run(
                run_output_isolation(args, requests, output_probe_run)
            )
            # A completion response can precede the scheduler's request-finish
            # callback by a short interval.  Let connector terminal events and
            # buffered metrics reach durable storage before stopping vLLM;
            # otherwise an otherwise successful output probe leaves a dangling
            # access in feedback-v2's transactional sidecar.
            time.sleep(0.15)
        finally:
            if resource_sampler is not None:
                resources = resource_sampler.stop()
            _stop_server(proc)

    output_comparison = compare_outputs(
        results, args.reference_result, run_contract if args.reference_result else None
    )
    probe_saver_metrics = aggregate_metrics(
        metrics_dir,
        run_id,
        expected_recovery_scored_request_ids=(
            expected_recovery_scored_request_ids
        ),
    )
    output_isolation_run = qualify_output_isolation(
        output_isolation_run, probe_saver_metrics
    )
    _write_jsonl(output_dir / "requests.jsonl", results)
    if output_probe_run is not None:
        _write_json(output_dir / "output-probe.json", output_probe_run)
    if output_isolation_run is not None:
        _write_json(output_dir / "output-isolation.json", output_isolation_run)
    output_qualification = build_output_qualification(
        manifest,
        output_probe_run,
        probe_saver_metrics,
        output_isolation_run,
    )
    from transformers import AutoTokenizer

    metric_requests = materialized_reuse_boundaries(
        requests,
        results,
        AutoTokenizer.from_pretrained(args.model_path, local_files_only=True),
    )
    tier_pressure = evaluate_tier_pressure_qualification(
        manifest,
        metric_requests,
        measured_saver_metrics,
    )
    raw = {
        "cached_tokens": [row["cached_tokens"] for row in results],
        "errors": [row["error"] for row in results],
        "input_lens": [row["prompt_tokens"] for row in results],
        "output_lens": [row["output_tokens"] for row in results],
    }
    physical = build_native_physical_prefix_reuse(
        raw,
        metric_requests,
        measured_saver_metrics,
        active_kv_streaming=bool(args.active_kv_streaming),
        required_active_request_ids={
            str(manifest["output_probe"]["target_request_id"])
        }
        if args.active_kv_streaming
        and manifest.get("output_probe", {}).get("expected_source")
        == "active_cpu_stream"
        else None,
    )
    external_kv_access_latency_us = build_native_external_kv_access_latency(
        metric_requests,
        measured_saver_metrics,
    )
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
        "schema_version": "saver.native-run.v1",
        "policy": args.policy,
        "run_contract": run_contract,
        "git": identity,
        "environment": environment_summary(),
        "argv": sys.argv,
        "server_argv": command,
        "artifacts": {
            "trace": str(args.trace.resolve()),
            "manifest": str((args.manifest or args.trace.with_name("manifest.json")).resolve()),
            "requests": str((output_dir / "requests.jsonl").resolve()),
            "events": str(metrics_dir.resolve()),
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
            "request_rate": (
                float(manifest["arrival_process"]["request_rate"])
                if args.request_rate is None
                else args.request_rate
            ),
            "max_dispatch_lag_ms": max(row["dispatch_lag_ms"] for row in results),
        },
        "output_comparison": output_comparison,
        "output_qualification": output_qualification,
        "output_isolation": output_isolation_run,
        "physical_prefix_reuse": physical,
        "external_kv_access_latency_us": external_kv_access_latency_us,
        "resources": resources,
        "saver": measured_saver_metrics,
    }
    expected_recovery_shadow = measured_saver_metrics.get(
        "expected_recovery_shadow"
    )
    if isinstance(expected_recovery_shadow, dict):
        shadow_path = output_dir / "expected-recovery-shadow.json"
        _write_json(shadow_path, expected_recovery_shadow)
        summary["expected_recovery_shadow"] = expected_recovery_shadow
        summary["artifacts"]["expected_recovery_shadow"] = str(
            shadow_path.resolve()
        )
    summary["request_performance"] = summarize_request_performance(summary, results)
    summary["gpu_apc_hooks"] = summarize_gpu_apc_hooks(summary)
    if tier_pressure is not None:
        summary["tier_pressure_qualification"] = tier_pressure
    _write_json(output_dir / "result.json", summary)
    return summary


def native_result_succeeded(result: dict[str, Any]) -> bool:
    if int(result.get("requests", {}).get("failed", 0)):
        return False
    if result.get("physical_prefix_reuse", {}).get("valid") is not True:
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--policy", choices=("lru", "chain", "regret2"), required=True
    )
    parser.add_argument(
        "--regret2-selection-semantics",
        choices=("v2", "legacy_v1", "legacy_only"),
        default="v2",
    )
    parser.add_argument(
        "--regret2-loss-semantics",
        choices=("recovery_cost_v2", "physical_hit_cost_v3"),
        default="recovery_cost_v2",
    )
    parser.add_argument(
        "--regret2-third-expert-prior",
        type=float,
        default=0.0,
        metavar="B0",
        help="cold-start prior penalty for the online third expert",
    )
    parser.add_argument(
        "--regret2-hot-path-profiling",
        action="store_true",
    )
    parser.add_argument(
        "--prefix-closure-mode",
        choices=("off", "shadow"),
        default="off",
    )
    parser.add_argument(
        "--expected-recovery-mode",
        choices=("off", "shadow", "plan_only", "online", "direct"),
        default="off",
    )
    parser.add_argument(
        "--expected-recovery-direct-tier",
        dest="expected_recovery_direct_tiers",
        action="append",
        choices=("gpu", "cpu", "ssd"),
        default=[],
    )
    parser.add_argument(
        "--expected-recovery-direct-pareto",
        action="store_true",
        help=(
            "gate indexed CPU/SSD direct selection on expected-recovery "
            "Pareto dominance"
        ),
    )
    parser.add_argument(
        "--expected-recovery-online-risk-budget",
        type=float,
        default=0.0,
        metavar="EPSILON",
        help=(
            "enable the bounded CPU/SSD online risk-budget planner; "
            "requires --expected-recovery-mode=online"
        ),
    )
    parser.add_argument(
        "--expected-recovery-online-planner",
        choices=("exact", "greedy"),
        default="exact",
        help=(
            "risk-budget planner for the online CPU/SSD path; greedy requires "
            "a positive --expected-recovery-online-risk-budget"
        ),
    )
    parser.add_argument(
        "--expected-recovery-shadow",
        action="store_true",
        help="compatibility alias for --expected-recovery-mode=shadow",
    )
    parser.add_argument("--reference-result", type=Path)
    parser.add_argument("--output-oracle-dir", type=Path)
    parser.add_argument("--request-rate", type=float)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="saver-model")
    parser.add_argument(
        "--model-route",
        action="append",
        default=[],
        metavar="ROUTE=MODEL",
        help="map a canonical model_route to a served base or LoRA model name",
    )
    parser.add_argument(
        "--gpu-blocks",
        "--workload-gpu-blocks",
        dest="gpu_blocks",
        type=int,
    )
    parser.add_argument("--active-kv-streaming", action="store_true")
    parser.add_argument("--active-kv-scratch-blocks", type=int, default=0)
    parser.add_argument(
        "--store-admission-mode",
        choices=("adaptive", "all"),
        default="adaptive",
    )
    parser.add_argument("--allow-gpu-capacity-failure", action="store_true")
    parser.add_argument("--cpu-gb", type=float, default=1.0)
    parser.add_argument("--ssd-gb", type=float, default=2.0)
    parser.add_argument("--ssd-root", type=Path)
    parser.add_argument("--ssd-last-copy-admission", action="store_true")
    parser.add_argument(
        "--promotion-destructive-threshold-blocks",
        type=int,
        default=0,
        help=(
            "experiment: for promotions at or above this size, drop an "
            "unbacked CPU victim set instead of source-slot exchange; 0 disables"
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-concurrency", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--resource-sample-interval-s", type=float, default=1.0)
    parser.add_argument("--output-probe-request-id")
    parser.add_argument(
        "--output-probe-source",
        choices=(
            "gpu_local",
            "cpu_primary",
            "ssd_promotion",
            "any_external",
            "any_reused",
            "active_cpu_stream",
        ),
    )
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args(argv)
    if (
        args.regret2_loss_semantics == "physical_hit_cost_v3"
        and args.regret2_selection_semantics != "v2"
    ):
        parser.error(
            "--regret2-loss-semantics=physical_hit_cost_v3 requires "
            "--regret2-selection-semantics=v2"
        )
    if not 0.0 <= args.regret2_third_expert_prior <= 8.0:
        parser.error("--regret2-third-expert-prior must be in [0, 8]")
    if args.expected_recovery_shadow:
        if args.expected_recovery_mode != "off":
            parser.error(
                "--expected-recovery-shadow conflicts with "
                "--expected-recovery-mode"
            )
        args.expected_recovery_mode = "shadow"
    if (
        args.expected_recovery_direct_tiers
        and args.expected_recovery_mode != "direct"
    ):
        parser.error(
            "--expected-recovery-direct-tier requires "
            "--expected-recovery-mode=direct"
        )
    if (
        args.expected_recovery_direct_pareto
        and args.expected_recovery_mode != "direct"
    ):
        parser.error(
            "--expected-recovery-direct-pareto requires "
            "--expected-recovery-mode=direct"
        )
    if (
        args.expected_recovery_direct_pareto
        and "gpu" in args.expected_recovery_direct_tiers
    ):
        parser.error(
            "--expected-recovery-direct-pareto does not support an explicit "
            "gpu direct tier"
        )
    if not 0.0 <= args.expected_recovery_online_risk_budget <= 0.25:
        parser.error(
            "--expected-recovery-online-risk-budget must be in [0, 0.25]"
        )
    if (
        args.expected_recovery_online_risk_budget != 0.0
        and args.expected_recovery_mode != "online"
    ):
        parser.error(
            "--expected-recovery-online-risk-budget requires "
            "--expected-recovery-mode=online"
        )
    if (
        args.expected_recovery_online_planner != "exact"
        and args.expected_recovery_online_risk_budget <= 0.0
    ):
        parser.error(
            "--expected-recovery-online-planner=greedy requires a positive "
            "--expected-recovery-online-risk-budget"
        )
    if (args.cpu_gb > 0 or args.ssd_gb > 0) and any(
        value in {
            "--kv-cache-dtype=fp8_per_token_head",
            "--kv-cache-dtype=int8_per_token_head",
        }
        for value in args.server_arg
    ):
        parser.error(
            "per-token-head KV cache dtypes are not qualified with vLLM "
            "0.23.0 CPU/SSD KV transfer; use --kv-cache-dtype=fp8 or auto"
        )
    return args


def main() -> int:
    result = run(parse_args())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if native_result_succeeded(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
