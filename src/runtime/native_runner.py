"""Single native runner for canonical DDL-SAVER workloads."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from src.runtime.adaptive_metrics import build_native_physical_prefix_reuse
from src.runtime.adaptive_trace import load_trace
from src.runtime.competition_metrics import (
    summarize_gpu_apc_hooks,
    summarize_request_performance,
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
        "store_admission_mode": "adaptive",
        "policy_mode": args.policy,
        "metrics_dir": str(metrics_dir),
        "metrics_run_id": run_id,
        "block_size": args.block_size,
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
        "stream": True,
        "stream_options": {"include_usage": True},
    }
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
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def dispatch(index: int, phase_started: float, phase_base: float) -> None:
            deadline = phase_started + offsets[index] - phase_base
            await asyncio.sleep(max(0.0, deadline - time.monotonic()))
            queued = time.monotonic()
            async with semaphore:
                dispatched = time.monotonic()
                result = await _completion(
                    session,
                    url=f"http://{args.host}:{args.port}/v1/completions",
                    model=args.served_model_name,
                    request=requests[index],
                )
            queue_s = max(0.0, dispatched - queued)
            dispatch_lag_s = max(0.0, dispatched - deadline)
            result["scheduled_offset_s"] = deadline - started
            result["dispatch_offset_s"] = dispatched - started
            result["dispatch_lag_ms"] = dispatch_lag_s * 1000.0
            result["client_queue_s"] = queue_s
            result["slo_ttft_s"] = float(result["ttft_s"]) + dispatch_lag_s
            result["slo_e2e_s"] = float(result["e2e_s"]) + dispatch_lag_s
            result["phase"] = str(requests[index]["phase"])
            results[index] = result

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
            for result in results:
                if not result.get("error"):
                    result["success"] = False
                    result["error"] = "reference_contract_mismatch"
            return {
                "reference": str(reference_path),
                "matching_requests": 0,
                "all_match": False,
                "contract_match": False,
            }
    reference = _read_reference(reference_path)
    matching = 0
    for result in results:
        matches = reference.get(result["request_id"]) == result["text"]
        result["reference_match"] = matches
        if matches:
            matching += 1
        elif not result["error"]:
            result["success"] = False
            result["error"] = "output_mismatch"
    return {
        "reference": str(reference_path),
        "matching_requests": matching,
        "all_match": matching == len(results) == len(reference),
        "contract_match": contract_match,
    }


def build_run_contract(
    args: argparse.Namespace,
    trace_path: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    return {
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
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
        "max_model_len": int(args.max_model_len),
        "max_concurrency": int(args.max_concurrency),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "served_model_name": str(args.served_model_name),
        "server_arg": list(args.server_arg),
    }


def evaluate_tier_pressure_qualification(
    manifest: dict[str, Any],
    requests: list[dict[str, Any]],
    saver_metrics: dict[str, Any],
) -> dict[str, Any] | None:
    contract = manifest.get("resource_pool", {}).get("tier_pressure_contract")
    if not isinstance(contract, dict):
        return None
    recall_ids = {
        str(request["request_id"])
        for request in requests
        if request.get("phase") == "recall"
    }
    store_count = int(
        saver_metrics.get("event_successes", {}).get("ssd_store_complete", 0) or 0
    )
    external = saver_metrics.get("external_gpu_loads")
    external_valid = isinstance(external, dict) and external.get("valid") is True
    signatures = external.get("completed_request_signatures", []) if external_valid else []
    ssd_recall_ids = sorted(
        {
            str(signature.get("request_id"))
            for signature in signatures
            if str(signature.get("request_id")) in recall_ids
            and any(
                source.get("source") == "ssd_promotion"
                for source in signature.get("key_sources", [])
                if isinstance(source, dict)
            )
        }
    )
    invalid_reasons: list[str] = []
    if store_count <= 0:
        invalid_reasons.append("ssd_store_not_observed")
    if not external_valid:
        invalid_reasons.append("external_load_telemetry_invalid")
    elif not ssd_recall_ids:
        invalid_reasons.append("recall_ssd_promotion_not_observed")
    return {
        "schema_version": "saver.tier-pressure-qualification.v1",
        "valid": not invalid_reasons,
        "invalid_reasons": invalid_reasons,
        "nominal_contract": contract,
        "ssd_store_complete_count": store_count,
        "ssd_recall_request_ids": ssd_recall_ids,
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
    command = build_server_command(args, metrics_dir=metrics_dir, run_id=run_id)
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
        }
    )
    manifest_path = args.manifest or args.trace.with_name("manifest.json")
    requests, manifest = load_trace(args.trace, args.manifest)
    run_contract = build_run_contract(args, args.trace, manifest_path, manifest)
    resources: dict[str, Any] = {}
    resource_sampler: SystemMetricsSampler | None = None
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
        finally:
            if resource_sampler is not None:
                resources = resource_sampler.stop()
            _stop_server(proc)

    output_comparison = compare_outputs(
        results, args.reference_result, run_contract if args.reference_result else None
    )
    _write_jsonl(output_dir / "requests.jsonl", results)
    from src.integration.vllm.offloading.metrics import aggregate_metrics

    saver_metrics = aggregate_metrics(metrics_dir, run_id)
    tier_pressure = evaluate_tier_pressure_qualification(
        manifest,
        requests,
        saver_metrics,
    )
    raw = {
        "cached_tokens": [row["cached_tokens"] for row in results],
        "errors": [row["error"] for row in results],
        "input_lens": [row["prompt_tokens"] for row in results],
        "output_lens": [row["output_tokens"] for row in results],
    }
    physical = build_native_physical_prefix_reuse(raw, requests, saver_metrics)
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
        "physical_prefix_reuse": physical,
        "resources": resources,
        "saver": saver_metrics,
    }
    summary["request_performance"] = summarize_request_performance(summary, results)
    summary["gpu_apc_hooks"] = summarize_gpu_apc_hooks(summary)
    if tier_pressure is not None:
        summary["tier_pressure_qualification"] = tier_pressure
    _write_json(output_dir / "result.json", summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=("lru", "chain"), required=True)
    parser.add_argument("--reference-result", type=Path)
    parser.add_argument("--request-rate", type=float)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="saver-model")
    parser.add_argument("--gpu-blocks", type=int)
    parser.add_argument("--cpu-gb", type=float, default=1.0)
    parser.add_argument("--ssd-gb", type=float, default=2.0)
    parser.add_argument("--ssd-root", type=Path)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-concurrency", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--resource-sample-interval-s", type=float, default=1.0)
    parser.add_argument("--server-arg", action="append", default=[])
    return parser.parse_args(argv)


def main() -> int:
    result = run(parse_args())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["requests"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
