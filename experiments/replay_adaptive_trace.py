#!/usr/bin/env python3
"""Replay a versioned adaptive trace with its exact materialized arrivals."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.runtime.adaptive_trace import load_trace  # noqa: E402


EXACT_TRACE_REPLAY_SCHEMA_VERSION = "saver.exact-trace-replay.v2"


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _arrival_timing_distribution_ms(values: list[float]) -> dict[str, float | int]:
    """Return the auditable distribution for one client-side arrival segment.

    These values are recorded independently of response success: a failed HTTP
    request can still explain an arrival-contract violation.  Rejecting an
    invalid local clock value is preferable to silently converting it to zero.
    """
    if not values:
        raise ValueError("arrival timing distribution requires at least one value")
    normalized = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0.0 for value in normalized):
        raise ValueError("arrival timing values must be finite and non-negative")
    return {
        "count": len(normalized),
        "mean": statistics.mean(normalized),
        "p50": _percentile(normalized, 0.50),
        "p95": _percentile(normalized, 0.95),
        "p99": _percentile(normalized, 0.99),
        "max": max(normalized),
    }


def _scaled_arrival_offsets(
    requests: list[dict[str, Any]],
    manifest: dict[str, Any],
    offered_rate: float,
) -> tuple[list[float], float]:
    manifest_rate = float(manifest.get("arrival_process", {}).get("request_rate", 0))
    if manifest_rate <= 0 or offered_rate <= 0:
        raise ValueError("manifest and offered request rates must be positive")
    scale = manifest_rate / offered_rate
    offsets_s = [
        float(row["arrival_offset_ms"]) * scale / 1000.0
        for row in requests
    ]
    if offsets_s != sorted(offsets_s) or any(value < 0 for value in offsets_s):
        raise ValueError("scaled arrival offsets must be non-negative and monotonic")
    return offsets_s, scale


async def _stream_completion(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    started = time.monotonic()
    http_started = started
    first_token_at: float | None = None
    token_times: list[float] = []
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    request_id = str(request["request_id"])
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
        # ``ClientSession.post`` starts the HTTP request while entering its
        # async context.  Timestamp immediately before that transition so the
        # caller can separate semaphore wait from client-side HTTP start.
        http_started = time.monotonic()
        async with session.post(
            url,
            json=body,
            headers={"X-Request-Id": request_id},
        ) as response:
            response_request_id = response.headers.get("X-Request-Id", "")
            completion_id = ""
            if response.status != 200:
                detail = await response.text()
                raise RuntimeError(f"HTTP {response.status}: {detail[:500]}")
            buffer = ""
            async for raw in response.content.iter_any():
                buffer += raw.decode("utf-8")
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
                        completion_id = str(message.get("id") or completion_id)
                        if isinstance(message.get("usage"), dict):
                            usage = dict(message["usage"])
                        choices = message.get("choices") or []
                        if not choices:
                            continue
                        text = str(choices[0].get("text") or "")
                        if text:
                            now = time.monotonic()
                            if first_token_at is None:
                                first_token_at = now
                            token_times.append(now)
                            text_parts.append(text)
            finished = time.monotonic()
    except Exception as exc:
        return {
            "request_id": request_id,
            "response_request_id": "",
            "completion_id": "",
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "started": started,
            "http_started": http_started,
            "finished": time.monotonic(),
            "ttft": 0.0,
            "itls": [],
            "text": "",
            "output_tokens": 0,
        }
    ttft = (first_token_at - started) if first_token_at is not None else 0.0
    itls = [
        current - previous
        for previous, current in zip(token_times, token_times[1:])
    ]
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        return {
            "request_id": request_id,
            "response_request_id": response_request_id,
            "completion_id": completion_id,
            "success": False,
            "error": "stream response lacks completion-token usage",
            "started": started,
            "http_started": http_started,
            "finished": finished,
            "ttft": ttft,
            "itls": itls,
            "text": "".join(text_parts),
            "output_tokens": 0,
        }
    output_tokens = int(completion_tokens or 0)
    return {
        "request_id": request_id,
        "response_request_id": response_request_id,
        "completion_id": completion_id,
        "success": first_token_at is not None,
        "error": "" if first_token_at is not None else "empty streamed response",
        "started": started,
        "http_started": http_started,
        "finished": finished,
        "ttft": ttft,
        "itls": itls,
        "text": "".join(text_parts),
        "output_tokens": output_tokens,
        "cached_tokens": (
            usage.get("prompt_tokens_details", {}).get("cached_tokens")
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else None
        ),
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    requests, manifest = load_trace(Path(args.trace_path), Path(args.manifest_path))
    if len(requests) != args.num_prompts:
        raise ValueError(
            f"trace request count {len(requests)} != --num-prompts {args.num_prompts}"
        )
    manifest_rate = float(manifest["arrival_process"]["request_rate"])
    offsets_s, scale = _scaled_arrival_offsets(
        requests, manifest, args.request_rate
    )
    offsets_payload = json.dumps(
        offsets_s, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    semaphore = asyncio.Semaphore(args.max_concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout_s, connect=10, sock_read=300)
    run_started = time.monotonic()
    results: list[dict[str, Any] | None] = [None] * len(requests)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def dispatch(index: int) -> None:
            deadline = run_started + offsets_s[index]
            delay = deadline - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            woke_at = time.monotonic()
            semaphore_queued_at = woke_at
            await semaphore.acquire()
            semaphore_acquired_at = time.monotonic()
            try:
                result = await _stream_completion(
                    session,
                    url=f"{args.base_url.rstrip('/')}/v1/completions",
                    model=args.model,
                    request=requests[index],
                )
            finally:
                semaphore.release()
            result["scheduled_offset_s"] = offsets_s[index]
            result["deadline_wakeup_offset_s"] = woke_at - run_started
            result["semaphore_acquired_offset_s"] = (
                semaphore_acquired_at - run_started
            )
            result["dispatch_offset_s"] = result["started"] - run_started
            result["http_started_offset_s"] = (
                result["http_started"] - run_started
            )
            # Event-loop timers are allowed to wake slightly early.  The
            # scheduling *lag* is zero in that case; the raw dispatch
            # contract remains independently fail-closed below.
            result["deadline_wakeup_lag_ms"] = max(
                0.0, (woke_at - deadline) * 1000.0
            )
            result["semaphore_client_queue_ms"] = (
                semaphore_acquired_at - semaphore_queued_at
            ) * 1000.0
            result["semaphore_acquire_to_http_started_ms"] = (
                result["http_started"] - semaphore_acquired_at
            ) * 1000.0
            results[index] = result

        await asyncio.gather(*(dispatch(index) for index in range(len(requests))))

    completed_results = [result for result in results if result is not None]
    if len(completed_results) != len(requests):
        raise RuntimeError("not every trace request produced a replay result")
    finished_at = max(result["finished"] for result in completed_results)
    elapsed_s = max(1e-9, finished_at - run_started)
    successful = [result for result in completed_results if result["success"]]
    ttfts = [float(result["ttft"]) for result in completed_results]
    e2es = [
        float(result["finished"] - result["started"])
        for result in completed_results
    ]
    good = [
        result
        for result, ttft, e2e in zip(completed_results, ttfts, e2es)
        if result["success"]
        and ttft * 1000.0 <= args.ttft_slo_ms
        and e2e * 1000.0 <= args.e2e_slo_ms
    ]
    output_tokens = sum(int(result["output_tokens"]) for result in successful)
    input_tokens = sum(
        int(request["prompt_tokens"])
        for request, result in zip(requests, completed_results)
        if result["success"]
    )
    payload = {
        "schema_version": EXACT_TRACE_REPLAY_SCHEMA_VERSION,
        "completed": len(successful),
        "failed": len(requests) - len(successful),
        "request_throughput": len(successful) / elapsed_s,
        "request_goodput": len(good) / elapsed_s,
        "output_throughput": output_tokens / elapsed_s,
        "total_token_throughput": (input_tokens + output_tokens) / elapsed_s,
        "duration": elapsed_s,
        "input_lens": [int(request["prompt_tokens"]) for request in requests],
        "output_lens": [int(result["output_tokens"]) for result in completed_results],
        "ttfts": ttfts,
        "itls": [list(result["itls"]) for result in completed_results],
        "start_times": [
            float(result["dispatch_offset_s"]) for result in completed_results
        ],
        "generated_texts": [str(result["text"]) for result in completed_results],
        "errors": [str(result["error"]) for result in completed_results],
        "request_ids": [str(result["request_id"]) for result in completed_results],
        "response_ids": [
            str(result["response_request_id"]) for result in completed_results
        ],
        "completion_ids": [
            str(result["completion_id"]) for result in completed_results
        ],
        "arrival_replay": {
            "trace_sha256": manifest.get("trace_sha256"),
            "manifest_rate": manifest_rate,
            "offered_rate": args.request_rate,
            "scale": scale,
            "scaled_offsets_sha256": hashlib.sha256(offsets_payload).hexdigest(),
            "per_request_timing": [
                {
                    "request_id": str(result["request_id"]),
                    "scheduled_offset_s": float(result["scheduled_offset_s"]),
                    "deadline_wakeup_offset_s": float(
                        result["deadline_wakeup_offset_s"]
                    ),
                    "semaphore_acquired_offset_s": float(
                        result["semaphore_acquired_offset_s"]
                    ),
                    "dispatch_offset_s": float(result["dispatch_offset_s"]),
                    "http_started_offset_s": float(
                        result["http_started_offset_s"]
                    ),
                    "deadline_wakeup_lag_ms": float(
                        result["deadline_wakeup_lag_ms"]
                    ),
                    "semaphore_client_queue_ms": float(
                        result["semaphore_client_queue_ms"]
                    ),
                    "semaphore_acquire_to_http_started_ms": float(
                        result["semaphore_acquire_to_http_started_ms"]
                    ),
                }
                for result in completed_results
            ],
            "max_dispatch_lag_ms": max(
                (
                    result["dispatch_offset_s"] - result["scheduled_offset_s"]
                )
                * 1000.0
                for result in completed_results
            ),
            "deadline_wakeup_lag_ms": _arrival_timing_distribution_ms(
                [
                    float(result["deadline_wakeup_lag_ms"])
                    for result in completed_results
                ]
            ),
            "semaphore_client_queue_ms": _arrival_timing_distribution_ms(
                [
                    float(result["semaphore_client_queue_ms"])
                    for result in completed_results
                ]
            ),
            "semaphore_acquire_to_http_started_ms": (
                _arrival_timing_distribution_ms(
                    [
                        float(result["semaphore_acquire_to_http_started_ms"])
                        for result in completed_results
                    ]
                )
            ),
        },
        "ttft_ms": {
            "mean": statistics.mean(ttfts) * 1000.0 if ttfts else None,
            "p50": (_percentile(ttfts, 0.50) or 0.0) * 1000.0 if ttfts else None,
            "p95": (_percentile(ttfts, 0.95) or 0.0) * 1000.0 if ttfts else None,
            "p99": (_percentile(ttfts, 0.99) or 0.0) * 1000.0 if ttfts else None,
        },
    }
    cached_tokens = [result.get("cached_tokens") for result in completed_results]
    if all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and float(value).is_integer()
        and int(value) >= 0
        for value in cached_tokens
    ):
        payload["cached_tokens"] = [int(value) for value in cached_tokens]
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace-path", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--request-rate", type=float, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--max-concurrency", type=int, required=True)
    parser.add_argument("--ttft-slo-ms", type=float, required=True)
    parser.add_argument("--e2e-slo-ms", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    args = parser.parse_args()
    if (
        args.request_rate <= 0
        or args.num_prompts <= 0
        or args.max_concurrency <= 0
        or not math.isfinite(args.request_rate)
    ):
        parser.error("rate, prompt count and concurrency must be positive")
    return args


def main() -> int:
    args = _parse_args()
    result = asyncio.run(_run(args))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
