import asyncio
import time
from argparse import Namespace

from experiments import replay_adaptive_trace


class _FakeClientSession:
    def __init__(self, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


def _args(max_concurrency: int) -> Namespace:
    return Namespace(
        trace_path="unused.jsonl",
        manifest_path="unused-manifest.json",
        num_prompts=2,
        request_rate=1.0,
        max_concurrency=max_concurrency,
        timeout_s=1.0,
        base_url="http://127.0.0.1:1",
        model="model",
        ttft_slo_ms=1000.0,
        e2e_slo_ms=1000.0,
    )


def test_replay_dispatch_lag_includes_bounded_semaphore_wait(monkeypatch):
    requests = [
        {
            "request_id": f"trace-{index}",
            "arrival_offset_ms": 0.0,
            "prompt_tokens": 1,
        }
        for index in range(2)
    ]
    manifest = {
        "trace_sha256": "trace-sha",
        "arrival_process": {"request_rate": 1.0},
    }

    async def fake_stream(_session, *, request, **_kwargs):
        started = time.monotonic()
        await asyncio.sleep(0.08)
        return {
            "request_id": request["request_id"],
            "response_request_id": request["request_id"],
            "completion_id": f"cmpl-{request['request_id']}",
            "success": True,
            "error": "",
            "started": started,
            "finished": time.monotonic(),
            "ttft": 0.001,
            "itls": [],
            "text": "ok",
            "output_tokens": 1,
        }

    monkeypatch.setattr(
        replay_adaptive_trace,
        "load_trace",
        lambda *_args: (requests, manifest),
    )
    monkeypatch.setattr(
        replay_adaptive_trace.aiohttp,
        "ClientSession",
        _FakeClientSession,
    )
    monkeypatch.setattr(
        replay_adaptive_trace,
        "_stream_completion",
        fake_stream,
    )

    serial = asyncio.run(replay_adaptive_trace._run(_args(max_concurrency=1)))
    parallel = asyncio.run(replay_adaptive_trace._run(_args(max_concurrency=2)))

    assert serial["arrival_replay"]["max_dispatch_lag_ms"] >= 50.0
    assert parallel["arrival_replay"]["max_dispatch_lag_ms"] < 30.0
    assert serial["start_times"][1] - serial["start_times"][0] >= 0.05
    assert parallel["start_times"][1] - parallel["start_times"][0] < 0.03
