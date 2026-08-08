from __future__ import annotations

import asyncio
import json
from argparse import Namespace

import pytest

from experiments.workload_generation.model import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from experiments.workload_generation.materialize import write_canonical_bundle
from experiments.workload_generation.scenarios import build_capacity_point
from src.runtime.adaptive_metrics import build_native_physical_prefix_reuse
from src.runtime.adaptive_trace import load_trace, verify_canonical_token_lcp
from src.runtime.native_runner import (
    _completion,
    arrival_offsets,
    build_server_command,
    compare_outputs,
    evaluate_tier_pressure_qualification,
    parse_args,
    replay,
)


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _point() -> WorkloadPointSpec:
    return WorkloadPointSpec(
        point_id="canonical-runner",
        role="calibration",
        block_tokens=2,
        nodes=(ContentNode("root", None, 2), ContentNode("child", "root", 2)),
        requests=(
            RequestSpec("first", 0.0, "root", 1, 2, "learn", "micro"),
            RequestSpec("second", 1.0, "child", 1, 2, "recall", "micro"),
        ),
        resource_pool=ResourcePoolSpec("micro-pool", 16, ("model-a",)),
        description="canonical runner",
    )


def test_canonical_bundle_has_real_lcp_and_three_rps_arrival(tmp_path):
    trace_path, manifest_path, _ = write_canonical_bundle(
        _point(), tmp_path / "bundle", _CharacterTokenizer(), request_rate=3.0
    )
    requests, manifest = load_trace(trace_path, manifest_path)

    assert arrival_offsets(requests, manifest, None) == [0.0, 1.0 / 3.0]
    assert verify_canonical_token_lcp(requests, _CharacterTokenizer()) == {
        "verified": True,
        "request_count": 2,
        "shared_prefix_request_count": 1,
    }


def test_native_cli_only_exposes_lru_and_chain(tmp_path):
    parsed = parse_args(
        [
            "--model-path",
            "model",
            "--trace",
            "requests.jsonl",
            "--output-dir",
            str(tmp_path),
            "--policy",
            "chain",
        ]
    )
    parsed.ssd_root = tmp_path / "ssd"
    command = build_server_command(parsed, metrics_dir=tmp_path / "events", run_id="run")
    config = json.loads(command[command.index("--kv-transfer-config") + 1])

    assert parsed.policy == "chain"
    assert config["kv_connector"] == "SAVEROffloadingConnector"
    assert (
        config["kv_connector_module_path"]
        == "src.integration.vllm.offloading.connector"
    )
    assert config["kv_connector_extra_config"]["policy_mode"] == "chain"
    assert "metrics_mode" not in config["kv_connector_extra_config"]


def test_gpu_blocks_reaches_vllm_override(tmp_path):
    parsed = parse_args(
        [
            "--model-path", "model", "--trace", "requests.jsonl",
            "--output-dir", str(tmp_path), "--policy", "lru",
            "--gpu-blocks", "727",
        ]
    )
    parsed.ssd_root = tmp_path / "ssd"
    command = build_server_command(parsed, metrics_dir=tmp_path / "events", run_id="run")
    position = command.index("--num-gpu-blocks-override")
    assert command[position + 1] == "727"


def test_capacity_family_value_is_total_blocks_with_fixed_prefix_geometry():
    point = build_capacity_point(960)

    assert point.point_id == "canonical-capacity-960-blocks"
    assert {node.block_count for node in point.nodes} == {240}
    assert sum(node.block_count for node in point.nodes) == 960
    assert len([node for node in point.nodes if "learn" in node.content_id]) == 2
    assert len([node for node in point.nodes if "shift" in node.content_id]) == 2
    assert {request.phase for request in point.requests} == {"learn", "shift", "recall"}
    assert [request.leaf_id for request in point.requests[:4]] == [
        "capacity-learn-0",
        "capacity-learn-0",
        "capacity-learn-1",
        "capacity-learn-1",
    ]
    assert len(point.requests) == 12

    with pytest.raises(ValueError, match="at least 960"):
        build_capacity_point(720)


class _Stream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        self._iterator = iter(self._chunks)
        return self

    def iter_any(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _Response:
    status = 200

    def __init__(self, chunks):
        self.content = _Stream(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


class _Session:
    def __init__(self, chunks):
        self._chunks = chunks

    def post(self, *_args, **_kwargs):
        return _Response(self._chunks)


def test_completion_accepts_complete_sse_and_rejects_incomplete_stream():
    request = {"request_id": "one", "prompt": "x", "prompt_tokens": 1, "output_tokens": 1}
    complete = (
        b'data: {"choices":[{"text":"y","finish_reason":"length"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,'
        b'"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
        b'data: [DONE]\n\n'
    )
    result = asyncio.run(
        _completion(_Session([complete]), url="http://test", model="model", request=request)
    )
    assert result["success"] is True
    assert result["text"] == "y"

    incomplete = asyncio.run(
        _completion(
            _Session([b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n']),
            url="http://test", model="model", request=request,
        )
    )
    assert incomplete["success"] is False
    assert incomplete["error"] == "incomplete_stream"

    missing_cached_detail = (
        b'data: {"choices":[{"text":"y","finish_reason":"length"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
    )
    missing = asyncio.run(
        _completion(
            _Session([missing_cached_detail]),
            url="http://test",
            model="model",
            request=request,
        )
    )
    assert missing["success"] is False
    assert missing["error"] == "cached_tokens_detail_missing"


def test_reference_output_is_compared_per_request(tmp_path):
    reference = tmp_path / "requests.jsonl"
    reference.write_text(
        json.dumps({"request_id": "one", "text": "expected"}) + "\n",
        encoding="utf-8",
    )
    results = [
        {
            "request_id": "one",
            "text": "different",
            "success": True,
            "error": "",
        }
    ]

    comparison = compare_outputs(results, reference)

    assert comparison["all_match"] is False
    assert results[0]["error"] == "output_mismatch"


def test_reference_contract_must_match_trace_rate_model_and_resources(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "requests.jsonl").write_text(
        json.dumps({"request_id": "one", "text": "expected"}) + "\n",
        encoding="utf-8",
    )
    (reference / "result.json").write_text(
        json.dumps({"run_contract": {"request_rate": 3.0}}) + "\n",
        encoding="utf-8",
    )
    results = [{"request_id": "one", "text": "expected", "success": True, "error": ""}]

    comparison = compare_outputs(
        results, reference, {"request_rate": 4.0}
    )

    assert comparison["contract_match"] is False
    assert results[0]["error"] == "reference_contract_mismatch"


def test_replay_enforces_phase_barrier_and_accounts_client_delay(monkeypatch):
    timeline = []

    async def fake_completion(_session, *, request, **_kwargs):
        loop = asyncio.get_running_loop()
        timeline.append(("start", request["request_id"], loop.time()))
        await asyncio.sleep(0.02 if request["phase"] == "learn" else 0)
        timeline.append(("finish", request["request_id"], loop.time()))
        return {
            "request_id": request["request_id"],
            "success": True,
            "error": "",
            "text": "x",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0,
            "ttft_s": 0.001,
            "e2e_s": 0.002,
            "started": loop.time(),
            "finished": loop.time(),
        }

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    requests = [
        {"request_id": "learn-0", "phase": "learn", "prompt_tokens": 1, "output_tokens": 1},
        {"request_id": "learn-1", "phase": "learn", "prompt_tokens": 1, "output_tokens": 1},
        {"request_id": "shift-0", "phase": "shift", "prompt_tokens": 1, "output_tokens": 1},
    ]
    for index, request in enumerate(requests):
        request["arrival_offset_ms"] = float(index)
    args = Namespace(
        request_rate=None,
        max_concurrency=1,
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
    )
    rows = asyncio.run(
        replay(
            args,
            requests,
            {"arrival_process": {"request_rate": 1000.0}},
        )
    )
    finish_learn = max(time for event, rid, time in timeline if event == "finish" and rid.startswith("learn"))
    start_shift = min(time for event, rid, time in timeline if event == "start" and rid.startswith("shift"))
    assert start_shift >= finish_learn
    assert all(row["slo_ttft_s"] >= row["ttft_s"] for row in rows)
    assert rows[2]["phase_index"] == 1


def _signature(request_id: str, positions: list[tuple[int, str]]) -> dict:
    sources = []
    for position, source in positions:
        for group in range(2):
            sources.append(
                {
                    "key_id": f"{request_id}:{position}:g{group}",
                    "logical_position": position,
                    "group_index": group,
                    "source": source,
                }
            )
    return {
        "request_id": request_id,
        "position_basis": "promotion_plan_prefix",
        "position_scope": "full_prefix",
        "block_tokens": 16,
        "expected_kv_groups": 2,
        "key_sources": sources,
    }


def test_tier_pressure_requires_physical_ssd_store_and_recall_promotion():
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "expected_zone_by_phase": {"ssd-spill": "ssd", "recall": "ssd"}
            }
        }
    }
    requests = [{"request_id": "recall-one", "phase": "recall"}]
    valid = evaluate_tier_pressure_qualification(
        manifest,
        requests,
        {
            "event_successes": {"ssd_store_complete": 2},
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("recall-one", [(0, "ssd_promotion")])
                ],
            },
        },
    )
    assert valid is not None and valid["valid"] is True
    assert valid["ssd_recall_request_ids"] == ["recall-one"]

    invalid = evaluate_tier_pressure_qualification(manifest, requests, {})
    assert invalid is not None and invalid["valid"] is False
    assert invalid["invalid_reasons"] == [
        "ssd_store_not_observed",
        "external_load_telemetry_invalid",
    ]


def test_physical_prefix_counts_gpu_cpu_ssd_and_stops_at_first_gap():
    requests = [
        {
            "request_id": "one",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 64,
            "phase": "learn",
        },
        {
            "request_id": "two",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 64,
            "phase": "recall",
        },
    ]
    raw = {
        "cached_tokens": [48, 16],
        "errors": ["", ""],
        "input_lens": [64, 64],
        "output_lens": [2, 2],
    }
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature("one", [(1, "cpu_primary"), (2, "ssd_promotion")]),
                _signature("two", [(2, "cpu_primary")]),
            ]
        }
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 48
    assert metric["ordinary_reused_tokens"] == 64
    assert metric["by_phase"]["learn"]["continuous_reused_tokens"] == 48
    assert metric["by_phase"]["recall"]["continuous_reused_tokens"] == 0
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 16
    assert metric["per_request"][1]["first_gap_position"] == 0


def test_gpu_only_prefix_remains_valid_without_external_events():
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [32],
            "errors": [""],
            "input_lens": [64],
            "output_lens": [2],
        },
        [
            {
                "request_id": "one",
                "prompt_tokens": 64,
                "output_tokens": 2,
                "block_tokens": 16,
                "eligible_reuse_tokens": 64,
                "phase": "learn",
            }
        ],
        {"external_gpu_loads": {"valid": True, "completed_request_signatures": []}},
    )

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 32


def test_multiple_external_loads_for_one_request_are_merged():
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [48],
            "errors": [""],
            "input_lens": [64],
            "output_lens": [2],
        },
        [
            {
                "request_id": "one",
                "prompt_tokens": 64,
                "eligible_reuse_tokens": 64,
                "output_tokens": 2,
                "block_tokens": 16,
                "phase": "recall",
            }
        ],
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("one", [(0, "cpu_primary")]) | {"position_scope": "load_batch_only"},
                    _signature("one", [(0, "ssd_promotion")]) | {"position_scope": "load_batch_only"},
                ],
            }
        },
    )

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 48
    assert metric["per_request"][0]["external_tokens"] == 32


def test_missing_external_telemetry_is_not_assumed_gpu_local():
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [32],
            "errors": [""],
            "input_lens": [64],
            "output_lens": [2],
        },
        [
            {
                "request_id": "one",
                "prompt_tokens": 64,
                "eligible_reuse_tokens": 64,
                "output_tokens": 2,
                "block_tokens": 16,
                "phase": "learn",
            }
        ],
        {},
    )

    assert metric["valid"] is False
    assert metric["invalid_reasons"] == ["external_gpu_load_telemetry_missing"]


def test_invalid_external_completion_makes_physical_metric_unavailable():
    metric = build_native_physical_prefix_reuse(
        {"cached_tokens": [16], "errors": [""], "input_lens": [64], "output_lens": [2]},
        [{"request_id": "one", "prompt_tokens": 64, "eligible_reuse_tokens": 64, "output_tokens": 2, "block_tokens": 16, "phase": "learn"}],
        {"external_gpu_loads": {"available": True, "valid": False, "invalid_reasons": ["one:load_failed"], "completed_request_signatures": []}},
    )
    assert metric["valid"] is False
    assert metric["continuous_reused_tokens"] is None
