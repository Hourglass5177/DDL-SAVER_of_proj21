from __future__ import annotations

import asyncio
import json
import socket
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.workload_generation.model import (
    ContentNode,
    RequestSpec,
    ResourcePoolSpec,
    WorkloadPointSpec,
)
from experiments.workload_generation.materialize import (
    build_canonical_manifest,
    materialize_canonical_rows,
    write_canonical_bundle,
)
from experiments.workload_generation.scenarios import build_capacity_point
from src.runtime.adaptive_metrics import (
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
)
from src.runtime.adaptive_trace import load_trace, verify_canonical_token_lcp
from src.runtime.native_runner import (
    _completion,
    _ensure_server_port_free,
    _model_for_request,
    arrival_offsets,
    build_output_qualification,
    build_run_contract,
    build_server_command,
    compare_outputs,
    evaluate_tier_pressure_qualification,
    materialized_reuse_boundaries,
    native_result_succeeded,
    parse_args,
    qualify_output_isolation,
    override_output_probe,
    replay,
    run_output_isolation,
    run_output_probe,
    select_output_probe_target,
    validate_native_geometry,
)


def test_native_runner_rejects_an_already_listening_server_port() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            _ensure_server_port_free("127.0.0.1", port)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        unused_port = unused.getsockname()[1]
    _ensure_server_port_free("127.0.0.1", unused_port)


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


def test_lcp_verification_uses_complete_token_blocks():
    requests = [
        {
            "request_id": "first",
            "prompt": "abcdeX",
            "prompt_tokens": 6,
            "block_tokens": 2,
            "eligible_reuse_tokens": 0,
        },
        {
            "request_id": "second",
            "prompt": "abcdeY",
            "prompt_tokens": 6,
            "block_tokens": 2,
            "eligible_reuse_tokens": 4,
            "reuse_source_request_id": "first",
        },
    ]

    assert verify_canonical_token_lcp(requests, _CharacterTokenizer())[
        "shared_prefix_request_count"
    ] == 1


def test_model_a_defaults_to_base_and_model_b_requires_explicit_route():
    args = Namespace(served_model_name="base", model_route=[])
    assert _model_for_request(args, {"model_route": "model-a"}) == "base"
    assert _model_for_request(args, {"model_route": "model-b"}) is None
    args.model_route = ["model-b=adapter"]
    assert _model_for_request(args, {"model_route": "model-b"}) == "adapter"


def test_model_route_separates_lcp_and_tokenized_footprint():
    point = WorkloadPointSpec(
        point_id="route-isolation",
        role="adaptability",
        block_tokens=2,
        nodes=(ContentNode("root", None, 4),),
        requests=(
            RequestSpec(
                "route-a", 0.0, "root", 1, 2, "learn", "route",
                model_route="model-a",
            ),
            RequestSpec(
                "route-b", 1.0, "root", 1, 2, "recall", "route",
                model_route="model-b",
            ),
        ),
        resource_pool=ResourcePoolSpec("route-pool", 8, ("model-a",)),
        description="model routes have separate APC identities",
    )
    point.validate()

    rows = materialize_canonical_rows(point, _CharacterTokenizer(), request_rate=3.0)
    manifest = build_canonical_manifest(
        point, rows, _CharacterTokenizer(), request_rate=3.0
    )

    assert rows[1]["eligible_reuse_tokens"] == 0
    footprint = manifest["tokenized_footprint"][
        "cumulative_unique_blocks_by_phase"
    ]
    assert footprint["recall"] == 2 * footprint["learn"]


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
    assert config["kv_connector_extra_config"][
        "regret2_selection_semantics"
    ] == "v2"
    assert config["kv_connector_extra_config"][
        "expected_recovery_direct_tiers"
    ] == []
    assert parsed.store_admission_mode == "adaptive"
    assert config["kv_connector_extra_config"]["store_admission_mode"] == "adaptive"
    assert parsed.ssd_last_copy_admission is False
    assert (
        config["kv_connector_extra_config"]["ssd_last_copy_admission"]
        is False
    )
    assert "metrics_mode" not in config["kv_connector_extra_config"]

    enabled = parse_args(
        [
            "--model-path",
            "model",
            "--trace",
            "requests.jsonl",
            "--output-dir",
            str(tmp_path),
            "--policy",
            "lru",
            "--ssd-last-copy-admission",
        ]
    )
    enabled.ssd_root = tmp_path / "enabled-ssd"
    enabled_command = build_server_command(
        enabled,
        metrics_dir=tmp_path / "enabled-events",
        run_id="enabled-run",
    )
    enabled_config = json.loads(
        enabled_command[enabled_command.index("--kv-transfer-config") + 1]
    )
    assert enabled_config["kv_connector_extra_config"][
        "ssd_last_copy_admission"
    ] is True
    manifest = {
        "point_id": "fixed",
        "arrival_process": {"request_rate": 3.0},
    }
    contract = build_run_contract(
        enabled,
        Path("requests.jsonl"),
        Path("manifest.json"),
        manifest,
    )
    assert contract["ssd_last_copy_admission"] is True
    assert contract["regret2_selection_semantics"] == "v2"
    assert contract["expected_recovery_direct_tiers"] == []


@pytest.mark.parametrize(
    "dtype",
    ("fp8_per_token_head", "int8_per_token_head"),
)
def test_native_runner_rejects_unqualified_per_token_head_transfer_dtype(
    tmp_path, dtype
):
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--model-path",
                "model",
                "--trace",
                "requests.jsonl",
                "--output-dir",
                str(tmp_path),
                "--policy",
                "regret2",
                f"--server-arg=--kv-cache-dtype={dtype}",
            ]
        )


def test_native_runner_allows_qualified_fp8_transfer_dtype(tmp_path):
    args = parse_args(
        [
            "--model-path",
            "model",
            "--trace",
            "requests.jsonl",
            "--output-dir",
            str(tmp_path),
            "--policy",
            "regret2",
            "--server-arg=--kv-cache-dtype=fp8",
        ]
    )

    assert args.server_arg == ["--kv-cache-dtype=fp8"]


def test_native_runner_can_focus_output_probe_without_changing_trace(tmp_path):
    args = parse_args(
        [
            "--model-path",
            "model",
            "--trace",
            "requests.jsonl",
            "--output-dir",
            str(tmp_path),
            "--policy",
            "lru",
            "--output-probe-request-id",
            "recall-verified",
            "--output-probe-source",
            "ssd_promotion",
        ]
    )
    manifest = {
        "output_probe": {
            "required": True,
            "target_request_id": "old-target",
            "expected_source": "any_reused",
        }
    }

    override_output_probe(manifest, args)

    assert manifest["output_probe"]["target_request_id"] == "recall-verified"
    assert manifest["output_probe"]["expected_source"] == "ssd_promotion"

    args.output_probe_request_id = None
    manifest["output_probe"]["required"] = False
    override_output_probe(manifest, args)
    assert "target_request_id" not in manifest["output_probe"]
    assert manifest["output_probe"]["required"] is True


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


def test_active_kv_geometry_reaches_connector_without_reducing_gpu_tensor(tmp_path):
    parsed = parse_args(
        [
            "--model-path", "model", "--trace", "requests.jsonl",
            "--output-dir", str(tmp_path), "--policy", "lru",
            "--workload-gpu-blocks", "160",
            "--active-kv-streaming",
            "--active-kv-scratch-blocks", "64",
            "--output-oracle-dir", str(tmp_path / "oracle"),
        ]
    )
    parsed.ssd_root = tmp_path / "ssd"
    command = build_server_command(
        parsed, metrics_dir=tmp_path / "events", run_id="run"
    )
    config = json.loads(command[command.index("--kv-transfer-config") + 1])
    extra = config["kv_connector_extra_config"]

    assert parsed.gpu_blocks == 160
    assert parsed.output_oracle_dir == tmp_path / "oracle"
    position = command.index("--num-gpu-blocks-override")
    assert command[position + 1] == "160"
    assert extra["active_kv_streaming"] is True
    assert extra["active_kv_scratch_blocks"] == 64
    assert parsed.store_admission_mode == "adaptive"
    assert extra["store_admission_mode"] == "adaptive"


def test_store_admission_all_is_available_for_inactive_fair_ab(tmp_path):
    parsed = parse_args(
        [
            "--model-path", "model", "--trace", "requests.jsonl",
            "--output-dir", str(tmp_path), "--policy", "lru",
            "--store-admission-mode", "all",
        ]
    )
    parsed.ssd_root = tmp_path / "ssd"
    command = build_server_command(
        parsed, metrics_dir=tmp_path / "events", run_id="run"
    )
    config = json.loads(command[command.index("--kv-transfer-config") + 1])

    assert parsed.active_kv_streaming is False
    assert config["kv_connector_extra_config"]["store_admission_mode"] == "all"


def test_active_kv_mode_allows_context_larger_than_gpu_apc_geometry():
    args = Namespace(
        max_model_len=4096,
        gpu_blocks=160,
        block_size=16,
        active_kv_streaming=True,
        active_kv_scratch_blocks=64,
        store_admission_mode="adaptive",
    )
    requests = [{"prompt_tokens": 4001, "output_tokens": 32}]
    validate_native_geometry(args, requests)

    args.active_kv_scratch_blocks = 32
    with pytest.raises(ValueError, match="exactly 64 scratch blocks"):
        validate_native_geometry(args, requests)

    args.active_kv_streaming = False
    args.active_kv_scratch_blocks = 0
    with pytest.raises(ValueError, match="2560-token GPU cache geometry"):
        validate_native_geometry(args, requests)


def test_explicit_lru_capacity_failure_mode_bypasses_only_gpu_static_check():
    args = Namespace(
        max_model_len=4096,
        gpu_blocks=160,
        block_size=16,
        active_kv_streaming=False,
        allow_gpu_capacity_failure=False,
    )
    requests = [{"prompt_tokens": 4001, "output_tokens": 32}]
    with pytest.raises(ValueError, match="2560-token GPU cache geometry"):
        validate_native_geometry(args, requests)

    allowed = parse_args(
        [
            "--model-path", "model", "--trace", "requests.jsonl",
            "--output-dir", "out", "--policy", "lru",
            "--workload-gpu-blocks", "160",
            "--allow-gpu-capacity-failure",
        ]
    )
    assert allowed.allow_gpu_capacity_failure is True
    validate_native_geometry(allowed, requests)
    allowed.max_model_len = 4000
    with pytest.raises(ValueError, match="below workload request length"):
        validate_native_geometry(allowed, requests)


def test_native_geometry_rejects_model_length_larger_than_gpu_cache():
    args = Namespace(
        max_model_len=4096,
        gpu_blocks=160,
        block_size=16,
        active_kv_streaming=False,
    )
    requests = [{"prompt_tokens": 1600, "output_tokens": 32}]
    with pytest.raises(ValueError, match="2560-token GPU cache geometry"):
        validate_native_geometry(args, requests)
    args.max_model_len = 2048
    validate_native_geometry(args, requests)


def test_capacity_family_value_is_scored_blocks_with_equal_pressure_geometry():
    point = build_capacity_point(960)

    assert point.point_id == "canonical-capacity-960-blocks"
    assert {node.block_count for node in point.nodes} == {160}
    learn = [node for node in point.nodes if "learn" in node.content_id]
    shift = [node for node in point.nodes if "shift" in node.content_id]
    assert len(learn) == len(shift) == 6
    assert sum(node.block_count for node in learn) == 960
    assert sum(node.block_count for node in shift) == 960
    assert {request.phase for request in point.requests} == {
        "learn",
        "shift",
        "recall",
        "reshift",
        "rerecall",
    }
    assert [request.leaf_id for request in point.requests[:4]] == [
        "capacity-learn-0",
        "capacity-learn-1",
        "capacity-learn-2",
        "capacity-learn-3",
    ]
    assert {request.suffix_blocks for request in point.requests} == {0}
    assert {request.suffix_tokens for request in point.requests} == {1}
    assert len(point.requests) == 60

    minimum = build_capacity_point(6)
    intermediate = build_capacity_point(720)
    assert {node.block_count for node in minimum.nodes} == {1}
    assert {node.block_count for node in intermediate.nodes} == {120}

    with pytest.raises(ValueError, match="at least 6"):
        build_capacity_point(0)
    with pytest.raises(ValueError, match="divide evenly"):
        build_capacity_point(7)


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
    assert comparison["diagnostic_only"] is True
    assert results[0]["success"] is True
    assert results[0]["error"] == ""
    assert results[0]["cross_run_text_match"] is False


def test_same_server_output_probe_is_invalid_until_executed() -> None:
    pending = build_output_qualification(
        {"output_probe": {"required": True, "score_phases": ["recall"]}}
    )
    assert pending["required"] is True
    assert pending["valid"] is False
    assert "probe_request_failed" in pending["invalid_reasons"]
    assert build_output_qualification({"output_probe": {"required": False}})[
        "valid"
    ] is True


def _capacity_relative_manifest() -> dict:
    return {
        "output_probe": {
            "required": True,
            "expected_source": "any_reused",
            "qualification_mode": "fixed_precision_relative",
        },
        "capacity_experiment": {
            "schema_version": "saver.capacity-single-variable.v1",
            "invariant_id": "fixed-6-score-roots-equal-pressure-5-phases-v5",
        },
    }


def _capacity_probe_run() -> dict:
    return {
        "target_request_id": "capacity-target",
        "reference_boundary_tokens": 48,
        "measured_target": {
            "request_id": "capacity-target",
            "success": True,
            "text": "cached-output",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "cached_tokens": 48,
        },
        "reference_rows": [
            {
                "request_id": "probe-prime-capacity-target",
                "success": True,
                "text": "cold-output",
                "prompt_tokens": 64,
                "output_tokens": 2,
                "cached_tokens": 0,
            },
            {
                "request_id": "probe-reference-capacity-target",
                "success": True,
                "text": "cached-output",
                "prompt_tokens": 64,
                "output_tokens": 2,
                "cached_tokens": 48,
            },
        ],
    }


def _valid_external_load_telemetry() -> dict:
    return {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [],
        }
    }


def test_capacity_relative_output_accepts_cold_prime_divergence() -> None:
    qualification = build_output_qualification(
        _capacity_relative_manifest(),
        _capacity_probe_run(),
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is True
    assert qualification["target_matches_reference"] is True
    assert qualification["cold_prime_output_diagnostic"] == {
        "diagnostic_only": True,
        "matches_measured_target": False,
        "matches_gpu_reference": False,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("text", "different-cached-output"),
        ("prompt_tokens", 63),
        ("output_tokens", 3),
        ("cached_tokens", 32),
    ),
)
def test_capacity_relative_output_rejects_target_reference_divergence(
    field, value
) -> None:
    probe_run = _capacity_probe_run()
    probe_run["reference_rows"][1][field] = value

    qualification = build_output_qualification(
        _capacity_relative_manifest(),
        probe_run,
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is False
    assert "target_output_mismatch" in qualification["invalid_reasons"]


def test_capacity_relative_output_requires_cold_prime() -> None:
    probe_run = _capacity_probe_run()
    probe_run["reference_rows"][0]["cached_tokens"] = 16

    qualification = build_output_qualification(
        _capacity_relative_manifest(),
        probe_run,
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is False
    assert "gpu_reference_prime_not_cold" in qualification["invalid_reasons"]


def test_default_output_qualification_keeps_strict_cold_semantics() -> None:
    manifest = _capacity_relative_manifest()
    del manifest["output_probe"]["qualification_mode"]

    qualification = build_output_qualification(
        manifest,
        _capacity_probe_run(),
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is False
    assert "target_output_mismatch" in qualification["invalid_reasons"]
    assert "gpu_reference_output_mismatch" in qualification["invalid_reasons"]
    assert qualification["cold_prime_output_diagnostic"]["diagnostic_only"] is False


def test_non_capacity_manifest_cannot_enable_relative_output_qualification() -> None:
    manifest = _capacity_relative_manifest()
    del manifest["capacity_experiment"]

    qualification = build_output_qualification(
        manifest,
        _capacity_probe_run(),
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is False
    assert "target_output_mismatch" in qualification["invalid_reasons"]
    assert "gpu_reference_output_mismatch" in qualification["invalid_reasons"]


def test_same_server_probe_uses_gpu_reference_and_external_target(monkeypatch) -> None:
    calls = []
    events = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        events.append(str(request["request_id"]))
        role = str(request["request_id"]).split("-", 2)[1]
        return {
            "request_id": request["request_id"],
            "success": True,
            "error": "",
            "text": "same",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0 if role == "prime" else 48,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(64)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: events.append("reset") or True,
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(ClientTimeout=lambda **_kwargs: None, ClientSession=lambda **_kwargs: _ClientSession()),
    )
    args = Namespace(
        request_timeout=5.0, host="127.0.0.1", port=1,
        served_model_name="test", model_route=[], model_path=Path("model"),
    )
    request = {
        "request_id": "recall-one", "phase": "recall", "prompt": "x",
        "prompt_tokens": 64, "output_tokens": 2,
    }
    manifest = {
        "point_id": "point",
        "score_phases": ["recall"],
        "output_probe": {
            "required": True,
            "score_phases": ["recall"],
            "target_request_id": "recall-one",
            "expected_source": "cpu_primary",
        },
    }
    probe_run = asyncio.run(
        run_output_probe(
            args,
            [request],
            [{
                "request_id": "recall-one",
                "success": True,
                "error": "",
                "text": "same",
                "prompt_tokens": 64,
                "output_tokens": 2,
                "cached_tokens": 48,
            }],
            manifest,
        )
    )
    qualification = build_output_qualification(
        manifest,
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-recall-one-0-server", [(0, "cpu_primary")])
                ],
            }
        },
    )
    assert qualification["valid"] is True
    assert events == [
        "reset",
        "probe-prime-recall-one",
        "probe-reference-recall-one",
    ]
    assert len(calls) == 2
    assert calls[0]["cache_salt"] == calls[1]["cache_salt"]
    assert all("probe-target-" not in row["request_id"] for row in calls)
    assert calls[0]["prompt"] == list(range(64))
    assert calls[0]["prompt_tokens"] == 64
    assert calls[0]["output_tokens"] == 2
    assert calls[1]["prompt"] == list(range(64))
    assert qualification["reference_cached_tokens"] == 48
    assert qualification["target_matches_reference"] is True
    assert qualification["observed_target_sources"] == ["cpu_primary"]

    probe_run["reference_rows"][1]["cached_tokens"] = 32
    qualification = build_output_qualification(
        manifest,
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-recall-one-0-server", [(0, "cpu_primary")])
                ],
            }
        },
    )
    assert qualification["valid"] is False
    assert "gpu_reference_cache_boundary_mismatch" in qualification["invalid_reasons"]
    assert build_output_qualification(
        manifest,
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-recall-one-0-server", [(0, "cpu_primary")])
                ],
            }
        },
        {"valid": True},
    )["valid"] is False
    isolated = build_output_qualification(
        manifest,
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-recall-one-0-server", [(0, "cpu_primary")])
                ],
            }
        },
        {
            "comparison_mode": (
                "cold_root_external_vs_same_boundary_gpu_reference"
            ),
            "valid": True,
        },
    )
    assert isolated["valid"] is True
    assert isolated["invalid_reasons"] == []
    probe_run["reference_rows"][1]["text"] = "different"
    still_invalid = build_output_qualification(
        manifest,
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-recall-one-0-server", [(0, "cpu_primary")])
                ],
            }
        },
        {
            "comparison_mode": (
                "cold_root_external_vs_same_boundary_gpu_reference"
            ),
            "valid": True,
        },
    )
    assert still_invalid["valid"] is False
    assert "gpu_reference_output_mismatch" in still_invalid["invalid_reasons"]


def test_same_server_probe_stops_when_gpu_reset_returns_false(monkeypatch) -> None:
    async def unexpected_completion(*_args, **_kwargs):
        pytest.fail("probe completion ran after a failed cache reset")

    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(64)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: False,
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._completion", unexpected_completion
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(ClientTimeout=lambda **_kwargs: None),
    )
    request = {
        "request_id": "recall-one",
        "phase": "recall",
        "prompt": "x",
        "prompt_tokens": 64,
        "output_tokens": 2,
    }
    measured = {
        "request_id": "recall-one",
        "success": True,
        "text": "same",
        "prompt_tokens": 64,
        "output_tokens": 2,
        "cached_tokens": 48,
    }
    manifest = {
        "point_id": "point",
        "output_probe": {
            "required": True,
            "target_request_id": "recall-one",
            "expected_source": "any_reused",
        },
    }
    args = Namespace(
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
        model_route=[],
        model_path=Path("model"),
    )

    probe_run = asyncio.run(
        run_output_probe(args, [request], [measured], manifest)
    )

    assert probe_run["error"] == "gpu_prefix_cache_reset_failed"
    assert probe_run["reset_error"] == "reset_prefix_cache returned false"


def test_inherited_gpu_oracle_uses_real_target_and_active_terminal(
    tmp_path,
) -> None:
    target_id = "active-kv-long-target"
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    oracle_target = {
        "request_id": target_id,
        "success": True,
        "error": "",
        "text": "same",
        "prompt_tokens": 4001,
        "output_tokens": 32,
        "cached_tokens": 2560,
    }
    (oracle / "requests.jsonl").write_text(
        json.dumps(oracle_target) + "\n", encoding="utf-8"
    )
    (oracle / "result.json").write_text(
        json.dumps(
            {
                "physical_prefix_reuse": {
                    "per_request": [
                        {
                            "request_id": target_id,
                            "valid": True,
                            "gpu_local_prefix_tokens": 2560,
                            "external_tokens": 0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    request = {
        "request_id": target_id,
        "phase": "active-context",
        "prompt": "x",
        "prompt_tokens": 4001,
        "output_tokens": 32,
        "block_tokens": 16,
    }
    measured = {**oracle_target}
    manifest = {
        "block_tokens": 16,
        "score_phases": ["active-context"],
        "output_probe": {
            "required": True,
            "comparison_mode": (
                "measured_target_vs_inherited_gpu_reference"
            ),
            "target_request_id": target_id,
            "expected_source": "active_cpu_stream",
        },
    }
    args = Namespace(output_oracle_dir=oracle)

    probe_run = asyncio.run(
        run_output_probe(args, [request], [measured], manifest)
    )
    assert probe_run["reference_target"] == oracle_target
    assert "reference_rows" not in probe_run
    assert asyncio.run(
        run_output_isolation(args, [request], probe_run)
    ) is None

    saver = {
        "active_kv_streaming": {
            "available": True,
            "valid": True,
            "completed_request_signatures": [
                {
                    "request_id": f"cmpl-{target_id}-0-server",
                    "source_blocks": 160,
                    "completed_layers": 36,
                    "h2d_bytes": 194641920,
                    "success": True,
                }
            ],
        }
    }
    qualified = build_output_qualification(manifest, probe_run, saver)
    assert qualified["valid"] is True
    assert qualified["reference_cached_tokens"] == 2560
    assert qualified["observed_target_sources"] == ["active_cpu_stream"]

    resident = build_output_qualification(
        manifest,
        probe_run,
        {
            "active_kv_streaming": {
                "available": False,
                "valid": True,
                "completed_request_signatures": [],
            },
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        f"cmpl-{target_id}-0-server",
                        [(position, "cpu_primary") for position in range(160)],
                    )
                ],
            },
        },
    )
    assert resident["valid"] is True
    assert resident["observed_target_sources"] == ["cpu_primary"]

    resident_ssd = build_output_qualification(
        manifest,
        probe_run,
        {
            "active_kv_streaming": {
                "available": False,
                "valid": True,
                "completed_request_signatures": [],
            },
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        f"cmpl-{target_id}-0-server",
                        [(position, "ssd_promotion") for position in range(160)],
                    )
                ],
            },
        },
    )
    assert resident_ssd["valid"] is False
    assert resident_ssd["observed_target_sources"] == []

    probe_run["reference_physical_target"]["external_tokens"] = 16
    external_oracle = build_output_qualification(manifest, probe_run, saver)
    assert external_oracle["valid"] is False
    assert "gpu_reference_not_gpu_resident" in external_oracle["invalid_reasons"]

    probe_run["reference_physical_target"]["external_tokens"] = 0
    probe_run["reference_target"]["text"] = "different"
    wrong_text = build_output_qualification(manifest, probe_run, saver)
    assert wrong_text["valid"] is False
    assert "target_output_mismatch" in wrong_text["invalid_reasons"]


@pytest.mark.parametrize(
    "scenario",
    (
        "active_kv_parent_chain",
        "active_kv_shared_branch",
        "active_kv_tier_growing",
    ),
)
def test_inactive_active_context_probe_primes_parent_boundary(
    monkeypatch, scenario: str
) -> None:
    calls = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        return {
            "request_id": request["request_id"],
            "success": True,
            "error": "",
            "text": "same",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0 if "prime" in request["request_id"] else 1280,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    token_ids = {"parent": list(range(1281)), "target": list(range(2497))}
    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, prompt: token_ids[prompt],
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: True,
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(
            ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: _ClientSession(),
        ),
    )
    parent = {
        "request_id": "active-kv-boundary-root",
        "phase": "active-context",
        "scenario": scenario,
        "prompt": "parent",
        "prompt_tokens": 1281,
        "output_tokens": 32,
    }
    target = {
        "request_id": "active-kv-boundary-child",
        "parent_request_id": parent["request_id"],
        "phase": "active-context",
        "scenario": scenario,
        "prompt": "target",
        "prompt_tokens": 2497,
        "output_tokens": 32,
    }
    measured = {
        "request_id": target["request_id"],
        "success": True,
        "error": "",
        "text": "same",
        "prompt_tokens": 2497,
        "output_tokens": 32,
        "cached_tokens": 1280,
    }
    manifest = {
        "point_id": "active-kv-boundary",
        "output_probe": {
            "required": True,
            "comparison_mode": "measured_target_vs_inherited_gpu_reference",
            "target_request_id": target["request_id"],
            "expected_source": "gpu_local",
        },
    }
    args = Namespace(
        active_kv_streaming=False,
        output_oracle_dir=None,
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
        model_route=[],
        model_path=Path("model"),
    )

    probe = asyncio.run(
        run_output_probe(args, [parent, target], [measured], manifest)
    )

    assert probe["comparison_mode"] == (
        "measured_target_vs_same_boundary_gpu_reference"
    )
    assert calls[0]["prompt"] == token_ids["parent"]
    assert calls[0]["prompt_tokens"] == 1281
    assert calls[0]["output_tokens"] == 32
    assert calls[1]["prompt"] == token_ids["target"]
    assert calls[0]["cache_salt"] == calls[1]["cache_salt"]
    assert probe["reference_boundary_tokens"] == 1280


def test_output_isolation_replays_full_token_ids_after_gpu_reset(monkeypatch) -> None:
    calls = []
    resets = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        return {
            "request_id": request["request_id"],
            "success": True,
            "error": "",
            "text": "gpu-reference",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "cached_tokens": 48,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(64)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: resets.append(True),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(
            ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: _ClientSession(),
        ),
    )
    args = Namespace(
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
        model_route=[],
        model_path=Path("model"),
    )
    request = {
        "request_id": "recall-one",
        "phase": "recall",
        "prompt": "x",
        "prompt_tokens": 64,
        "output_tokens": 2,
    }
    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            {
                "target_request_id": "recall-one",
                "expected_source": "ssd_promotion",
                "measured_target": {"cached_tokens": 48, "text": "external"},
                "reference_rows": [
                    {"text": "prime"},
                    {"cached_tokens": 48, "text": "gpu-reference"},
                ],
            },
        )
    )

    assert resets == [True]
    assert calls[0]["prompt"] == list(range(64))
    assert "cache_salt" not in calls[0]
    assert isolation["target_matches_gpu_reference"] is True

    qualified = qualify_output_isolation(
        isolation,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        "cmpl-probe-external-recall-one-0-server",
                        [(0, "cpu_primary")],
                    )
                ],
            }
        },
    )
    assert qualified["observed_external_sources"] == ["cpu_primary"]
    assert qualified["source_qualified"] is False
    assert qualified["valid"] is False


def test_output_isolation_synthesizes_boundary_for_independent_root(
    monkeypatch,
) -> None:
    calls = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        request_id = str(request["request_id"])
        return {
            "request_id": request_id,
            "success": True,
            "error": "",
            "text": "same-output",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0 if "prime" in request_id else 128,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(129)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(
            ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: _ClientSession(),
        ),
    )
    args = Namespace(
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
        model_route=[],
        model_path=Path("model"),
    )
    request = {
        "request_id": "independent",
        "phase": "recall",
        "prompt": "root",
        "prompt_tokens": 129,
        "block_tokens": 16,
        "output_tokens": 2,
    }

    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            {
                "target_request_id": "independent",
                "expected_source": "cpu_primary",
                "measured_target": {
                    "cached_tokens": 128,
                    "text": "same-output",
                    "prompt_tokens": 129,
                    "output_tokens": 2,
                },
                "reference_rows": [
                    {"text": "prime"},
                    {
                        "cached_tokens": 112,
                        "text": "same-output",
                        "prompt_tokens": 129,
                        "output_tokens": 2,
                    },
                ],
            },
        )
    )

    assert isolation is not None
    assert isolation["root_request_id"] == "independent"
    assert isolation["expected_cached_tokens"] == 128
    assert [call["prompt_tokens"] for call in calls] == [129, 128, 129]
    assert [call["prompt"] for call in calls] == [
        list(range(129)),
        list(range(128)),
        list(range(129)),
    ]


def test_output_isolation_replays_earliest_cold_root_then_gpu_reference(
    monkeypatch,
) -> None:
    calls = []
    resets = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        request_id = str(request["request_id"])
        return {
            "request_id": request_id,
            "success": True,
            "error": "",
            "text": "same-root-output",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0 if "prime" in request_id else 32,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, prompt: list(
            range(33 if prompt == "root" else 49)
        ),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args: resets.append(True),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(
            ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: _ClientSession(),
        ),
    )
    args = Namespace(
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
        model_route=[],
        model_path=Path("model"),
    )
    requests = [
        {
            "request_id": "B01",
            "phase": "learn",
            "prompt": "root",
            "prompt_tokens": 33,
            "block_tokens": 16,
            "output_tokens": 32,
        },
        {
            "request_id": "B02",
            "parent_request_id": "B01",
            "phase": "pressure",
            "prompt": "middle",
            "prompt_tokens": 49,
            "block_tokens": 16,
            "output_tokens": 2,
        },
        {
            "request_id": "B09",
            "parent_request_id": "B02",
            "phase": "recall",
            "prompt": "target",
            "prompt_tokens": 64,
            "block_tokens": 16,
            "output_tokens": 2,
        },
    ]
    isolation = asyncio.run(
        run_output_isolation(
            args,
            requests,
            {
                "target_request_id": "B09",
                "expected_source": "ssd_promotion",
                "measured_target": {
                    "cached_tokens": 48,
                    "text": "same-target-output",
                    "prompt_tokens": 64,
                    "output_tokens": 2,
                },
                "reference_rows": [
                    {"text": "prime"},
                    {
                        "cached_tokens": 64,
                        "text": "same-target-output",
                        "prompt_tokens": 64,
                        "output_tokens": 2,
                    },
                ],
            },
        )
    )
    assert resets == [True]
    assert len(calls) == 3
    assert [call["prompt"] for call in calls] == [
        list(range(34)),
        list(range(33)),
        list(range(34)),
    ]
    assert [call["prompt_tokens"] for call in calls] == [34, 33, 34]
    assert [call["output_tokens"] for call in calls] == [32, 1, 32]
    assert "cache_salt" not in calls[0]
    assert calls[1]["cache_salt"] == calls[2]["cache_salt"]
    assert isolation["root_request_id"] == "B01"
    assert isolation["expected_cached_tokens"] == 32

    isolation_metrics = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature(
                    "cmpl-probe-root-external-B09-B01-0-server",
                    [(0, "cpu_primary")],
                )
            ],
        }
    }
    qualified = qualify_output_isolation(isolation, isolation_metrics)
    assert qualified["observed_external_sources"] == ["cpu_primary"]
    assert qualified["source_qualified"] is True
    assert qualified["boundary_qualified"] is True
    assert qualified["valid"] is True
    isolation["external_row"]["cached_tokens"] = 16
    isolation["gpu_reference"]["cached_tokens"] = 16
    assert qualify_output_isolation(
        isolation, isolation_metrics
    )["boundary_qualified"] is False


def test_output_isolation_rejects_a_different_cached_boundary() -> None:
    isolation = {
        "expected_source": "ssd_promotion",
        "expected_cached_tokens": 48,
        "external_row": {
            "request_id": "probe-external-recall-one",
            "success": True,
            "text": "same",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "cached_tokens": 32,
        },
        "gpu_reference": {
            "request_id": "probe-reference-recall-one",
            "success": True,
            "text": "same",
            "prompt_tokens": 64,
            "output_tokens": 2,
            "cached_tokens": 48,
        },
        "target_matches_gpu_reference": True,
    }
    qualified = qualify_output_isolation(
        isolation,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        "cmpl-probe-external-recall-one-0-server",
                        [(0, "ssd_promotion")],
                    )
                ],
            }
        },
    )

    assert qualified["source_qualified"] is True
    assert qualified["boundary_qualified"] is False
    assert qualified["valid"] is False


def test_gpu_local_output_isolation_requires_valid_source_telemetry() -> None:
    row = {
        "success": True,
        "text": "same",
        "prompt_tokens": 64,
        "output_tokens": 2,
        "cached_tokens": 48,
    }
    isolation = {
        "expected_source": "gpu_local",
        "expected_cached_tokens": 48,
        "external_row": {**row, "request_id": "external"},
        "gpu_reference": {**row, "request_id": "reference"},
        "target_matches_gpu_reference": True,
    }

    qualified = qualify_output_isolation(
        isolation,
        {"external_gpu_loads": {"valid": False}},
    )

    assert qualified["source_qualified"] is True
    assert qualified["telemetry_valid"] is False
    assert qualified["valid"] is False


def test_gpu_local_output_probe_requires_cached_target():
    manifest = {
        "output_probe": {
            "required": True,
            "expected_source": "gpu_local",
        }
    }
    probe_run = {
        "expected_source": "gpu_local",
        "reference_rows": [
            {"success": True, "request_id": "prime", "cached_tokens": 0, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
            {"success": True, "request_id": "reference", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
        ],
        "measured_target": {"success": True, "request_id": "target", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
    }
    qualification = build_output_qualification(
        manifest,
        probe_run,
        {"external_gpu_loads": {"valid": True, "completed_request_signatures": []}},
    )
    assert qualification["valid"] is True
    probe_run["measured_target"]["cached_tokens"] = 0
    assert build_output_qualification(
        manifest,
        probe_run,
        {"external_gpu_loads": {"valid": True, "completed_request_signatures": []}},
    )["valid"] is False


def test_external_output_probe_rejects_probe_only_source():
    probe_run = {
        "expected_source": "ssd_promotion",
        "reference_rows": [
            {"success": True, "request_id": "prime", "cached_tokens": 0, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
            {"success": True, "request_id": "reference", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
        ],
        "measured_target": {"success": True, "request_id": "target", "cached_tokens": 0, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
    }
    qualification = build_output_qualification(
        {"output_probe": {"required": True, "expected_source": "ssd_promotion"}},
        probe_run,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-reference-0-server", [(0, "ssd_promotion")])
                ],
            }
        },
    )
    assert qualification["valid"] is False
    assert "target_external_load_not_observed" in qualification["invalid_reasons"]
    assert "gpu_reference_used_external_load" in qualification["invalid_reasons"]


@pytest.mark.parametrize("source", [None, "cpu_primary", "ssd_promotion"])
def test_any_reused_output_probe_accepts_gpu_or_external_source(source):
    target = {
        "success": True,
        "request_id": "target",
        "cached_tokens": 6 if source is None else 0,
        "text": "x",
        "prompt_tokens": 8,
        "output_tokens": 2,
    }
    signatures = [] if source is None else [
        _signature("cmpl-target-0-server", [(0, source)])
    ]
    qualification = build_output_qualification(
        {"output_probe": {"required": True, "expected_source": "any_reused"}},
        {
            "expected_source": "any_reused",
            "reference_rows": [
                {"success": True, "request_id": "prime", "cached_tokens": 0, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
                {"success": True, "request_id": "reference", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
            ],
            "measured_target": target,
        },
        {"external_gpu_loads": {"valid": True, "completed_request_signatures": signatures}},
    )
    assert qualification["valid"] is True


def test_any_external_output_probe_requires_external_source():
    probe_run = {
        "expected_source": "any_external",
        "reference_rows": [
            {"success": True, "request_id": "prime", "cached_tokens": 0, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
            {"success": True, "request_id": "reference", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
        ],
        "measured_target": {"success": True, "request_id": "target", "cached_tokens": 6, "text": "x", "prompt_tokens": 8, "output_tokens": 2},
    }
    manifest = {"output_probe": {"required": True, "expected_source": "any_external"}}
    no_external = {"external_gpu_loads": {"valid": True, "completed_request_signatures": []}}
    assert build_output_qualification(manifest, probe_run, no_external)["valid"] is False
    external = {"external_gpu_loads": {"valid": True, "completed_request_signatures": [_signature("cmpl-target-0-server", [(0, "cpu_primary")])]}}
    assert build_output_qualification(manifest, probe_run, external)["valid"] is True


def test_native_exit_requires_physical_output_and_tier_qualification():
    result = {
        "requests": {"failed": 0},
        "physical_prefix_reuse": {"valid": True},
        "output_qualification": {"required": True, "valid": True},
        "tier_pressure_qualification": {"valid": True},
    }
    assert native_result_succeeded(result) is True
    for section in (
        "physical_prefix_reuse",
        "output_qualification",
        "tier_pressure_qualification",
    ):
        failed = {key: dict(value) for key, value in result.items()}
        failed[section]["valid"] = False
        assert native_result_succeeded(failed) is False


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
    assert results[0]["success"] is True
    assert results[0]["error"] == ""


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
    class _ClientSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(
            ClientTimeout=lambda **_kwargs: None,
            ClientSession=lambda **_kwargs: _ClientSession(),
        ),
    )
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


def test_replay_waits_for_parent_but_keeps_independent_session_concurrent(monkeypatch):
    timeline = []

    async def fake_completion(_session, *, request, **_kwargs):
        timeline.append(("start", request["request_id"], asyncio.get_running_loop().time()))
        await asyncio.sleep(0.02 if request["request_id"] == "parent" else 0)
        timeline.append(("finish", request["request_id"], asyncio.get_running_loop().time()))
        now = asyncio.get_running_loop().time()
        return {
            "request_id": request["request_id"], "success": True, "error": "",
            "text": "x", "prompt_tokens": 1, "output_tokens": 1,
            "cached_tokens": 0, "ttft_s": 0.001, "e2e_s": 0.002,
            "started": now, "finished": now,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setitem(
        sys.modules,
        "aiohttp",
        SimpleNamespace(ClientTimeout=lambda **_kwargs: None, ClientSession=lambda **_kwargs: _ClientSession()),
    )
    requests = [
        {"request_id": "parent", "phase": "learn", "prompt_tokens": 1, "output_tokens": 1, "arrival_offset_ms": 0.0},
        {"request_id": "independent", "phase": "learn", "prompt_tokens": 1, "output_tokens": 1, "arrival_offset_ms": 0.0},
        {"request_id": "child", "phase": "learn", "prompt_tokens": 1, "output_tokens": 1, "arrival_offset_ms": 0.0, "depends_on_request_id": "parent"},
    ]
    args = Namespace(request_rate=None, max_concurrency=3, request_timeout=5.0, host="127.0.0.1", port=1, served_model_name="test")
    rows = asyncio.run(replay(args, requests, {"arrival_process": {"request_rate": 3.0}}))
    times = {(event, request_id): when for event, request_id, when in timeline}
    assert times[("start", "independent")] < times[("finish", "parent")]
    assert times[("start", "child")] >= times[("finish", "parent")]
    assert rows[2]["dependency_wait_s"] > 0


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


def _signature_with_latency(
    request_id: str,
    positions: list[tuple[int, str]],
    per_physical_key_block_latency_us: float,
) -> dict:
    signature = _signature(request_id, positions)
    physical_blocks = len(signature["key_sources"])
    physical_tokens = physical_blocks * signature["block_tokens"]
    signature["external_kv_access_latency_us"] = {
        "schema_version": "saver.external-kv-access-latency.v1",
        "available": True,
        "valid": True,
        "invalid_reasons": [],
        "batch_latency_us": (
            per_physical_key_block_latency_us * physical_blocks
        ),
        "per_physical_key_block_latency_us": (
            per_physical_key_block_latency_us
        ),
        "physical_key_blocks": physical_blocks,
        "physical_key_tokens": physical_tokens,
    }
    return signature


def test_output_probe_selects_real_successful_scored_source() -> None:
    requests = [
        {"request_id": "learn", "phase": "learn"},
        {"request_id": "failed", "phase": "recall"},
        {"request_id": "repeat", "phase": "recall"},
        {"request_id": "selected", "phase": "rerecall"},
    ]
    results = [
        {"request_id": "learn", "success": True, "cached_tokens": 16},
        {"request_id": "failed", "success": False, "cached_tokens": 16},
        {"request_id": "repeat", "success": True, "cached_tokens": 16},
        {"request_id": "selected", "success": True, "cached_tokens": 16},
    ]
    manifest = {
        "score_phases": ["recall", "rerecall"],
        "capacity_experiment": {
            "score_request_ids": ["failed", "selected"],
        },
        "output_probe": {
            "required": True,
            "expected_source": "ssd_promotion",
        },
    }
    metrics = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature("failed", [(0, "ssd_promotion")]),
                _signature("selected", [(0, "ssd_promotion")]),
            ],
        }
    }

    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "selected"}

    manifest["output_probe"]["target_request_id"] = "learn"
    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {
        "target_request_id": "learn",
        "error": "probe_target_not_scored",
    }
    manifest["output_probe"]["target_request_id"] = "missing"
    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "missing", "error": "probe_target_missing"}


def test_tier_pressure_requires_geometry_and_cpu_to_ssd_store_path():
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "capacity_blocks": {"gpu": 160, "cpu": 192, "ssd": 224},
                "expected_zone_by_phase": {"ssd-spill": "ssd", "recall": "ssd"}
            }
        }
    }
    requests = [{"request_id": "recall-one", "phase": "recall"}]
    valid = evaluate_tier_pressure_qualification(
        manifest,
        requests,
        {
            "event_successes": {
                "cpu_store_complete": 2,
                "ssd_store_complete": 2,
            },
            "cache_geometry": {
                "valid": True,
                "gpu_logical_blocks": 160,
                "cpu_logical_blocks": 192,
                "ssd_logical_blocks": 224,
            },
            "tier_store_path": {"cpu_ssd_overlap_key_blocks": 2},
        },
    )
    assert valid is not None and valid["valid"] is True
    assert valid["ssd_recall_request_ids"] == []
    assert valid["observed_request_ids_by_phase"] == {"recall": []}

    invalid = evaluate_tier_pressure_qualification(manifest, requests, {})
    assert invalid is not None and invalid["valid"] is False
    assert invalid["invalid_reasons"] == [
        "cache_geometry_not_observed",
        "cpu_store_not_observed",
        "ssd_store_not_observed",
        "cpu_ssd_store_path_not_observed",
    ]


@pytest.mark.parametrize(
    ("source", "expected_valid"),
    ((None, False), ("cpu_primary", True), ("ssd_promotion", True)),
)
def test_tier_pressure_recall_requires_completed_external_load(
    source: str | None,
    expected_valid: bool,
) -> None:
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "capacity_blocks": {"gpu": 160, "cpu": 192, "ssd": 224},
                "expected_zone_by_phase": {"recall": "ssd"},
                "physical_qualification": {
                    "recall_requires_completed_external_load": True,
                },
            }
        }
    }
    signatures = (
        []
        if source is None
        else [_signature("cmpl-recall-one-0-server", [(0, source)])]
    )
    qualification = evaluate_tier_pressure_qualification(
        manifest,
        [{"request_id": "recall-one", "phase": "recall"}],
        {
            "event_successes": {
                "cpu_store_complete": 1,
                "ssd_store_complete": 1,
            },
            "cache_geometry": {
                "valid": True,
                "gpu_logical_blocks": 160,
                "cpu_logical_blocks": 192,
                "ssd_logical_blocks": 224,
            },
            "tier_store_path": {"cpu_ssd_overlap_key_blocks": 1},
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": signatures,
            },
        },
    )

    assert qualification is not None
    assert qualification["valid"] is expected_valid
    assert qualification["completed_external_recall_request_ids"] == (
        [] if source is None else ["recall-one"]
    )
    if source is None:
        assert qualification["invalid_reasons"] == [
            "recall_completed_external_load_not_observed"
        ]


def test_tier_pressure_uses_contract_phase_names_for_external_recall() -> None:
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "capacity_blocks": {"gpu": 160, "cpu": 192, "ssd": 224},
                "expected_zone_by_phase": {"epoch-3": "cpu"},
                "physical_qualification": {
                    "recall_requires_completed_external_load": True,
                },
            }
        }
    }
    qualification = evaluate_tier_pressure_qualification(
        manifest,
        [{"request_id": "child", "phase": "epoch-3"}],
        {
            "event_successes": {
                "cpu_store_complete": 1,
                "ssd_store_complete": 1,
            },
            "cache_geometry": {
                "valid": True,
                "gpu_logical_blocks": 160,
                "cpu_logical_blocks": 192,
                "ssd_logical_blocks": 224,
            },
            "tier_store_path": {"cpu_ssd_overlap_key_blocks": 1},
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("child", [(0, "cpu_primary")])
                ],
            },
        },
    )
    assert qualification is not None and qualification["valid"] is True
    assert qualification["completed_external_recall_request_ids"] == ["child"]


def test_materialized_reuse_includes_dependency_generated_continuation() -> None:
    requests = [
        {
            "request_id": "parent",
            "prompt": "A" * 16,
            "block_tokens": 4,
            "eligible_reuse_tokens": 0,
        },
        {
            "request_id": "child",
            "prompt": "A" * 16 + "B" * 8 + "C",
            "block_tokens": 4,
            "eligible_reuse_tokens": 16,
            "parent_request_id": "parent",
        },
    ]
    results = [
        {"request_id": "parent", "text": "B" * 8},
        {"request_id": "child", "text": ""},
    ]
    measured = materialized_reuse_boundaries(
        requests, results, _CharacterTokenizer()
    )
    assert measured[1]["eligible_reuse_tokens"] == 24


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


def test_native_external_kv_access_latency_uses_actual_physical_weights():
    requests = [
        {"request_id": "one"},
        {"request_id": "two"},
    ]
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature_with_latency(
                    "one",
                    [(0, "cpu_primary"), (1, "cpu_primary")],
                    10.0,
                ),
                _signature_with_latency(
                    "two",
                    [(0, "ssd_promotion")],
                    40.0,
                ),
            ],
        }
    }

    metric = build_native_external_kv_access_latency(requests, saver)

    assert metric["valid"] is True
    assert metric["batch_count"] == 2
    assert metric["physical_key_blocks"] == 6
    assert metric["physical_key_tokens"] == 96
    assert metric["mean"] == pytest.approx(20.0)
    assert metric["physical_key_block_weighted_mean"] == pytest.approx(20.0)
    assert metric["physical_key_token_weighted_mean"] == pytest.approx(20.0)
    assert metric["by_source"]["cpu_primary"] == {
        "available": True,
        "physical_key_blocks": 4,
        "physical_key_tokens": 64,
        "mean": 10.0,
    }
    assert metric["by_source"]["ssd_promotion"] == {
        "available": True,
        "physical_key_blocks": 2,
        "physical_key_tokens": 32,
        "mean": 40.0,
    }
    assert "not time to first token (TTFT)" in metric["definition"]


def test_gpu_local_reuse_has_unavailable_external_latency_not_zero():
    requests = [{"request_id": "one"}]
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [],
        }
    }

    metric = build_native_external_kv_access_latency(requests, saver)

    assert metric["available"] is False
    assert metric["mean"] is None
    assert metric["by_source"]["cpu_primary"]["mean"] is None
    assert metric["by_source"]["ssd_promotion"]["mean"] is None


def test_gpu_only_prefix_remains_valid_in_active_mode_without_external_events():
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
        active_kv_streaming=True,
    )

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 32


def test_active_streamed_tokens_are_excluded_from_ordinary_physical_reuse():
    active_blocks = 80
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [],
        },
        "active_kv_streaming": {
            "available": True,
            "valid": True,
            "completed_request_signatures": [
                {
                    "request_id": "cmpl-target-0-server",
                    "source_blocks": active_blocks,
                    "completed_layers": 36,
                    "h2d_bytes": 1,
                    "success": True,
                }
            ],
        },
    }
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [1280],
            "errors": [""],
            "input_lens": [1281],
            "output_lens": [32],
        },
        [
            {
                "request_id": "target",
                "prompt_tokens": 1281,
                "eligible_reuse_tokens": 1280,
                "output_tokens": 32,
                "block_tokens": 16,
                "phase": "active-context",
            }
        ],
        saver,
        active_kv_streaming=True,
        required_active_request_ids={"target"},
    )

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 0
    assert metric["ordinary_reused_tokens"] == 0
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 0
    assert metric["per_request"][0]["active_streamed_tokens"] == (
        active_blocks * 16
    )
    assert saver["active_kv_streaming"]["completed_request_signatures"][0][
        "source_blocks"
    ] == active_blocks


def test_active_mode_accepts_complete_cpu_resident_load() -> None:
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [1280],
            "errors": [""],
            "input_lens": [2497],
            "output_lens": [32],
        },
        [
            {
                "request_id": "target",
                "prompt_tokens": 2497,
                "eligible_reuse_tokens": 1280,
                "output_tokens": 32,
                "block_tokens": 16,
                "phase": "active-context",
            }
        ],
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        "cmpl-target-0-server",
                        [(position, "cpu_primary") for position in range(80)],
                    )
                ],
            },
            "active_kv_streaming": {
                "available": False,
                "valid": True,
                "completed_request_signatures": [],
            },
        },
        active_kv_streaming=True,
    )

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 1280
    assert metric["per_request"][0]["external_tokens"] == 1280


@pytest.mark.parametrize(
    ("external_source", "external_blocks", "active_blocks"),
    (("ssd_promotion", 80, 0), ("cpu_primary", 40, 40)),
)
def test_active_mode_rejects_non_resident_source_combinations(
    external_source, external_blocks, active_blocks
) -> None:
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [1280],
            "errors": [""],
            "input_lens": [2497],
            "output_lens": [32],
        },
        [
            {
                "request_id": "target",
                "prompt_tokens": 2497,
                "eligible_reuse_tokens": 1280,
                "output_tokens": 32,
                "block_tokens": 16,
                "phase": "active-context",
            }
        ],
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        "cmpl-target-0-server",
                        [
                            (position, external_source)
                            for position in range(external_blocks)
                        ],
                    )
                ],
            },
            "active_kv_streaming": {
                "available": bool(active_blocks),
                "valid": True,
                "completed_request_signatures": (
                    [
                        {
                            "request_id": "cmpl-target-0-server",
                            "source_blocks": active_blocks,
                            "completed_layers": 36,
                            "h2d_bytes": 1,
                            "success": True,
                        }
                    ]
                    if active_blocks
                    else []
                ),
            },
        },
        active_kv_streaming=True,
        required_active_request_ids={"target"},
    )

    assert metric["valid"] is False
    assert metric["invalid_reasons"] == ["active_kv_physical_source_incomplete"]


@pytest.mark.parametrize(
    "active",
    (
        {"available": False, "valid": True, "completed_request_signatures": []},
        {
            "available": True,
            "valid": True,
            "completed_request_signatures": [
                {
                    "request_id": "cmpl-target-0-server",
                    "source_blocks": 64,
                    "completed_layers": 36,
                    "h2d_bytes": 1,
                    "success": True,
                }
            ],
        },
    ),
)
def test_active_cached_tokens_require_matching_successful_signature(active):
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [1280],
            "errors": [""],
            "input_lens": [1281],
            "output_lens": [32],
        },
        [
            {
                "request_id": "target",
                "prompt_tokens": 1281,
                "eligible_reuse_tokens": 1280,
                "output_tokens": 32,
                "block_tokens": 16,
                "phase": "active-context",
            }
        ],
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [],
            },
            "active_kv_streaming": active,
        },
        active_kv_streaming=True,
        required_active_request_ids={"target"},
    )

    assert metric["valid"] is False
    assert metric["invalid_reasons"] == ["active_kv_physical_source_incomplete"]


def test_invalid_or_excess_active_streaming_invalidates_physical_reuse():
    raw = {
        "cached_tokens": [1280],
        "errors": [""],
        "input_lens": [1281],
        "output_lens": [32],
    }
    requests = [
        {
            "request_id": "target",
            "prompt_tokens": 1281,
            "eligible_reuse_tokens": 1280,
            "output_tokens": 32,
            "block_tokens": 16,
            "phase": "active-context",
        }
    ]
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [],
        },
        "active_kv_streaming": {
            "available": True,
            "valid": False,
            "invalid_reasons": ["target:active_kv_incomplete"],
            "completed_request_signatures": [],
        },
    }
    invalid = build_native_physical_prefix_reuse(raw, requests, saver)
    assert invalid["valid"] is False
    assert invalid["invalid_reasons"] == ["target:active_kv_incomplete"]

    saver["active_kv_streaming"] = {
        "available": True,
        "valid": True,
        "completed_request_signatures": [
            {
                "request_id": "target",
                "source_blocks": 81,
                "completed_layers": 36,
                "h2d_bytes": 1,
                "success": True,
            }
        ],
    }
    excess = build_native_physical_prefix_reuse(raw, requests, saver)
    assert excess["valid"] is False
    assert excess["invalid_reasons"] == [
        "active_streamed_tokens_exceed_cached_tokens"
    ]


def test_output_probe_events_do_not_enter_measured_physical_reuse():
    metric = build_native_physical_prefix_reuse(
        {
            "cached_tokens": [32], "errors": [""],
            "input_lens": [64], "output_lens": [2],
        },
        [{
            "request_id": "one", "prompt_tokens": 64,
            "eligible_reuse_tokens": 64, "output_tokens": 2,
            "block_tokens": 16, "phase": "recall",
        }],
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature(
                        "cmpl-probe-target-one-0-server",
                        [(0, "cpu_primary")],
                    )
                ],
            }
        },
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

    assert metric["valid"] is False
    assert metric["invalid_reasons"] == ["external_logical_position_unavailable"]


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
