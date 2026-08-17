from __future__ import annotations

import asyncio
import json
import socket
import sys
import urllib.request
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.runtime.adaptive_metrics import (
    build_native_external_kv_access_latency,
    build_native_physical_prefix_reuse,
    select_physical_prefix_reuse,
)
from src.runtime.adaptive_trace import (
    ExecutionSchedule,
    ScheduledRequest,
    ScheduledWindow,
    verify_canonical_token_lcp,
)
from src.runtime.native_runner import (
    _completion,
    _ensure_server_port_free,
    _model_for_request,
    _reset_prefix_cache,
    build_output_qualification,
    compare_outputs,
    evaluate_tier_pressure_qualification,
    native_result_succeeded,
    qualify_output_isolation,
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


def test_external_prefix_reset_uses_connector_reset_query(monkeypatch) -> None:
    calls = []

    class _Response:
        def __enter__(self): return self
        def __exit__(self, *_args): return None

        def read(self): return b"true"

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    args = Namespace(
        host="127.0.0.1",
        port=8000,
        request_timeout=3.0,
    )

    assert _reset_prefix_cache(args, reset_external=True) is True
    assert calls == [
        ("http://127.0.0.1:8000/reset_prefix_cache?reset_external=true", 3.0)
    ]


class _CharacterTokenizer:
    name_or_path = "character-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


async def _no_quiescence_wait(_request_id: str, _started_ns: int) -> dict:
    return {}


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

    allowed = Namespace(
        max_model_len=4096,
        gpu_blocks=160,
        block_size=16,
        active_kv_streaming=False,
        allow_gpu_capacity_failure=True,
    )
    validate_native_geometry(allowed, requests)
    allowed.max_model_len = 4000
    with pytest.raises(ValueError, match="below workload request length"):
        validate_native_geometry(allowed, requests)


def test_native_geometry_compares_real_request_not_configured_model_ceiling():
    args = Namespace(
        max_model_len=4096,
        gpu_blocks=160,
        block_size=16,
        active_kv_streaming=False,
    )
    requests = [{"prompt_tokens": 1600, "output_tokens": 32}]
    validate_native_geometry(args, requests)
    requests = [{"prompt_tokens": 2544, "output_tokens": 17}]
    with pytest.raises(
        ValueError, match="workload request length 2561 exceeds the 2560-token"
    ):
        validate_native_geometry(args, requests)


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
        self.calls = []

    def post(self, *_args, **_kwargs):
        self.calls.append((_args, _kwargs))
        return _Response(self._chunks)


def test_completion_accepts_complete_sse_and_rejects_incomplete_stream():
    request = {"request_id": "one", "prompt": "x", "prompt_tokens": 1, "output_tokens": 1}
    complete = (
        b'data: {"choices":[{"text":"y","finish_reason":"length"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,'
        b'"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
        b'data: [DONE]\n\n'
    )
    session = _Session([complete])
    result = asyncio.run(
        _completion(session, url="http://test", model="model", request=request)
    )
    assert result["success"] is True
    assert result["text"] == "y"
    assert session.calls[0][1]["json"]["add_special_tokens"] is False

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
        "comparison_mode": "measured_target_vs_same_boundary_gpu_reference",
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


def test_output_qualification_accepts_actual_target_substitution() -> None:
    manifest = _capacity_relative_manifest()
    manifest["output_probe"]["target_request_id"] = "registered-target"
    probe_run = _capacity_probe_run()

    qualification = build_output_qualification(
        manifest,
        probe_run,
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is True
    assert "probe_target_contract_mismatch" not in qualification["invalid_reasons"]


def test_inherited_output_qualification_keeps_data_checks_for_target_substitution() -> None:
    manifest = {
        "output_probe": {
            "required": True,
            "target_request_id": "registered-target",
            "expected_source": "active_cpu_stream",
        }
    }
    probe_run = {
        "comparison_mode": "measured_target_vs_inherited_gpu_reference",
        "target_request_id": "substituted-target",
        "measured_target": {},
        "reference_target": {},
        "reference_physical_target": {},
    }

    qualification = build_output_qualification(manifest, probe_run, {})

    assert qualification["valid"] is False
    assert "probe_target_contract_mismatch" not in qualification["invalid_reasons"]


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


def test_same_boundary_output_qualification_uses_boundary_prime() -> None:
    manifest = _capacity_relative_manifest()
    del manifest["output_probe"]["qualification_mode"]

    qualification = build_output_qualification(
        manifest,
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


def test_same_boundary_probe_does_not_require_capacity_contract() -> None:
    manifest = _capacity_relative_manifest()
    del manifest["capacity_experiment"]

    qualification = build_output_qualification(
        manifest,
        _capacity_probe_run(),
        _valid_external_load_telemetry(),
    )

    assert qualification["valid"] is True
    assert qualification["target_matches_reference"] is True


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
        lambda _args, **_kwargs: events.append("reset") or True,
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
    assert calls[0]["prompt"] == list(range(48))
    assert calls[0]["prompt_tokens"] == 48
    assert calls[0]["output_tokens"] == 1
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
            "qualification_path": "strict_external",
            "valid": True,
        },
    )
    assert isolated["valid"] is True
    assert isolated["invalid_reasons"] == []
    probe_run["reference_rows"][1]["text"] = "different"
    target_mismatch = build_output_qualification(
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
            "qualification_path": "strict_external",
            "valid": True,
        },
    )
    assert target_mismatch["valid"] is True
    assert target_mismatch["invalid_reasons"] == []


def test_same_server_probe_stops_when_gpu_reset_returns_false(monkeypatch) -> None:
    async def unexpected_completion(*_args, **_kwargs):
        pytest.fail("probe completion ran after a failed cache reset")

    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(64)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args, **_kwargs: False,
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
        run_output_isolation(
            args,
            [request],
            probe_run,
            wait_for_quiescence=_no_quiescence_wait,
        )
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
        lambda _args, **_kwargs: True,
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
    assert calls[0]["prompt"] == token_ids["target"][:1280]
    assert calls[0]["prompt_tokens"] == 1280
    assert calls[0]["output_tokens"] == 1
    assert calls[1]["prompt"] == token_ids["target"]
    assert calls[0]["cache_salt"] == calls[1]["cache_salt"]
    assert probe["reference_boundary_tokens"] == 1280


def test_output_isolation_uses_measured_boundary_for_text_mismatch(
    monkeypatch,
) -> None:
    calls = []
    resets = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        prime = "prime" in str(request["request_id"])
        filler = "filler" in str(request["request_id"])
        return {
            "request_id": request["request_id"],
            "success": True,
            "error": "",
            "text": "cold-prime" if prime else "isolated-output",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": 0 if prime or filler else 208,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(1169)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args, **_kwargs: resets.append(True) or True,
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
        gpu_blocks=160,
        block_size=16,
        max_model_len=1439,
    )
    request = {
        "request_id": "recall-one",
        "phase": "recall",
        "prompt": "x",
        "prompt_tokens": 1169,
        "output_tokens": 2,
    }
    probe_run = {
        "target_request_id": "recall-one",
        "expected_source": "cpu_primary",
        "reference_boundary_tokens": 208,
        "measured_target": {
            "request_id": "recall-one",
            "success": True,
            "text": "concurrent-output",
            "prompt_tokens": 1169,
            "output_tokens": 2,
            "cached_tokens": 208,
        },
        "reference_rows": [
            {
                "request_id": "probe-prime-recall-one",
                "success": True,
                "text": "old-gpu-output",
                "prompt_tokens": 1169,
                "output_tokens": 2,
                "cached_tokens": 0,
            },
            {
                "request_id": "probe-reference-recall-one",
                "success": True,
                "text": "old-gpu-output",
                "prompt_tokens": 1169,
                "output_tokens": 2,
                "cached_tokens": 1152,
            },
        ],
    }
    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            probe_run,
            wait_for_quiescence=_no_quiescence_wait,
        )
    )

    assert resets == [True, True]
    assert [call["prompt_tokens"] for call in calls] == [
        208,
        1024,
        1024,
        512,
        1169,
        208,
        1169,
    ]
    assert calls[0]["prompt"] == list(range(208))
    assert calls[1]["prompt"] == list(range(1024))
    assert calls[2]["prompt"] == [index % 1169 for index in range(1024, 2048)]
    assert calls[3]["prompt"] == [index % 1169 for index in range(2048, 2560)]
    assert calls[4]["prompt"] == list(range(1169))
    assert calls[5]["prompt"] == list(range(208))
    assert calls[6]["prompt"] == list(range(1169))
    assert calls[0]["cache_salt"] == calls[4]["cache_salt"]
    assert calls[5]["cache_salt"] == calls[6]["cache_salt"]
    assert len({calls[index]["cache_salt"] for index in (0, 1, 2, 3, 5)}) == 5
    assert isolation["expected_cached_tokens"] == 208
    assert isolation["block_tokens"] == 16
    assert isolation["expected_cached_blocks"] == 13
    assert isolation["filler_block_counts"] == [64, 64, 32]
    assert isolation["filler_prompt_tokens"] == [1024, 1024, 512]
    assert len(isolation["fillers"]) == 3


def test_output_isolation_grows_large_prime_and_waits_for_store(
    monkeypatch,
) -> None:
    calls = []
    resets = []
    waited = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        request_id = str(request["request_id"])
        if "prime-0" in request_id or "filler" in request_id:
            cached_tokens = 0
        elif "prime-1" in request_id:
            cached_tokens = 1024
        else:
            cached_tokens = 1488
        return {
            "request_id": request_id,
            "success": True,
            "error": "",
            "text": "same-output",
            "prompt_tokens": request["prompt_tokens"],
            "output_tokens": request["output_tokens"],
            "cached_tokens": cached_tokens,
        }

    async def wait_for_quiescence(request_id, started_ns):
        waited.append((request_id, started_ns))
        return {}

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    def fake_reset(_args, **kwargs):
        resets.append(dict(kwargs))
        return True

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(1503)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        fake_reset,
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
        gpu_blocks=160,
        block_size=16,
        max_model_len=1535,
    )
    request = {
        "request_id": "shared-target",
        "phase": "recall",
        "prompt": "target",
        "prompt_tokens": 1503,
        "output_tokens": 32,
    }
    probe_run = {
        "target_request_id": "shared-target",
        "expected_source": "ssd_promotion",
            "measured_target": {
                "request_id": "shared-target",
                "success": True,
            "text": "measured-output",
            "prompt_tokens": 1503,
            "output_tokens": 32,
            "cached_tokens": 1488,
        },
        "reference_rows": [
            {
                "success": True,
                "text": "reference-output",
                "prompt_tokens": 1503,
                "output_tokens": 32,
                "cached_tokens": 0,
            },
            {
                "success": True,
                "text": "reference-output",
                "prompt_tokens": 1503,
                "output_tokens": 32,
                "cached_tokens": 1488,
            },
        ],
    }

    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            probe_run,
            wait_for_quiescence=wait_for_quiescence,
        )
    )

    assert isolation["prime_block_counts"] == [64, 29]
    assert isolation["prime_prompt_tokens"] == [1024, 1488]
    assert isolation["filler_block_counts"] == [64, 64, 32]
    assert [call["prompt_tokens"] for call in calls] == [
        1024,
        1488,
        1488,
        1024,
        1024,
        512,
        1503,
        1024,
        1488,
        1503,
    ]
    target_token_ids = list(range(1503))
    assert calls[0]["prompt"] == target_token_ids[:1024]
    assert calls[1]["prompt"] == target_token_ids[:1488]
    assert calls[2]["prompt"] == target_token_ids[:1488]
    assert calls[6]["prompt"] == target_token_ids
    assert calls[7]["prompt"] == target_token_ids[:1024]
    assert calls[8]["prompt"] == target_token_ids[:1488]
    assert calls[2]["prompt_tokens"] == 1488
    assert calls[9]["prompt"] == target_token_ids
    assert [row["cached_tokens"] for row in isolation["external_prime_steps"]] == [
        0,
        1024,
    ]
    assert [row["cached_tokens"] for row in isolation["reference_prime_steps"]] == [
        0,
        1024,
    ]
    assert isolation["external_reuse"]["success"] is True
    assert isolation["external_reuse"]["prompt_tokens"] == 1488
    assert resets == [{"reset_external": True}, {}, {}]
    assert [request_id for request_id, _started in waited] == [
        call["request_id"] for call in calls
    ]
    assert (
        calls[0]["cache_salt"]
        == calls[1]["cache_salt"]
        == calls[2]["cache_salt"]
        == calls[6]["cache_salt"]
    )
    assert (
        calls[7]["cache_salt"]
        == calls[8]["cache_salt"]
        == calls[9]["cache_salt"]
    )

    saver_metrics = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature(
                    "cmpl-recall-one-0-server",
                    [(0, "cpu_primary")],
                ),
                _signature(
                    "probe-external-shared-target-shared-target",
                    [(position, "ssd_promotion") for position in range(93)],
                ),
                _signature(
                    "probe-external-reuse-shared-target-shared-target",
                    [(position, "ssd_promotion") for position in range(93)],
                ),
            ],
        }
    }
    qualified = qualify_output_isolation(
        isolation,
        saver_metrics,
    )
    assert qualified["observed_external_sources"] == ["ssd_promotion"]
    assert qualified["observed_external_positions"][
        isolation["external_row"]["request_id"]
    ] == list(range(93))
    assert qualified["observed_external_positions"][
        isolation["external_reuse"]["request_id"]
    ] == list(range(93))
    assert qualified["observed_prime_sources"] == []
    assert qualified["observed_reference_sources"] == []
    assert qualified["boundary_qualified"] is True
    assert qualified["qualification_path"] == "strict_external"
    assert qualified["valid"] is True

    output = build_output_qualification(
        {
            "output_probe": {
                "required": True,
                "expected_source": "any_reused",
            }
        },
        probe_run,
        saver_metrics,
        qualified,
    )
    assert output["valid"] is True
    assert output["invalid_reasons"] == []
    assert output["target_matches_reference"] is False


@pytest.mark.parametrize(
    ("position_pairs", "expected_valid"),
    (([0], False), ([0, 1], True)),
)
def test_output_isolation_requires_complete_external_positions(
    position_pairs, expected_valid
) -> None:
    row = {
        "success": True,
        "text": "same",
        "prompt_tokens": 32,
        "output_tokens": 2,
        "cached_tokens": 32,
    }
    isolation = {
        "comparison_mode": (
            "cold_root_external_vs_same_boundary_gpu_reference"
        ),
        "expected_source": "cpu_primary",
        "expected_cached_tokens": 32,
        "block_tokens": 16,
        "expected_cached_blocks": 2,
        "prime_prompt_tokens": [32],
        "filler_prompt_tokens": [32],
        "measured_target": {**row, "request_id": "target"},
        "external_prime_steps": [
            {
                "request_id": "external-prime",
                "success": True,
                "prompt_tokens": 32,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "fillers": [
            {
                "request_id": "filler",
                "success": True,
                "prompt_tokens": 32,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "external_row": {**row, "request_id": "external"},
        "reference_prime_steps": [
            {
                "request_id": "reference-prime",
                "success": True,
                "prompt_tokens": 32,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "gpu_reference": {**row, "request_id": "gpu-reference"},
    }
    signature = _signature(
        "cmpl-external-0-server", [(0, "cpu_primary")]
    )
    signature["key_position_pairs"] = [
        {"logical_position": position} for position in position_pairs
    ]
    qualified = qualify_output_isolation(
        isolation,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [signature],
            }
        },
    )

    assert qualified["observed_external_positions"]["external"] == position_pairs
    assert qualified["external_qualified"] is expected_valid
    assert qualified["valid"] is expected_valid


@pytest.mark.parametrize("expected_source", ("gpu_local", "any_reused"))
def test_output_isolation_accepts_gpu_local_measured_boundary(
    monkeypatch, expected_source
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
            "cached_tokens": 192
            if "gpu-reference" in request_id
            else 0,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(977)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args, **_kwargs: True,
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
        gpu_blocks=4,
        block_size=16,
        max_model_len=979,
    )
    request = {
        "request_id": "tool-target",
        "phase": "recall",
        "prompt": "tool prompt",
        "prompt_tokens": 977,
        "output_tokens": 2,
    }
    probe_run = {
        "target_request_id": "tool-target",
        "expected_source": expected_source,
        "reference_boundary_tokens": 192,
        "measured_target": {
            "request_id": "tool-target",
            "success": True,
            "text": "same-output",
            "prompt_tokens": 977,
            "output_tokens": 2,
            "cached_tokens": 192,
        },
        "reference_rows": [
            {
                "request_id": "probe-prime-tool-target",
                "success": True,
                "text": "same-output",
                "prompt_tokens": 977,
                "output_tokens": 2,
                "cached_tokens": 0,
            },
            {
                "request_id": "probe-reference-tool-target",
                "success": True,
                "text": "same-output",
                "prompt_tokens": 977,
                "output_tokens": 2,
                "cached_tokens": 960,
            },
        ],
    }
    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            probe_run,
            wait_for_quiescence=_no_quiescence_wait,
        )
    )

    assert [call["prompt_tokens"] for call in calls] == [192, 64, 977, 192, 977]
    assert [call["cache_salt"] for call in calls] == [
        calls[0]["cache_salt"],
        calls[1]["cache_salt"],
        calls[0]["cache_salt"],
        calls[3]["cache_salt"],
        calls[3]["cache_salt"],
    ]
    assert len({calls[index]["cache_salt"] for index in (0, 1, 3)}) == 3
    assert calls[0]["prompt"] == list(range(192))
    assert calls[1]["prompt"] == list(range(64))
    assert calls[2]["prompt"] == list(range(977))
    assert calls[3]["prompt"] == list(range(192))
    assert calls[4]["prompt"] == list(range(977))
    assert isolation["filler_block_counts"] == [4]
    assert isolation["filler_prompt_tokens"] == [64]
    assert len(isolation["fillers"]) == 1
    assert isolation["expected_source"] == expected_source
    assert isolation["measured_target"] == probe_run["measured_target"]

    saver_metrics = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [],
        }
    }
    qualified = qualify_output_isolation(isolation, saver_metrics)
    assert qualified["observed_target_sources"] == []
    assert qualified["observed_external_sources"] == []
    assert qualified["external_qualified"] is False
    assert qualified["gpu_local_target_qualified"] is True
    assert qualified["qualification_path"] == "gpu_local_target"
    assert qualified["valid"] is True

    manifest = {
        "output_probe": {
            "required": True,
            "expected_source": expected_source,
        }
    }
    output = build_output_qualification(
        manifest, probe_run, saver_metrics, qualified
    )
    assert output["valid"] is True
    assert output["invalid_reasons"] == []

    probe_run["reference_rows"][0]["text"] = "old-mismatch"
    probe_run["reference_rows"][1]["text"] = "old-mismatch"
    mismatched = build_output_qualification(
        manifest, probe_run, saver_metrics, qualified
    )
    assert mismatched["valid"] is False
    assert "target_output_mismatch" in mismatched["invalid_reasons"]


@pytest.mark.parametrize("failure", ("text", "boundary", "source"))
def test_gpu_local_output_isolation_rejects_target_mismatch(failure) -> None:
    measured_target = {
        "request_id": "target",
        "success": True,
        "text": "same",
        "prompt_tokens": 977,
        "output_tokens": 2,
        "cached_tokens": 192,
    }
    reference = {
        **measured_target,
        "request_id": "reference",
    }
    if failure == "text":
        measured_target["text"] = "different"
    elif failure == "boundary":
        measured_target["cached_tokens"] = 176
    signatures = (
        [_signature("cmpl-target-0-server", [(0, "cpu_primary")])]
        if failure == "source"
        else []
    )
    qualified = qualify_output_isolation(
        {
            "comparison_mode": (
                "cold_root_external_vs_same_boundary_gpu_reference"
            ),
            "expected_source": "any_reused",
            "expected_cached_tokens": 192,
            "block_tokens": 16,
            "expected_cached_blocks": 12,
            "prime_prompt_tokens": [192],
            "measured_target": measured_target,
            "external_row": {
                **reference,
                "request_id": "external",
                "cached_tokens": 0,
            },
            "external_prime_steps": [
                {
                    "request_id": "prime",
                    "success": True,
                    "prompt_tokens": 192,
                    "output_tokens": 1,
                    "cached_tokens": 0,
                }
            ],
            "fillers": [
                {
                    "request_id": "filler",
                    "success": True,
                    "prompt_tokens": 64,
                    "output_tokens": 1,
                    "cached_tokens": 0,
                }
            ],
            "reference_prime_steps": [
                {
                    "request_id": "reference-prime",
                    "success": True,
                    "prompt_tokens": 192,
                    "output_tokens": 1,
                    "cached_tokens": 0,
                }
            ],
            "filler_prompt_tokens": [64],
            "gpu_reference": reference,
        },
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": signatures,
            }
        },
    )

    assert qualified["gpu_local_target_qualified"] is False
    assert qualified["qualification_path"] is None
    assert qualified["valid"] is False


def test_output_isolation_uses_target_boundary_for_independent_root(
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
            "cached_tokens": 0
            if "prime" in request_id or "filler" in request_id
            else 128,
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
        lambda _args, **_kwargs: True,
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
        gpu_blocks=4,
        block_size=16,
        max_model_len=131,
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
            wait_for_quiescence=_no_quiescence_wait,
        )
    )

    assert isolation is not None
    assert isolation["root_request_id"] == "independent"
    assert isolation["expected_cached_tokens"] == 128
    assert [call["prompt_tokens"] for call in calls] == [128, 64, 129, 128, 129]
    assert [call["prompt"] for call in calls] == [
        list(range(128)),
        list(range(64)),
        list(range(129)),
        list(range(128)),
        list(range(129)),
    ]
    assert len({call["cache_salt"] for call in calls}) == 3
    assert calls[0]["cache_salt"] == calls[2]["cache_salt"]
    assert calls[3]["cache_salt"] == calls[4]["cache_salt"]


def test_output_isolation_replays_target_then_gpu_reference(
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
            "cached_tokens": 0
            if "prime" in request_id or "filler" in request_id
            else 48,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, prompt: list(
            range(33 if prompt == "root" else 64)
        ),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args, **_kwargs: resets.append(True) or True,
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
        gpu_blocks=4,
        block_size=16,
        max_model_len=66,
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
            wait_for_quiescence=_no_quiescence_wait,
        )
    )
    assert resets == [True, True]
    assert len(calls) == 5
    assert [call["prompt"] for call in calls] == [
        list(range(48)),
        list(range(64)),
        list(range(64)),
        list(range(48)),
        list(range(64)),
    ]
    assert [call["prompt_tokens"] for call in calls] == [48, 64, 64, 48, 64]
    assert [call["output_tokens"] for call in calls] == [1, 1, 2, 1, 2]
    assert calls[0]["cache_salt"] == calls[2]["cache_salt"]
    assert calls[3]["cache_salt"] == calls[4]["cache_salt"]
    assert len({calls[index]["cache_salt"] for index in (0, 1, 3)}) == 3
    assert isolation["root_request_id"] == "B09"
    assert isolation["expected_cached_tokens"] == 48

    isolation_metrics = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature(
                    "cmpl-probe-external-B09-B09-0-server",
                    [(position, "cpu_primary") for position in range(3)],
                )
            ],
        }
    }
    qualified = qualify_output_isolation(isolation, isolation_metrics)
    assert qualified["observed_external_sources"] == ["cpu_primary"]
    assert qualified["source_qualified"] is True
    assert qualified["boundary_qualified"] is True
    assert qualified["qualification_path"] == "strict_external"
    assert qualified["valid"] is True
    isolation["external_row"]["cached_tokens"] = 16
    isolation["gpu_reference"]["cached_tokens"] = 16
    assert qualify_output_isolation(
        isolation, isolation_metrics
    )["boundary_qualified"] is False


@pytest.mark.parametrize(
    ("failed_role", "expected_calls", "expected_resets"),
    (
        ("external-prime", ["external-prime"], [True]),
        (
            "filler-0",
            ["external-prime", "filler-0"],
            [True],
        ),
        (
            "filler-1",
            ["external-prime", "filler-0", "filler-1"],
            [True],
        ),
        (
            "reference-prime",
            [
                "external-prime",
                "filler-0",
                "filler-1",
                "external",
                "reference-prime",
            ],
            [True, True],
        ),
    ),
)
def test_output_isolation_stops_on_failed_request(
    monkeypatch, failed_role, expected_calls, expected_resets
) -> None:
    calls = []
    resets = []

    async def fake_completion(_session, *, request, **_kwargs):
        calls.append(dict(request))
        parts = str(request["request_id"]).split("-")
        if parts[1] == "filler":
            role = f"filler-{parts[2]}"
        elif parts[1] in {"external", "reference"} and parts[2] == "prime":
            role = "-".join(parts[1:3])
        else:
            role = parts[1]
        success = role != failed_role
        return {
            "request_id": request["request_id"],
            "success": success,
            "error": "failed" if not success else "",
            "text": "same" if success else "",
            "prompt_tokens": request["prompt_tokens"] if success else 0,
            "output_tokens": request["output_tokens"] if success else 0,
            "cached_tokens": 0
            if role in {
                "external-prime",
                "filler-0",
                "filler-1",
                "reference-prime",
            }
            else 32,
        }

    class _ClientSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None

    monkeypatch.setattr("src.runtime.native_runner._completion", fake_completion)
    monkeypatch.setattr(
        "src.runtime.native_runner._prompt_token_ids",
        lambda _model_path, _prompt: list(range(16)),
    )
    monkeypatch.setattr(
        "src.runtime.native_runner._reset_gpu_prefix_cache",
        lambda _args, **_kwargs: resets.append(True) or True,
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
        gpu_blocks=2,
        block_size=16,
        max_model_len=17,
    )
    request = {
        "request_id": "target",
        "phase": "recall",
        "prompt": "target",
        "prompt_tokens": 16,
        "output_tokens": 1,
    }
    isolation = asyncio.run(
        run_output_isolation(
            args,
            [request],
            {
                "target_request_id": "target",
                "expected_source": "cpu_primary",
                "measured_target": {
                    "success": True,
                    "text": "measured",
                    "prompt_tokens": 16,
                    "output_tokens": 1,
                    "cached_tokens": 16,
                },
                "reference_rows": [{"text": "reference"}, {"text": "reference"}],
            },
            wait_for_quiescence=_no_quiescence_wait,
        )
    )

    call_roles = []
    for call in calls:
        parts = call["request_id"].split("-")
        if parts[1] == "filler":
            call_roles.append(f"filler-{parts[2]}")
        elif parts[1] in {"external", "reference"} and parts[2] == "prime":
            call_roles.append("-".join(parts[1:3]))
        else:
            call_roles.append(parts[1])
    assert call_roles == expected_calls
    assert resets == expected_resets
    assert isolation["error"] in {
        "external_isolation_request_failed",
        "gpu_reference_request_failed",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    (("text", "different"), ("cached_tokens", 192)),
)
def test_output_isolation_rejects_text_or_boundary_divergence(
    field, value
) -> None:
    row = {
        "success": True,
        "text": "same",
        "prompt_tokens": 1169,
        "output_tokens": 2,
        "cached_tokens": 208,
    }
    isolation = {
        "comparison_mode": (
            "cold_root_external_vs_same_boundary_gpu_reference"
        ),
        "expected_cached_tokens": 208,
        "block_tokens": 16,
        "expected_cached_blocks": 13,
        "prime_prompt_tokens": [208],
        "external_row": {**row, "request_id": "external"},
        "external_prime_steps": [
            {
                "request_id": "prime",
                "success": True,
                "prompt_tokens": 208,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "fillers": [
            {
                "request_id": "filler",
                "success": True,
                "prompt_tokens": 64,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "reference_prime_steps": [
            {
                "request_id": "reference-prime",
                "success": True,
                "prompt_tokens": 208,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "filler_prompt_tokens": [64],
        "gpu_reference": {**row, "request_id": "reference", field: value},
    }
    qualified = qualify_output_isolation(
        isolation,
        {
            "external_gpu_loads": {
                "valid": True,
                "completed_request_signatures": [
                    _signature("cmpl-external-0-server", [(0, "cpu_primary")])
                ],
            }
        },
    )

    assert qualified["source_qualified"] is True
    assert qualified["boundary_qualified"] is False
    assert qualified["valid"] is False


def test_output_isolation_requires_valid_source_telemetry() -> None:
    row = {
        "success": True,
        "text": "same",
        "prompt_tokens": 64,
        "output_tokens": 2,
        "cached_tokens": 48,
    }
    isolation = {
        "comparison_mode": (
            "cold_root_external_vs_same_boundary_gpu_reference"
        ),
        "expected_cached_tokens": 48,
        "block_tokens": 16,
        "expected_cached_blocks": 3,
        "prime_prompt_tokens": [48],
        "external_row": {**row, "request_id": "external"},
        "external_prime_steps": [
            {
                "request_id": "prime",
                "success": True,
                "prompt_tokens": 48,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "fillers": [
            {
                "request_id": "filler",
                "success": True,
                "prompt_tokens": 64,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "reference_prime_steps": [
            {
                "request_id": "reference-prime",
                "success": True,
                "prompt_tokens": 48,
                "output_tokens": 1,
                "cached_tokens": 0,
            }
        ],
        "filler_prompt_tokens": [64],
        "gpu_reference": {**row, "request_id": "reference"},
    }

    qualified = qualify_output_isolation(
        isolation,
        {"external_gpu_loads": {"valid": False}},
    )

    assert qualified["source_qualified"] is False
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
        "scored_physical_prefix_reuse": {"valid": True},
        "event_barrier": {"valid": True},
        "server_process_identity": {"valid": True},
        "output_qualification": {"required": True, "valid": True},
        "tier_pressure_qualification": {"valid": True},
    }
    assert native_result_succeeded(result) is True
    matched_reference = {
        **result,
        "output_comparison": {
            "reference": "/tmp/lru/result.json",
            "comparison_executed": True,
            "contract_match": True,
            "all_match": True,
        },
    }
    assert native_result_succeeded(matched_reference) is True
    for field in ("comparison_executed", "contract_match", "all_match"):
        failed_comparison = {
            **matched_reference,
            "output_comparison": {
                **matched_reference["output_comparison"],
                field: False,
            },
        }
        assert native_result_succeeded(failed_comparison) is False
    for section in (
        "scored_physical_prefix_reuse",
        "event_barrier",
        "server_process_identity",
        "output_qualification",
        "tier_pressure_qualification",
    ):
        failed = result.copy()
        failed[section] = dict(result[section])
        failed[section]["valid"] = False
        assert native_result_succeeded(failed) is False


def test_reference_result_file_uses_sibling_requests_and_common_contract(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "requests.jsonl").write_text(
        json.dumps({"request_id": "one", "text": "expected"}) + "\n",
        encoding="utf-8",
    )
    (reference / "result.json").write_text(
        json.dumps(
            {
                "arm_id": "lru",
                "git": {"commit": "reference", "dirty": False},
                "common_execution_contract": {"point_id": "shared"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    results = [{"request_id": "one", "text": "expected", "success": True, "error": ""}]

    comparison = compare_outputs(
        results,
        reference / "result.json",
        {"point_id": "shared"},
    )

    assert comparison["contract_match"] is True
    assert comparison["comparison_executed"] is True
    assert comparison["all_match"] is True
    assert results[0]["success"] is True
    assert results[0]["error"] == ""


def test_replay_keeps_arrival_dispatch_open_and_enforces_phase_barrier(monkeypatch):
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
    schedule = ExecutionSchedule(
        rows=tuple(requests),
        windows=(
            ScheduledWindow(
                window_id="window-learn",
                role="warmup",
                score=False,
                barrier_before=False,
                request_start_index=0,
                request_end_index=2,
                first_arrival_offset_ms=0.0,
                last_arrival_offset_ms=1.0,
            ),
            ScheduledWindow(
                window_id="window-shift",
                role="score",
                score=True,
                barrier_before=True,
                request_start_index=2,
                request_end_index=3,
                first_arrival_offset_ms=2.0,
                last_arrival_offset_ms=2.0,
            ),
        ),
        requests=(
            ScheduledRequest(
                request_index=0,
                request_id="learn-0",
                window_id="window-learn",
                window_role="warmup",
                score=False,
                global_arrival_offset_ms=0.0,
            ),
            ScheduledRequest(
                request_index=1,
                request_id="learn-1",
                window_id="window-learn",
                window_role="warmup",
                score=False,
                global_arrival_offset_ms=1.0,
            ),
            ScheduledRequest(
                request_index=2,
                request_id="shift-0",
                window_id="window-shift",
                window_role="score",
                score=True,
                global_arrival_offset_ms=2.0,
            ),
        ),
    )
    args = Namespace(
        max_concurrency=1,
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
    )
    rows = asyncio.run(replay(args, schedule))
    start_learn_one = min(
        time
        for event, rid, time in timeline
        if event == "start" and rid == "learn-1"
    )
    finish_learn_zero = max(
        time
        for event, rid, time in timeline
        if event == "finish" and rid == "learn-0"
    )
    finish_learn = max(time for event, rid, time in timeline if event == "finish" and rid.startswith("learn"))
    start_shift = min(time for event, rid, time in timeline if event == "start" and rid.startswith("shift"))
    assert start_learn_one < finish_learn_zero
    assert start_shift >= finish_learn
    assert all(row["slo_ttft_s"] >= row["ttft_s"] for row in rows)
    assert rows[2]["window_index"] == 1
    assert rows[2]["window_id"] == "window-shift"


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
    schedule = ExecutionSchedule(
        rows=tuple(requests),
        windows=(
            ScheduledWindow(
                window_id="window-learn",
                role="warmup",
                score=False,
                barrier_before=False,
                request_start_index=0,
                request_end_index=3,
                first_arrival_offset_ms=0.0,
                last_arrival_offset_ms=0.0,
            ),
        ),
        requests=(
            ScheduledRequest(
                request_index=0,
                request_id="parent",
                window_id="window-learn",
                window_role="warmup",
                score=False,
                global_arrival_offset_ms=0.0,
            ),
            ScheduledRequest(
                request_index=1,
                request_id="independent",
                window_id="window-learn",
                window_role="warmup",
                score=False,
                global_arrival_offset_ms=0.0,
            ),
            ScheduledRequest(
                request_index=2,
                request_id="child",
                window_id="window-learn",
                window_role="warmup",
                score=False,
                global_arrival_offset_ms=0.0,
            ),
        ),
    )
    args = Namespace(
        max_concurrency=3,
        request_timeout=5.0,
        host="127.0.0.1",
        port=1,
        served_model_name="test",
    )
    rows = asyncio.run(replay(args, schedule))
    times = {(event, request_id): when for event, request_id, when in timeline}
    assert times[("start", "independent")] < times[("finish", "parent")]
    assert times[("start", "child")] >= times[("finish", "parent")]
    assert rows[2]["dependency_wait_s"] > 0
    assert rows[2]["window_index"] == 0
    assert rows[2]["window_id"] == "window-learn"


def _signature(
    request_id: str,
    positions: list[tuple[int, str]],
    *,
    prefill_scope: str = "initial",
) -> dict:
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
        "prefill_scope": prefill_scope,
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


def test_output_probe_selects_earliest_initial_successful_scored_source() -> None:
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
            "score_request_ids": ["failed", "repeat", "selected"],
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
                _signature(
                    "repeat", [(0, "ssd_promotion")], prefill_scope="post_preemption"
                ),
                _signature("selected", [(0, "ssd_promotion")]),
            ],
        }
    }

    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "selected"}

    manifest["output_probe"]["target_request_id"] = "repeat"
    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "selected"}

    manifest["output_probe"]["target_request_id"] = "learn"
    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "selected"}
    manifest["output_probe"]["target_request_id"] = "missing"
    assert select_output_probe_target(
        manifest, requests, results, metrics
    ) == {"target_request_id": "selected"}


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
        {"recall-one"},
    )
    assert valid is not None and valid["valid"] is True
    assert valid["ssd_recall_request_ids"] == []
    assert valid["observed_request_ids_by_phase"] == {"recall": []}

    invalid = evaluate_tier_pressure_qualification(
        manifest, requests, {}, {"recall-one"}
    )
    assert invalid is not None and invalid["valid"] is False
    assert invalid["invalid_reasons"] == [
        "cache_geometry_not_observed",
        "cpu_store_not_observed",
        "ssd_store_not_observed",
        "cpu_ssd_store_path_not_observed",
    ]


@pytest.mark.parametrize(
    ("zone", "event_successes", "store_path", "expected_valid"),
    (
        ("gpu", {}, {}, True),
        ("cpu", {"cpu_store_complete": 1}, {}, True),
        ("cpu", {}, {}, False),
        (
            "ssd",
            {"cpu_store_complete": 1, "ssd_store_complete": 1},
            {"cpu_ssd_overlap_key_blocks": 1},
            True,
        ),
    ),
)
def test_tier_pressure_requires_only_the_store_path_reached_by_the_point(
    zone: str,
    event_successes: dict[str, int],
    store_path: dict[str, int],
    expected_valid: bool,
) -> None:
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "capacity_blocks": {"gpu": 160, "cpu": 192, "ssd": 224},
                "expected_zone_by_phase": {"score": zone},
            }
        }
    }
    qualification = evaluate_tier_pressure_qualification(
        manifest,
        [{"request_id": "score-one", "phase": "score"}],
        {
            "event_successes": event_successes,
            "cache_geometry": {
                "valid": True,
                "gpu_logical_blocks": 160,
                "cpu_logical_blocks": 192,
                "ssd_logical_blocks": 224,
            },
            "tier_store_path": store_path,
        },
        {"score-one"},
    )

    assert qualification is not None
    assert qualification["valid"] is expected_valid
    assert qualification["deepest_expected_zone"] == zone
    assert qualification["required_store_path"] == {
        "cpu": zone != "gpu",
        "ssd": zone in {"ssd", "overflow"},
        "cpu_to_ssd_overlap": zone in {"ssd", "overflow"},
    }


@pytest.mark.parametrize(
    ("source", "expected_valid"),
    ((None, False), ("cpu_primary", False), ("ssd_promotion", True)),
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
        {"recall-one"},
    )

    assert qualification is not None
    assert qualification["valid"] is expected_valid
    assert qualification["completed_external_recall_request_ids"] == (
        ["recall-one"] if source == "ssd_promotion" else []
    )
    if source != "ssd_promotion":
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
        {"child"},
    )
    assert qualification is not None and qualification["valid"] is True
    assert qualification["completed_external_recall_request_ids"] == ["child"]


def test_tier_pressure_ignores_unscored_external_recall() -> None:
    manifest = {
        "resource_pool": {
            "tier_pressure_contract": {
                "capacity_blocks": {"gpu": 160, "cpu": 192, "ssd": 224},
                "expected_zone_by_phase": {"warmup": "ssd", "score": "ssd"},
                "physical_qualification": {
                    "recall_requires_completed_external_load": True,
                },
            }
        }
    }
    qualification = evaluate_tier_pressure_qualification(
        manifest,
        [
            {"request_id": "warmup-one", "phase": "warmup"},
            {"request_id": "score-one", "phase": "score"},
        ],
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
                    _signature("warmup-one", [(0, "ssd_promotion")])
                ],
            },
        },
        {"score-one"},
    )

    assert qualification is not None and qualification["valid"] is False
    assert qualification["completed_external_recall_request_ids"] == []
    assert qualification["invalid_reasons"] == [
        "recall_completed_external_load_not_observed"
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
                _signature(
                    "two",
                    [(2, "cpu_primary")],
                    prefill_scope="post_preemption",
                ),
            ]
        }
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 64
    assert metric["ordinary_reused_tokens"] == 64
    assert metric["by_phase"]["learn"]["continuous_reused_tokens"] == 48
    assert metric["by_phase"]["recall"]["continuous_reused_tokens"] == 16
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 16
    assert metric["per_request"][1]["first_gap_position"] == 1


def test_physical_prefix_excludes_post_preemption_request_local_recovery() -> None:
    requests = [
        {
            "request_id": "preempted",
            "prompt_tokens": 47,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 0,
            "phase": "recall",
        }
    ]
    raw = {
        "cached_tokens": [48],
        "errors": [""],
        "input_lens": [47],
        "output_lens": [2],
    }
    saver = {
        "initial_gpu_prefix_blocks": {"preempted": 0},
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature(
                    "preempted",
                    [(0, "cpu_primary"), (1, "cpu_primary")],
                    prefill_scope="post_preemption",
                )
            ],
        }
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 0
    assert metric["ordinary_reused_tokens"] == 0
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 0


def test_physical_prefix_keeps_initial_attribution_across_overlapping_recovery(
) -> None:
    requests = [
        {
            "request_id": "overlap",
            "prompt_tokens": 47,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 32,
            "phase": "recall",
        }
    ]
    raw = {
        "cached_tokens": [32],
        "errors": [""],
        "input_lens": [47],
        "output_lens": [2],
    }
    saver = {
        "initial_gpu_prefix_blocks": {"overlap": 1},
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature("overlap", [(1, "cpu_primary")]),
                _signature(
                    "overlap",
                    [(0, "cpu_primary"), (1, "cpu_primary")],
                    prefill_scope="post_preemption",
                ),
            ],
        }
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 32
    assert metric["ordinary_reused_tokens"] == 32
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 16
    assert metric["per_request"][0]["external_tokens"] == 16


@pytest.mark.parametrize("observed_gpu_blocks", [0, 4])
def test_external_positions_define_initial_gpu_boundary(
    observed_gpu_blocks: int,
) -> None:
    requests = [
        {
            "request_id": "late-gpu-prefix",
            "prompt_tokens": 95,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 80,
            "phase": "recall",
        }
    ]
    raw = {
        "cached_tokens": [80],
        "errors": [""],
        "input_lens": [95],
        "output_lens": [2],
    }
    saver = {
        "initial_gpu_prefix_blocks": {
            "late-gpu-prefix": observed_gpu_blocks
        },
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [
                _signature(
                    "late-gpu-prefix",
                    [(3, "cpu_primary"), (4, "cpu_primary")],
                )
            ],
        },
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is True
    assert metric["continuous_reused_tokens"] == 80
    assert metric["per_request"][0]["gpu_local_prefix_tokens"] == 48
    assert metric["per_request"][0]["external_tokens"] == 32


@pytest.mark.parametrize("fault", ["negative", "group_index", "mixed_source"])
def test_post_preemption_recovery_is_strictly_validated(fault: str) -> None:
    signature = _signature(
        "post",
        [(2, "cpu_primary")],
        prefill_scope="post_preemption",
    )
    if fault == "negative":
        for source in signature["key_sources"]:
            source["logical_position"] = -1
    elif fault == "group_index":
        signature["key_sources"][1]["group_index"] = 2
    else:
        signature["key_sources"][1]["source"] = "ssd_promotion"
    requests = [
        {
            "request_id": "post",
            "prompt_tokens": 47,
            "output_tokens": 2,
            "block_tokens": 16,
            "eligible_reuse_tokens": 16,
            "phase": "recall",
        }
    ]
    raw = {
        "cached_tokens": [16],
        "errors": [""],
        "input_lens": [47],
        "output_lens": [2],
    }
    saver = {
        "external_gpu_loads": {
            "valid": True,
            "completed_request_signatures": [signature],
        }
    }

    metric = build_native_physical_prefix_reuse(raw, requests, saver)

    assert metric["valid"] is False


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
            "completed_request_signatures": [
                _signature(
                    "cmpl-target-0-server",
                    [(0, "cpu_primary"), (1, "cpu_primary")],
                    prefill_scope="post_preemption",
                )
            ],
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
