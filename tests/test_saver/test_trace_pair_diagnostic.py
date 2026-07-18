from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.runtime.saver_bench as saver_bench
from src.runtime.adaptive_trace import TraceRequest, build_manifest, write_trace_bundle


class _Tokenizer:
    name_or_path = "trace-pair-test-tokenizer"
    vocab_size = 256

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) for character in text]


def _write_pair_trace(tmp_path: Path) -> Path:
    rows = []
    for index, (request_id, prompt, group, role) in enumerate(
        (
            ("first-a", "same A", "group-a", "first_observation"),
            ("repeat-a", "same A", "group-a", "repeat_observation"),
            ("first-b", "same B", "group-b", "first_observation"),
            ("repeat-b", "same B", "group-b", "repeat_observation"),
        )
    ):
        rows.append(
            TraceRequest(
                request_id=request_id,
                scenario="rag",
                phase="cold_start",
                arrival_offset_ms=float(index),
                tenant_id="tenant-0",
                session_id="session-0",
                turn_index=index,
                prefix_group=f"prefix-{group}",
                prefix_tokens=1,
                suffix_tokens=1,
                prompt_tokens=2,
                output_tokens=3,
                prompt=prompt,
                expected_reuse_class="shared_prefix",
                validation_group=group,
                validation_role=role,
            )
        )
    manifest = build_manifest(
        rows,
        tokenizer=_Tokenizer(),
        workload_scenario="rag",
        request_rate=1.0,
        seed=7,
        generator_commit="test",
    )
    trace_path, _ = write_trace_bundle(tmp_path, rows, manifest)
    return trace_path


def _diagnostic_args(**overrides):
    values = {
        "trace_pair_diagnostic": True,
        "diagnostic_trace_path": "trace.jsonl",
        "diagnostic_request_ids": ["first-a", "repeat-a", "first-b", "repeat-b"],
        "diagnostic_attention_backend": None,
        "trace_pair_diagnostic_mode": "cross-boundary",
        "connector_mode": "apc",
        "output_dir": "tmp/run",
        "smoke": False,
        "matrix": False,
        "final_matrix": False,
        "compression_matrix": False,
        "expansion_sweep": False,
        "require_offload_roundtrip": False,
        "require_mlt_roundtrip": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_trace_pair_diagnostic_rejects_non_diagnostic_and_benchmark_args(tmp_path):
    with pytest.raises(SystemExit, match="require --trace-pair-diagnostic"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic=False,
                diagnostic_trace_path="trace.jsonl",
            )
        )
    with pytest.raises(SystemExit, match="requires --diagnostic-request-ids"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(diagnostic_request_ids=None)
        )
    with pytest.raises(SystemExit, match="only --connector-mode apc or native"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(connector_mode="saver-offload")
        )
    with pytest.raises(SystemExit, match="cannot be combined"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                matrix=True, diagnostic_attention_backend="TRITON_ATTN"
            )
        )
    with pytest.raises(SystemExit, match="require --trace-pair-diagnostic"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic=False,
                diagnostic_trace_path=None,
                diagnostic_request_ids=None,
                diagnostic_attention_backend="TRITON_ATTN",
            )
        )
    with pytest.raises(SystemExit, match="only TRITON_ATTN"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(diagnostic_attention_backend="FLASH_ATTN")
        )
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "existing-result.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="requires an empty --output-dir"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(output_dir=str(occupied))
        )


def test_trace_pair_diagnostic_loads_only_ordered_exact_pairs(tmp_path, monkeypatch):
    trace_path = _write_pair_trace(tmp_path)

    rows, manifest, resolved = saver_bench._load_trace_pair_diagnostic_rows(
        str(trace_path), ["first-a", "repeat-a", "first-b", "repeat-b"]
    )

    assert [row["request_id"] for row in rows] == [
        "first-a",
        "repeat-a",
        "first-b",
        "repeat-b",
    ]
    assert manifest["trace_sha256"]
    assert resolved == trace_path.resolve()
    with pytest.raises(ValueError, match="must be unique"):
        saver_bench._load_trace_pair_diagnostic_rows(
            str(trace_path), ["first-a", "first-a", "first-b", "repeat-b"]
        )
    with pytest.raises(ValueError, match="not an ordered exact pair"):
        saver_bench._load_trace_pair_diagnostic_rows(
            str(trace_path), ["repeat-a", "first-a", "first-b", "repeat-b"]
        )
    mismatched_rows = [dict(row) for row in rows]
    mismatched_rows[1]["prompt"] = "not byte identical"
    monkeypatch.setattr(
        saver_bench, "load_trace", lambda _path: (mismatched_rows, manifest)
    )
    with pytest.raises(ValueError, match="not byte-identical"):
        saver_bench._load_trace_pair_diagnostic_rows(
            str(trace_path), ["first-a", "repeat-a", "first-b", "repeat-b"]
        )


class _FakeContent:
    def __init__(self, lines: list[str]):
        self._lines = iter(line.encode("utf-8") for line in lines)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._lines)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _FakeResponse:
    status = 200

    def __init__(self, lines: list[str], request_id: str = "repeat-a"):
        self.content = _FakeContent(lines)
        self.headers = {"x-request-id": request_id}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _FakeSession:
    def __init__(self, response: _FakeResponse):
        self.response = response
        self.calls = []

    def post(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_trace_pair_diagnostic_sends_request_id_and_records_sse_cache():
    usage = json.dumps(
        {
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 4},
            }
        }
    )
    session = _FakeSession(
        _FakeResponse(
            [
                'data: {"choices":[{"text":"hello"}]}\n',
                'data: {"choices":[{"text":" world"}]}\n',
                f"data: {usage}\n",
                "data: [DONE]\n",
            ]
        )
    )

    result = asyncio.run(
        saver_bench._send_trace_pair_diagnostic_request(
            session,
            "http://server",
            source_request_id="repeat-a",
            prompt="same prompt",
            max_tokens=2,
            model="model",
        )
    )

    assert session.calls[0][0] == "http://server/v1/completions"
    assert session.calls[0][1]["headers"] == {"x-request-id": "repeat-a"}
    assert result["request_payload"]["prompt"] == "same prompt"
    assert result["request_payload"]["ignore_eos"] is True
    assert result["response_request_id"] == "repeat-a"
    assert result["output_text"] == "hello world"
    assert result["cached_tokens"] == 4
    assert "data: [DONE]" in result["raw_sse"]
    assert base64.b64decode(result["raw_sse_bytes_base64"]) == (
        result["raw_sse"].encode("utf-8")
    )
    assert len(result["raw_sse_bytes_sha256"]) == 64
    assert len(result["output_sha256"]) == 64


def test_trace_pair_diagnostic_rejects_incomplete_or_invalid_sse():
    missing_done = _FakeSession(
        _FakeResponse(['data: {"choices":[{"text":"partial"}]}\n'])
    )
    incomplete = asyncio.run(
        saver_bench._send_trace_pair_diagnostic_request(
            missing_done,
            "http://server",
            source_request_id="first-a",
            prompt="same prompt",
            max_tokens=2,
            model="model",
        )
    )
    assert incomplete["success"] is False
    assert "missing SSE [DONE]" in incomplete["error"]

    invalid_json = _FakeSession(_FakeResponse(["data: not-json\n", "data: [DONE]\n"]))
    invalid = asyncio.run(
        saver_bench._send_trace_pair_diagnostic_request(
            invalid_json,
            "http://server",
            source_request_id="first-a",
            prompt="same prompt",
            max_tokens=2,
            model="model",
        )
    )
    assert invalid["success"] is False
    assert "invalid SSE JSON" in invalid["error"]


def test_trace_pair_diagnostic_compares_pairs_and_cache_boundaries():
    records = [
        {
            "success": True,
            "source_request_id": "first-a",
            "response_request_id": "first-a",
            "output_text": "a",
            "output_sha256": "a",
            "cached_tokens": 0,
            "prompt_tokens": 2,
            "expected_prompt_tokens": 2,
            "completion_tokens": 3,
            "expected_output_tokens": 3,
        },
        {
            "success": True,
            "source_request_id": "repeat-a",
            "response_request_id": "repeat-a",
            "output_text": "a",
            "output_sha256": "a",
            "cached_tokens": 8,
            "prompt_tokens": 2,
            "expected_prompt_tokens": 2,
            "completion_tokens": 3,
            "expected_output_tokens": 3,
        },
        {
            "success": True,
            "source_request_id": "first-b",
            "response_request_id": "first-b",
            "output_text": "b",
            "output_sha256": "b",
            "cached_tokens": 0,
            "prompt_tokens": 2,
            "expected_prompt_tokens": 2,
            "completion_tokens": 3,
            "expected_output_tokens": 3,
        },
        {
            "success": True,
            "source_request_id": "repeat-b",
            "response_request_id": "repeat-b",
            "output_text": "b",
            "output_sha256": "b",
            "cached_tokens": 8,
            "prompt_tokens": 2,
            "expected_prompt_tokens": 2,
            "completion_tokens": 3,
            "expected_output_tokens": 3,
        },
    ]

    apc = saver_bench._validate_trace_pair_diagnostic_results(records, "apc")
    assert apc["exact_match"] is True
    assert apc["diagnostic_only"] is True
    assert apc["authoritative_payload_correctness"] is False
    assert apc["performance_eligibility"] is None
    assert apc["same_boundary_correctness"]["available"] is False
    assert apc["predicates"]["response_request_id_match"] is True
    assert apc["predicates"]["prompt_lengths_match"] is True
    assert apc["predicates"]["apc_first_cached_tokens=0"] is True
    assert apc["predicates"]["apc_repeat_cached_tokens>0"] is True
    assert apc["predicates"]["output_lengths_match"] is True
    mismatch = [*records]
    mismatch[3] = {**mismatch[3], "output_text": "different"}
    result = saver_bench._validate_trace_pair_diagnostic_results(mismatch, "apc")
    assert result["exact_match"] is False
    assert "two_pairs_strict_output_match" in result["failed_predicates"]
    assert saver_bench._validate_trace_pair_diagnostic_results(records, "native")[
        "exact_match"
    ] is False
    native_records = [{**record, "cached_tokens": 0} for record in records]
    native = saver_bench._validate_trace_pair_diagnostic_results(
        native_records, "native"
    )
    assert native["exact_match"] is True
    assert native["predicates"]["native_cached_tokens=0"] is True
    wrong_length = [*records]
    wrong_length[1] = {**wrong_length[1], "completion_tokens": 2}
    length_result = saver_bench._validate_trace_pair_diagnostic_results(
        wrong_length, "apc"
    )
    assert length_result["exact_match"] is False
    assert length_result["output_length_mismatch_ids"] == ["repeat-a"]
    wrong_prompt_length = [*records]
    wrong_prompt_length[0] = {**wrong_prompt_length[0], "prompt_tokens": 1}
    prompt_result = saver_bench._validate_trace_pair_diagnostic_results(
        wrong_prompt_length, "apc"
    )
    assert prompt_result["exact_match"] is False
    assert prompt_result["prompt_length_mismatch_ids"] == ["first-a"]
    wrong_response_id = [*records]
    wrong_response_id[3] = {**wrong_response_id[3], "response_request_id": None}
    response_id_result = saver_bench._validate_trace_pair_diagnostic_results(
        wrong_response_id, "apc"
    )
    assert response_id_result["exact_match"] is False
    assert response_id_result["response_request_id_mismatch_ids"] == ["repeat-b"]
    wrong_first_cache = [*records]
    wrong_first_cache[0] = {**wrong_first_cache[0], "cached_tokens": 1}
    first_cache_result = saver_bench._validate_trace_pair_diagnostic_results(
        wrong_first_cache, "apc"
    )
    assert first_cache_result["exact_match"] is False
    assert first_cache_result["predicates"]["apc_first_cached_tokens=0"] is False


def test_trace_pair_same_boundary_requires_equal_cached_reference_and_candidate():
    records = []
    for label in ("a", "b"):
        for role, cached_tokens, output in (
            ("primer", 0, label),
            ("reference", 8, label),
            ("candidate", 8, label),
        ):
            records.append(
                {
                    "success": True,
                    "source_request_id": f"{label}:{role}",
                    "response_request_id": f"{label}:{role}",
                    "output_text": output,
                    "output_sha256": f"{label}-{role}",
                    "cached_tokens": cached_tokens,
                    "prompt_tokens": 2,
                    "expected_prompt_tokens": 2,
                    "completion_tokens": 3,
                    "expected_output_tokens": 3,
                }
            )

    result = saver_bench._validate_trace_pair_diagnostic_results(
        records, "apc", "same-boundary"
    )

    assert result["exact_match"] is True
    assert result["authoritative_payload_correctness"] is True
    assert result["same_boundary_correctness"] == {
        "available": True,
        "passed": True,
        "authority": "apc_same_boundary_diagnostic",
        "reason": "reference and candidate reuse the same logical cached boundary",
    }
    assert result["predicates"]["apc_reference_candidate_boundary_equal"] is True

    different_boundary = [*records]
    different_boundary[2] = {**different_boundary[2], "cached_tokens": 4}
    boundary_result = saver_bench._validate_trace_pair_diagnostic_results(
        different_boundary, "apc", "same-boundary"
    )
    assert boundary_result["exact_match"] is False
    assert boundary_result["same_boundary_correctness"]["passed"] is False
    assert (
        boundary_result["predicates"]["apc_reference_candidate_boundary_equal"]
        is False
    )

    different_output = [*records]
    different_output[5] = {**different_output[5], "output_text": "different"}
    output_result = saver_bench._validate_trace_pair_diagnostic_results(
        different_output, "apc", "same-boundary"
    )
    assert output_result["exact_match"] is False
    assert "two_same_boundary_pairs_strict_output_match" in output_result[
        "failed_predicates"
    ]


def test_trace_pair_diagnostic_persists_trace_token_expectations(
    tmp_path, monkeypatch
):
    trace_path = _write_pair_trace(tmp_path / "trace")

    async def fake_send(
        _session,
        _base_url,
        *,
        source_request_id,
        prompt,
        max_tokens,
        model,
    ):
        del model
        return {
            "success": True,
            "source_request_id": source_request_id,
            "response_request_id": source_request_id,
            "output_text": "answer-a" if prompt == "same A" else "answer-b",
            "output_sha256": source_request_id,
            "prompt_tokens": 2,
            "completion_tokens": max_tokens,
            "cached_tokens": 1 if source_request_id.startswith("repeat") else 0,
            "error": None,
        }

    monkeypatch.setattr(
        saver_bench, "_send_trace_pair_diagnostic_request", fake_send
    )
    args = SimpleNamespace(
        diagnostic_trace_path=str(trace_path),
        diagnostic_request_ids=["first-a", "repeat-a", "first-b", "repeat-b"],
        connector_mode="apc",
        port=19999,
        model="model",
        served_model_name="model",
    )

    result = asyncio.run(saver_bench._run_trace_pair_diagnostic(args))

    assert [record["expected_prompt_tokens"] for record in result["requests"]] == [
        2,
        2,
        2,
        2,
    ]
    assert [record["expected_output_tokens"] for record in result["requests"]] == [
        3,
        3,
        3,
        3,
    ]
    assert result["validation"]["prompt_length_mismatch_ids"] == []


def test_trace_pair_preflight_failure_writes_artifacts_without_starting_server(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "failed-trace-pair"
    args = _diagnostic_args(
        output_dir=str(output_dir), diagnostic_trace_path="missing.jsonl"
    )
    started = []

    monkeypatch.setattr(saver_bench, "_parse_args", lambda: args)
    monkeypatch.setattr(
        saver_bench,
        "_load_trace_pair_diagnostic_rows",
        lambda *_args: (_ for _ in ()).throw(ValueError("tampered trace")),
    )
    monkeypatch.setattr(
        saver_bench,
        "_start_server",
        lambda *_args: started.append(True),
    )

    with pytest.raises(ValueError, match="tampered trace"):
        saver_bench.main()

    assert started == []
    run_status = json.loads((output_dir / "run_status.json").read_text("utf-8"))
    assert run_status["status"] == "failed"
    assert run_status["error_type"] == "ValueError"
    assert (output_dir / "MANIFEST.sha256").is_file()
