from __future__ import annotations

import asyncio
import base64
import hashlib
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
            ("first-a", "same prompt AAAA", "group-a", "first_observation"),
            ("repeat-a", "same prompt AAAA", "group-a", "repeat_observation"),
            ("first-b", "same prompt BBBB", "group-b", "first_observation"),
            ("repeat-b", "same prompt BBBB", "group-b", "repeat_observation"),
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
                prefix_tokens=8,
                suffix_tokens=8,
                prompt_tokens=16,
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
        "expansion_sweep": False,
        "require_offload_roundtrip": False,
        "require_mlt_roundtrip": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _same_boundary_raw_sse(
    *,
    output: str = "answer",
    prompt_tokens: int = 16,
    completion_tokens: int = 3,
    cached_tokens: int = 16,
) -> bytes:
    return (
        f"data: {json.dumps({'choices': [{'text': output}]})}\n"
        "data: "
        + json.dumps(
            {
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                }
            }
        )
        + "\n"
        "data: [DONE]\n"
    ).encode("utf-8")


def _same_boundary_record(
    pair_index: int,
    role: str,
    order: int,
    *,
    pressure_index: int | None = None,
    prompt: str = "same prompt",
    output: str = "answer",
    cached_tokens: int = 16,
    response_request_id: str | None = None,
    success: bool = True,
) -> dict:
    if role == "pressure":
        assert pressure_index is not None
        request_id = saver_bench._saver_same_boundary_request_id(
            pair_index, role, pressure_index=pressure_index
        )
    else:
        request_id = saver_bench._saver_same_boundary_request_id(pair_index, role)
    record_cached_tokens = 0 if role == "primer" else cached_tokens
    raw = _same_boundary_raw_sse(
        output=output,
        cached_tokens=record_cached_tokens,
    )
    output_bytes = output.encode("utf-8")
    return {
        "success": success,
        "source_request_id": request_id,
        "response_request_id": (
            request_id if response_request_id is None else response_request_id
        ),
        "source_trace_request_id": (
            f"first-{pair_index}" if role == "primer" else f"repeat-{pair_index}"
        ),
        "source_prompt_token_evidence": (
            {
                "request_id": (
                    f"first-{pair_index}"
                    if role == "primer"
                    else f"repeat-{pair_index}"
                ),
                "token_count": 16,
                "token_ids_sha256": hashlib.sha256(
                    json.dumps([1] * 16, separators=(",", ":")).encode()
                ).hexdigest(),
            }
            if role != "pressure"
            else None
        ),
        "diagnostic_role": role,
        "pair_index": pair_index,
        "pressure_index": pressure_index,
        "request_order": order,
        "request_payload": {"prompt": prompt},
        "source_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_tokens": 16,
        "expected_prompt_tokens": 16,
        "completion_tokens": 3,
        "expected_output_tokens": 3,
        "cached_tokens": record_cached_tokens,
        "output_text": output,
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "output_utf8_bytes_length": len(output_bytes),
        "raw_sse": raw.decode("utf-8"),
        "raw_sse_bytes_base64": base64.b64encode(raw).decode("ascii"),
        "raw_sse_bytes_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_sse_bytes_length": len(raw),
        "sse_parse_errors": [],
    }


def _same_boundary_records() -> list[dict]:
    records = []
    order = 0
    for pair_index in range(2):
        records.extend(
            [
                _same_boundary_record(pair_index, "primer", order),
                _same_boundary_record(pair_index, "reference", order + 1),
                _same_boundary_record(
                    pair_index, "pressure", order + 2, pressure_index=0
                ),
                _same_boundary_record(pair_index, "candidate", order + 3),
            ]
        )
        order += 4
    for record in records:
        if record["diagnostic_role"] == "candidate":
            pair_index = record["pair_index"]
            record["request_payload"]["kv_transfer_params"] = _candidate_gate(
                pair_index
            )
    return records


def _candidate_gate(pair_index: int) -> dict:
    return {
        "saver_diagnostic_gate": {
            "schema": "saver.same-boundary-preload.v1",
            "role": "candidate",
            "probe_nonce": "probe-nonce",
            "pair_nonce": f"pair-nonce-{pair_index}",
            "pair_index": pair_index,
            "require_gpu_local_absent": True,
        }
    }


def _same_boundary_events(records: list[dict], *, run_id: str = "probe-run") -> list[dict]:
    events = [
        {
            "event": "process_start",
            "run_id": run_id,
            "git_commit": "test-commit",
            "git_dirty": False,
            "model_id": "model-under-test",
        }
    ]
    for record in records:
        if record["diagnostic_role"] == "candidate":
            pair_index = record["pair_index"]
            base = 100 + pair_index * 100
            common = {
                "run_id": run_id,
                "request_id": record["source_request_id"],
                "success": True,
                "probe_nonce": "probe-nonce",
                "pair_nonce": f"pair-nonce-{pair_index}",
                "pair_index": pair_index,
            }
            events.append(
                {
                    "event": "promotion_gpu_load_completed",
                    **common,
                    "timestamp_ns": base + 6,
                    "blocks": 1,
                    "tokens": 16,
                    "completed_key_ids": [f"key-{pair_index}"],
                    "completed_logical_positions": [0],
                    "key_position_pairs": [
                        {"key_id": f"key-{pair_index}", "logical_position": 0}
                    ],
                }
            )
            receipt_fields = {
                "receipt_id": f"receipt-{pair_index}",
                "generation_digest": f"digest-{pair_index}",
                "key_ids": [f"key-{pair_index}"],
            }
            events.extend(
                [
                    {
                        "event": "diagnostic_adapter_attested",
                        **common,
                        "gpu_local_tokens": 0,
                        "require_gpu_local_absent": True,
                        "timestamp_ns": base + 1,
                    },
                    {
                        "event": "diagnostic_ssd_receipt_acquired",
                        **common,
                        **receipt_fields,
                        "read_lease_acquired": True,
                        "leased_key_count": 1,
                        "generations": [1],
                        "timestamp_ns": base + 2,
                    },
                    {
                        "event": "diagnostic_preload_gate_passed",
                        **common,
                        **receipt_fields,
                        "gpu_local_tokens": 0,
                        "logical_positions": [0],
                        "key_position_pairs": [
                            {"key_id": f"key-{pair_index}", "logical_position": 0}
                        ],
                        "timestamp_ns": base + 3,
                    },
                    {
                        "event": "diagnostic_ssd_receipt_transferred",
                        **common,
                        **receipt_fields,
                        "lease_transferred": True,
                        "executor_enqueued": True,
                        "job_id": pair_index + 1,
                        "timestamp_ns": base + 4,
                    },
                    {
                        "event": "ssd_load_complete",
                        "run_id": run_id,
                        "success": True,
                        "job_id": pair_index + 1,
                        "completed_key_ids": [f"key-{pair_index}"],
                        "timestamp_ns": base + 5,
                    },
                ]
            )
    return events


def _write_same_boundary_metrics(tmp_path: Path, events: list[dict]) -> SimpleNamespace:
    metrics = tmp_path / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "probe-run.scheduler.p1.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return SimpleNamespace(
        _metrics_path=str(metrics),
        _metrics_run_id="probe-run",
        model="model-under-test",
    )


def _validate_same_boundary_probe(
    records: list[dict],
    raw_metrics: dict,
    *,
    runtime_tokenizer_verification: dict | None = None,
) -> dict:
    tokenizer = {"name_or_path": "test-tokenizer"}
    return saver_bench._validate_saver_same_boundary_probe(
        records,
        raw_metrics,
        expected_run_id="probe-run",
        expected_model="model-under-test",
        expected_git_commit="test-commit",
        tokenizer_identity=tokenizer,
        runtime_tokenizer_verification=(
            runtime_tokenizer_verification
            if runtime_tokenizer_verification is not None
            else {
                "verified": True,
                "source": "runtime tokenizer recomputation",
                "tokenizer": tokenizer,
            }
        ),
        block_tokens=16,
        server_contract={
            "connector_mode": "saver-offload",
            "diagnostic_connector": {
                "name": "SaverSameBoundaryOffloadingConnector",
                "module": "src.integration.vllm.offloading.diagnostic_connector",
                "gate_mode": "same-boundary-v1",
            },
            "backing_mode": "eager",
            "store_admission_mode": "all",
            "metrics_mode": "diagnostic",
            "ssd_capacity_gb": 1.0,
            "block_tokens": 16,
            "candidate_gate_params_by_pair": {
                pair_index: _candidate_gate(pair_index) for pair_index in (0, 1)
            },
        },
    )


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
                smoke=True, diagnostic_attention_backend="TRITON_ATTN"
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
    saver_probe = _diagnostic_args(
        trace_pair_diagnostic_mode="saver-same-boundary",
        connector_mode="saver-offload",
        saver_ssd_gb=1.0,
        saver_backing_mode="deferred",
        saver_store_admission_mode="adaptive",
        metrics_mode="summary",
    )
    assert saver_bench._validate_trace_pair_diagnostic_args(saver_probe) is True
    assert saver_probe.saver_backing_mode == "eager"
    assert saver_probe.saver_store_admission_mode == "all"
    assert saver_probe.metrics_mode == "diagnostic"
    assert saver_probe._saver_same_boundary_server_contract["ssd_capacity_gb"] == 1.0
    assert saver_probe._saver_same_boundary_server_contract["policy_mode"] == "lru"
    with pytest.raises(SystemExit, match="rejects persistent --saver-ssd-root"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic_mode="saver-same-boundary",
                connector_mode="saver-offload",
                saver_ssd_gb=1.0,
                saver_ssd_root="/persistent/ssd",
            )
        )
    with pytest.raises(SystemExit, match="requires --connector-mode saver-offload"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic_mode="saver-same-boundary",
                saver_ssd_gb=1.0,
            )
        )
    with pytest.raises(SystemExit, match="positive --saver-ssd-gb"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic_mode="saver-same-boundary",
                connector_mode="saver-offload",
                saver_ssd_gb=0,
            )
        )
    with pytest.raises(SystemExit, match="rejects --workload-gpu-blocks"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic_mode="saver-same-boundary",
                connector_mode="saver-offload",
                saver_ssd_gb=1.0,
                workload_gpu_blocks=1024,
            )
        )
    with pytest.raises(SystemExit, match="rejects --ablation"):
        saver_bench._validate_trace_pair_diagnostic_args(
            _diagnostic_args(
                trace_pair_diagnostic_mode="saver-same-boundary",
                connector_mode="saver-offload",
                saver_ssd_gb=1.0,
                ablation="no_ghost_ftrl",
            )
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
            kv_transfer_params={"saver_diagnostic_gate": {"role": "candidate"}},
        )
    )

    assert session.calls[0][0] == "http://server/v1/completions"
    assert session.calls[0][1]["headers"] == {"x-request-id": "repeat-a"}
    assert session.calls[0][1]["json"]["kv_transfer_params"] == {
        "saver_diagnostic_gate": {"role": "candidate"}
    }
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


def test_trace_pair_diagnostic_interprets_missing_usage_details_as_zero_cached_tokens():
    usage = json.dumps(
        {
            "usage": {
                "prompt_tokens": 16,
                "completion_tokens": 3,
            }
        }
    )
    session = _FakeSession(
        _FakeResponse(
            [
                'data: {"choices":[{"text":"cold answer"}]}\n',
                f"data: {usage}\n",
                "data: [DONE]\n",
            ]
        )
    )

    result = asyncio.run(
        saver_bench._send_trace_pair_diagnostic_request(
            session,
            "http://server",
            source_request_id="primer",
            prompt="cold prompt",
            max_tokens=3,
            model="model",
        )
    )

    assert result["success"] is True
    assert result["cached_tokens"] == 0
    assert saver_bench._trace_pair_record_sse_is_exact(result) is True


@pytest.mark.parametrize(
    "details",
    [
        {},
        [],
        {"cached_tokens": "0"},
        {"cached_tokens": -1},
        {"cached_tokens": True},
    ],
)
def test_trace_pair_diagnostic_rejects_present_invalid_usage_details(details):
    usage = json.dumps(
        {
            "usage": {
                "prompt_tokens": 16,
                "completion_tokens": 3,
                "prompt_tokens_details": details,
            }
        }
    )
    session = _FakeSession(
        _FakeResponse(
            [
                'data: {"choices":[{"text":"answer"}]}\n',
                f"data: {usage}\n",
                "data: [DONE]\n",
            ]
        )
    )

    result = asyncio.run(
        saver_bench._send_trace_pair_diagnostic_request(
            session,
            "http://server",
            source_request_id="candidate",
            prompt="same prompt",
            max_tokens=3,
            model="model",
        )
    )

    assert result["success"] is False
    assert result["sse_parse_errors"]
    assert saver_bench._trace_pair_record_sse_is_exact(result) is False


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
        kv_transfer_params=None,
    ):
        del model
        return {
            "success": True,
            "source_request_id": source_request_id,
            "response_request_id": source_request_id,
            "output_text": (
                "answer-a" if prompt == "same prompt AAAA" else "answer-b"
            ),
            "output_sha256": source_request_id,
            "prompt_tokens": 16,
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
        16,
        16,
        16,
        16,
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


def test_saver_same_boundary_probe_accepts_exact_current_run_evidence(tmp_path):
    records = _same_boundary_records()
    args = _write_same_boundary_metrics(tmp_path, _same_boundary_events(records))

    raw_metrics = saver_bench._read_saver_same_boundary_raw_metrics(args)
    result = _validate_same_boundary_probe(records, raw_metrics)

    assert result["available"] is True
    assert result["passed"] is True, result["failed_checks"]
    assert result["failed_checks"] == []
    assert result["performance_claim_eligible"] is False
    assert len(result["pairs"]) == 2
    assert result["pairs"][0]["candidate_promotion_events"][0]["tokens"] == 16
    assert result["raw_metrics"]["files"][0]["sha256"]
    assert result["checks"]["pair-0.reference_cached_boundary_block_aligned"]
    assert result["checks"]["pair-0.candidate_cached_boundary_block_aligned"]
    assert result["checks"]["pair-0.candidate_promotion_tokens<=cached_boundary"]
    assert result["checks"]["pair-0.all_successful_raw_sse_evidence_integrity"]


def test_saver_same_boundary_probe_accepts_multi_position_multi_kv_group_promotion(
    tmp_path,
):
    records = _same_boundary_records()
    for record in records:
        if record["pair_index"] != 0 or record["diagnostic_role"] == "pressure":
            continue
        record["prompt_tokens"] = 32
        record["expected_prompt_tokens"] = 32
        record["source_prompt_token_evidence"].update(
            {
                "token_count": 32,
                "token_ids_sha256": hashlib.sha256(
                    json.dumps([1] * 32, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
        if record["diagnostic_role"] != "primer":
            record["cached_tokens"] = 32
        record.update(
            saver_bench._trace_pair_sse_evidence(
                _same_boundary_raw_sse(
                    prompt_tokens=32,
                    cached_tokens=record["cached_tokens"],
                )
            )
        )
    events = _same_boundary_events(records)
    for event in events:
        if event.get("pair_index") != 0 and event.get("event") != "ssd_load_complete":
            continue
        if event.get("event") in {
            "diagnostic_ssd_receipt_acquired",
            "diagnostic_preload_gate_passed",
            "diagnostic_ssd_receipt_transferred",
        }:
            event["key_ids"] = ["key-a", "key-b", "key-c"]
        if event.get("event") == "diagnostic_ssd_receipt_acquired":
            event["leased_key_count"] = 3
            event["generations"] = [1, 2, 3]
        if event.get("event") == "diagnostic_preload_gate_passed":
            event["logical_positions"] = [0, 1]
            event["key_position_pairs"] = [
                {"key_id": "key-a", "logical_position": 0},
                {"key_id": "key-b", "logical_position": 0},
                {"key_id": "key-c", "logical_position": 1},
            ]
        if event.get("event") == "ssd_load_complete" and event.get("job_id") == 1:
            event["completed_key_ids"] = ["key-a", "key-b", "key-c"]
        if event.get("event") == "promotion_gpu_load_completed" and event.get("pair_index") == 0:
            event.update(
                {
                    "blocks": 3,
                    "tokens": 32,
                    "completed_key_ids": ["key-a", "key-b", "key-c"],
                    "completed_logical_positions": [0, 1],
                    "key_position_pairs": [
                        {"key_id": "key-a", "logical_position": 0},
                        {"key_id": "key-b", "logical_position": 0},
                        {"key_id": "key-c", "logical_position": 1},
                    ],
                }
            )
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is True
    assert result["checks"]["pair-0.candidate_promotion_tokens<=cached_boundary"]
    assert result["checks"]["pair-0.candidate_promotion_positions_within_cached_boundary"]


def test_saver_same_boundary_probe_allows_distinct_complete_sse_envelopes(tmp_path):
    records = _same_boundary_records()
    candidate_raw = (
        b'data: {"id":"candidate-request","choices":[{"text":"answer"}]}\n'
        b'data: {"usage":{"prompt_tokens":16,"completion_tokens":3,'
        b'"prompt_tokens_details":{"cached_tokens":16}}}\n'
        b"data: [DONE]\n"
    )
    records[3].update(saver_bench._trace_pair_sse_evidence(candidate_raw))
    args = _write_same_boundary_metrics(tmp_path, _same_boundary_events(records))

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is True
    assert "pair-0.reference_candidate_raw_sse_equal" not in result["checks"]
    assert result["checks"]["pair-0.raw_sse_evidence_integrity"] is True


@pytest.mark.parametrize(
    ("case", "mutate"),
    [
        (
            "forged-output-record",
            lambda record: record.update(
                saver_bench._trace_pair_output_evidence("forged output")
            ),
        ),
        (
            "forged-usage-record",
            lambda record: record.update(
                saver_bench._trace_pair_sse_evidence(
                    _same_boundary_raw_sse(cached_tokens=0)
                )
            ),
        ),
        (
            "missing-done",
            lambda record: record.update(
                saver_bench._trace_pair_sse_evidence(
                    _same_boundary_raw_sse().replace(b"data: [DONE]\n", b"")
                )
            ),
        ),
        (
            "duplicate-done",
            lambda record: record.update(
                saver_bench._trace_pair_sse_evidence(
                    _same_boundary_raw_sse() + b"data: [DONE]\n"
                )
            ),
        ),
        (
            "invalid-utf8",
            lambda record: record.update(saver_bench._trace_pair_sse_evidence(b"\xff")),
        ),
        (
            "data-after-done",
            lambda record: record.update(
                saver_bench._trace_pair_sse_evidence(
                    _same_boundary_raw_sse()
                    + b'data: {"choices":[{"text":"late"}]}\n'
                )
            ),
        ),
    ],
)
def test_saver_same_boundary_probe_rejects_forged_or_malformed_raw_sse(
    tmp_path, case, mutate
):
    del case
    records = _same_boundary_records()
    mutate(records[3])
    args = _write_same_boundary_metrics(tmp_path, _same_boundary_events(records))

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is False
    assert result["checks"]["pair-0.raw_sse_evidence_integrity"] is False


def test_saver_same_boundary_probe_accepts_bounded_completion_envelopes(tmp_path):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    for event in events[1:]:
        if "request_id" in event:
            event["request_id"] = f"cmpl-{event['request_id']}-0-deadbeef"
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is True
    assert result["pairs"][0]["candidate_promotion_resolutions"] == [
        {
            "request_id": "cmpl-saver-same-boundary:p00:candidate-0-deadbeef",
            "resolution": "cmpl_envelope",
        }
    ]


def test_saver_same_boundary_probe_rejects_unlinked_ssd_load_job(tmp_path):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    transfer = next(
        event for event in events
        if event["event"] == "diagnostic_ssd_receipt_transferred"
        and event["pair_index"] == 0
    )
    transfer["job_id"] = 99
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is False
    assert result["checks"][
        "pair-0.diagnostic_chain.ssd_load_complete_linked_by_job_id_exactly_one"
    ] is False


def test_saver_same_boundary_probe_rejects_forged_key_position_pairs(tmp_path):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    for event in events:
        if (
            event.get("pair_index") == 0
            and event.get("event")
            in {"diagnostic_preload_gate_passed", "promotion_gpu_load_completed"}
        ):
            event["key_position_pairs"] = [
                {"key_id": "forged-key", "logical_position": 0}
            ]
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is False
    assert result["checks"][
        "pair-0.diagnostic_chain.gate_binding_physical_key_set_exact"
    ] is False
    assert result["checks"][
        "pair-0.diagnostic_chain.promotion_binding_physical_key_set_exact"
    ] is False


def test_saver_same_boundary_probe_rejects_conflicting_preload_gate_failure(tmp_path):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    candidate = next(
        record
        for record in records
        if record["diagnostic_role"] == "candidate" and record["pair_index"] == 0
    )
    events.append(
        {
            "event": "diagnostic_preload_gate_failed",
            "run_id": "probe-run",
            "request_id": candidate["source_request_id"],
            "success": False,
            "probe_nonce": "probe-nonce",
            "pair_nonce": "pair-nonce-0",
            "pair_index": 0,
            "failure_code": "forced-test-conflict",
            "timestamp_ns": 107,
        }
    )
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    check_name = "pair-0.diagnostic_chain.preload_gate_failed_exactly_zero"
    assert result["passed"] is False
    assert result["checks"][check_name] is False
    assert check_name in result["failed_checks"]


def test_saver_same_boundary_probe_rejects_candidate_binding_conflict(tmp_path):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    candidate = next(
        record
        for record in records
        if record["diagnostic_role"] == "candidate" and record["pair_index"] == 0
    )
    events.append(
        {
            "event": "diagnostic_candidate_binding_conflict",
            "run_id": "probe-run",
            "request_id": candidate["source_request_id"],
            "success": False,
            "failure_code": "binding_conflict",
            "existing_identity": {
                "probe_nonce": "probe-nonce",
                "pair_nonce": "pair-nonce-0",
                "pair_index": 0,
            },
            "incoming_identity": {
                "probe_nonce": "probe-nonce",
                "pair_nonce": "wrong-pair",
                "pair_index": 0,
            },
            "timestamp_ns": 107,
        }
    )
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    check_name = (
        "pair-0.diagnostic_chain.candidate_binding_conflict_exactly_zero"
    )
    assert result["passed"] is False
    assert result["checks"][check_name] is False
    assert check_name in result["failed_checks"]


@pytest.mark.parametrize(
    ("case", "event_name", "field", "value", "expected_check"),
    [
        (
            "receipt-lease-not-acquired",
            "diagnostic_ssd_receipt_acquired",
            "read_lease_acquired",
            False,
            "receipt_read_lease_and_generations_exact",
        ),
        (
            "adapter-nonce-mismatch",
            "diagnostic_adapter_attested",
            "probe_nonce",
            "wrong-probe-nonce",
            "request_probe_pair_identity_exact",
        ),
        (
            "receipt-generation-digest-mismatch",
            "diagnostic_ssd_receipt_transferred",
            "generation_digest",
            "wrong-digest",
            "receipt_id_generation_digest_exact",
        ),
        (
            "key-position-mapping-mismatch",
            "promotion_gpu_load_completed",
            "key_position_pairs",
            [{"key_id": "key-0", "logical_position": 1}],
            "gate_promotion_key_positions_exact",
        ),
    ],
)
def test_saver_same_boundary_probe_rejects_broken_preload_receipt_chain(
    tmp_path, case, event_name, field, value, expected_check
):
    del case
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    event = next(
        item for item in events
        if item.get("event") == event_name and item.get("pair_index") == 0
    )
    event[field] = value
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["passed"] is False
    assert result["checks"][f"pair-0.diagnostic_chain.{expected_check}"] is False


def test_saver_same_boundary_replay_orders_bounded_pressure_and_emits_schema(
    tmp_path, monkeypatch
):
    trace_path = _write_pair_trace(tmp_path / "trace")
    _, trace_manifest = saver_bench.load_trace(trace_path)
    records = _same_boundary_records()
    pair_zero_records = [
        record for record in records if record["pair_index"] == 0
    ]
    metrics_args = _write_same_boundary_metrics(
        tmp_path / "raw", _same_boundary_events(pair_zero_records)
    )

    async def fake_send(
        _session,
        _base_url,
        *,
        source_request_id,
        prompt,
        max_tokens,
        model,
        kv_transfer_params=None,
    ):
        del max_tokens, model
        output = "answer"
        cached_tokens = (
            0
            if source_request_id.endswith(":primer")
            or ":pressure:" in source_request_id
            else 16
        )
        raw = (
            f"data: {json.dumps({'choices': [{'text': output}]})}\n"
            "data: "
            + json.dumps(
                {
                    "usage": {
                        "prompt_tokens": 16,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {
                            "cached_tokens": cached_tokens
                        },
                    }
                }
            )
            + "\n"
            "data: [DONE]\n"
        ).encode("utf-8")
        return {
            "success": True,
            "source_request_id": source_request_id,
            "response_request_id": source_request_id,
            "request_payload": {
                "prompt": prompt,
                **(
                    {"kv_transfer_params": kv_transfer_params}
                    if kv_transfer_params is not None else {}
                ),
            },
            "cached_tokens": cached_tokens,
            "prompt_tokens": 16,
            "completion_tokens": 3,
            **saver_bench._trace_pair_output_evidence(output),
            **saver_bench._trace_pair_sse_evidence(raw),
            "sse_parse_errors": [],
            "error": None,
        }

    monkeypatch.setattr(
        saver_bench, "_send_trace_pair_diagnostic_request", fake_send
    )
    monkeypatch.setattr(
        saver_bench,
        "_saver_same_boundary_pressure_contract",
        lambda _args: (
            [
                {
                    "phase": "gpu_fill",
                    "prompt": "tier stress gpu",
                    "phase_min_delay_s": 0.3,
                },
                {
                    "phase": "cpu_fill",
                    "prompt": "tier stress cpu",
                    "phase_min_delay_s": 0.2,
                },
            ],
            {
                "schema": "saver.same-boundary-tier-stress-pressure.v1",
                "bounded": True,
                "per_pair_request_count": 2,
                "pair_count": 2,
                "total_pressure_request_count": 4,
                "output_tokens": 3,
                "primer_planned_delay_s": 0.0,
                "reference_planned_delay_s": 0.0,
                "candidate_planned_delay_s": 1.5,
                "phases": [
                    {"name": "gpu_fill", "request_count": 1, "min_delay_s": 0.3},
                    {"name": "cpu_fill", "request_count": 1, "min_delay_s": 0.2},
                ],
            },
        ),
    )
    monkeypatch.setattr(
        saver_bench,
        "_saver_same_boundary_pair_pressure",
        lambda pressure, pair_index, **_kwargs: (
            [
                {
                    **item,
                    "prompt": (
                        f"[SAVER same-boundary pressure pair {pair_index:02d}]\n"
                        + item["prompt"]
                    ),
                    "token_count": 16,
                    "allocated_blocks": 2,
                }
                for item in pressure
            ],
            {
                "pair_index": pair_index,
                "prompt_sha256": [
                    hashlib.sha256(
                        (
                            f"[SAVER same-boundary pressure pair {pair_index:02d}]\n"
                            + item["prompt"]
                        ).encode()
                    ).hexdigest()
                    for item in pressure
                ],
            },
        ),
    )
    sleep_calls: list[float] = []

    async def fake_sleep(delay_s: float) -> None:
        sleep_calls.append(delay_s)

    monkeypatch.setattr(saver_bench.asyncio, "sleep", fake_sleep)
    args = SimpleNamespace(
        diagnostic_trace_path=str(trace_path),
        diagnostic_request_ids=["first-a", "repeat-a", "first-b", "repeat-b"],
        connector_mode="saver-offload",
        trace_pair_diagnostic_mode="saver-same-boundary",
        port=19999,
        model="model-under-test",
        served_model_name="model-under-test",
        _metrics_path=metrics_args._metrics_path,
        _metrics_run_id="probe-run",
        _git_commit="test-commit",
        _trace_token_lcp_verification={
            "verified": True,
            "source": "runtime tokenizer recomputation",
            "tokenizer": trace_manifest["tokenizer"],
        },
        _saver_same_boundary_selected_prompt_tokens={
            request_id: {
                "request_id": request_id,
                "token_count": 16,
                "token_ids_sha256": hashlib.sha256(
                    ("pair-a" if request_id.endswith("a") else "pair-b").encode()
                ).hexdigest(),
            }
            for request_id in ("first-a", "repeat-a", "first-b", "repeat-b")
        },
            _saver_same_boundary_server_contract={
                "connector_mode": "saver-offload",
                "diagnostic_connector": {
                    "name": "SaverSameBoundaryOffloadingConnector",
                    "module": "src.integration.vllm.offloading.diagnostic_connector",
                    "gate_mode": "same-boundary-v1",
                },
                "backing_mode": "eager",
            "store_admission_mode": "all",
            "metrics_mode": "diagnostic",
                "ssd_capacity_gb": 1.0,
                "block_tokens": 16,
                "candidate_gate_params_by_pair": {
                    pair_index: _candidate_gate(pair_index)
                    for pair_index in (0, 1)
                },
            },
            _saver_same_boundary_probe_nonce="probe-nonce",
            _saver_same_boundary_pair_nonces={
                pair_index: f"pair-nonce-{pair_index}" for pair_index in (0, 1)
            },
            _saver_same_boundary_selected_pair_index=0,
            _saver_same_boundary_pair_isolation={
                "pair_index": 0,
                "run_id": "probe-run",
                "runtime_root": str(tmp_path / "runtime"),
                "metrics_root": str(tmp_path / "raw"),
                "ssd_root": str(tmp_path / "ssd"),
            },
    )

    complete_requests, complete_manifest = saver_bench.load_trace(trace_path)
    args._saver_same_boundary_trace_preflight = (
        saver_bench._saver_same_boundary_trace_snapshot(
            trace_path, complete_requests, complete_manifest
        )
    )
    pending = asyncio.run(saver_bench._run_trace_pair_diagnostic(args))
    with pytest.raises(ValueError, match="pair isolation identity"):
        saver_bench._finalize_saver_same_boundary_diagnostic(
            args,
            {
                **pending,
                "pair_isolation": {
                    **pending["pair_isolation"],
                    "pair_index": 1,
                },
            },
        )
    result = saver_bench._finalize_saver_same_boundary_diagnostic(args, pending)

    assert result["schema"] == "saver.same-boundary-correctness-probe.v1"
    assert result["pair_index"] == 0
    assert result["performance_claim_eligible"] is False
    assert result["passed"] is True, result["failed_checks"]
    assert [item["role"] for item in result["pairs"][0]["execution_order"]] == [
        "primer",
        "reference",
        "pressure",
        "pressure",
        "candidate",
    ]
    assert [
        item["planned_delay_s"] for item in result["pairs"][0]["execution_order"]
    ] == [0.0, 0.0, 0.3, 0.2, 1.5]
    assert sleep_calls == [0.3, 0.2, 1.5]
    assert all(
        0 < delay_s <= saver_bench._SAVER_SAME_BOUNDARY_MAX_PHASE_DELAY_S
        for delay_s in sleep_calls
    )
    first_pressure = result["pairs"][0]["pressure"]
    assert result["pressure_contract"]["pairs"][0]["prompt_sha256"] == [
        item["source_prompt_sha256"] for item in first_pressure
    ]
    assert result["validation"]["same_boundary_correctness"]["passed"] is True


def test_same_boundary_pressure_uses_shortest_exact_budgeted_prefix():
    class Tokenizer:
        @staticmethod
        def encode(prompt, add_special_tokens=False):
            assert add_special_tokens is False
            return list(range(int(prompt.rsplit("#", 1)[1])))

    pressure = [
        {
            "phase": "displacement",
            "source_phase": "legacy",
            "prompt": f"pressure-{index}#{count}",
            "phase_min_delay_s": 0.0,
        }
        for index, count in enumerate((4, 4, 4, 4))
    ]
    contract = {
        "block_tokens": 1,
        "output_tokens": 0,
        "gpu_capacity_blocks": 4,
        "cpu_capacity_blocks": 3,
        "ssd_capacity_blocks": 13,
        "target_occupancy_blocks": 2,
    }
    selected, evidence = saver_bench._saver_same_boundary_pair_pressure(
        pressure,
        0,
        args=SimpleNamespace(
            _saver_same_boundary_tokenizer=Tokenizer()
        ),
        pressure_contract=contract,
    )

    assert len(selected) == 3
    assert evidence["request_safety_blocks"] == 4
    assert evidence["required_pressure_blocks"] == 11
    assert evidence["pressure_blocks"] == 12
    assert evidence["backed_blocks_upper_bound"] == 10
    assert evidence["budget_passed"] is True
    assert set(evidence["phases"]) == {"displacement"}

    with pytest.raises(ValueError, match="preserve target in SSD"):
        saver_bench._saver_same_boundary_pair_pressure(
            pressure,
            0,
            args=SimpleNamespace(
                _saver_same_boundary_tokenizer=Tokenizer()
            ),
            pressure_contract={**contract, "ssd_capacity_blocks": 12},
        )


@pytest.mark.parametrize(
    ("case", "mutate_records", "mutate_events", "expected_check"),
    [
        (
            "reference-cache-miss",
            lambda records: records.__setitem__(1, {**records[1], "cached_tokens": 0}),
            lambda _events: None,
            "pair-0.reference_cached_tokens>0",
        ),
        (
            "reference-cached-boundary-exceeds-prompt",
            lambda records: records[1].update({"cached_tokens": 17}),
            lambda _events: None,
            "pair-0.reference_cached_boundary<=prompt_tokens",
        ),
        (
            "candidate-cached-boundary-exceeds-prompt",
            lambda records: records[3].update({"cached_tokens": 17}),
            lambda _events: None,
            "pair-0.candidate_cached_boundary<=prompt_tokens",
        ),
        *[
            (
                f"candidate-cached-boundary-not-block-aligned-{cached_tokens}",
                lambda records, cached_tokens=cached_tokens: records[3].update(
                    {"cached_tokens": cached_tokens}
                ),
                lambda _events: None,
                "pair-0.candidate_cached_boundary_block_aligned",
            )
            for cached_tokens in (1, 2, 15, 17)
        ],
        (
            "prompt-drift",
            lambda records: records[3].update(
                {
                    "request_payload": {"prompt": "different prompt"},
                    "source_prompt_sha256": hashlib.sha256(
                        b"different prompt"
                    ).hexdigest(),
                }
            ),
            lambda _events: None,
            "pair-0.reference_candidate_prompt_equal",
        ),
        (
            "primer-prompt-and-sha-drift",
            lambda records: records[0].update(
                {
                    "request_payload": {"prompt": "different primer"},
                    "source_prompt_sha256": hashlib.sha256(
                        b"different primer"
                    ).hexdigest(),
                }
            ),
            lambda _events: None,
            "pair-0.primer_reference_candidate_prompt_exact",
        ),
        (
            "primer-runtime-token-evidence-drift",
            lambda records: records[0]["source_prompt_token_evidence"].update(
                {"token_ids_sha256": hashlib.sha256(b"drift").hexdigest()}
            ),
            lambda _events: None,
            "pair-0.primer_reference_candidate_runtime_prompt_tokens_exact",
        ),
        (
            "output-drift",
            lambda records: records[3].update(
                saver_bench._trace_pair_output_evidence("different output")
            ),
            lambda _events: None,
            "pair-0.reference_candidate_output_text_equal",
        ),
        (
            "raw-sse-length-drift",
            lambda records: records[3].update({"raw_sse_bytes_length": 1}),
            lambda _events: None,
            "pair-0.raw_sse_evidence_integrity",
        ),
        (
            "response-id-mismatch",
            lambda records: records[3].update({"response_request_id": "wrong"}),
            lambda _events: None,
            "pair-0.candidate_response_request_id_match",
        ),
        (
            "empty-pressure",
            lambda records: records.__delitem__(2),
            lambda _events: None,
            "pair-0.pressure_nonempty",
        ),
        (
            "failed-pressure",
            lambda records: records[2].update({"success": False}),
            lambda _events: None,
            "pair-0.pressure_all_success",
        ),
        (
            "out-of-order",
            lambda records: records[3].update({"request_order": 0}),
            lambda _events: None,
            "request_order_contiguous",
        ),
        (
            "missing-promotion",
            lambda _records: None,
            lambda events: events.__setitem__(slice(1, None), []),
            "pair-0.candidate_promotion_exactly_one",
        ),
        (
            "failed-promotion",
            lambda _records: None,
            lambda events: events[1].update({"success": False}),
            "pair-0.candidate_promotion_success",
        ),
        (
            "foreign-run-promotion",
            lambda _records: None,
            lambda events: events.append(
                {
                    **events[1],
                    "run_id": "foreign-run",
                    "request_id": "foreign-candidate",
                }
            ),
            "raw_metrics_foreign_run_events=0",
        ),
        (
            "duplicate-promotion",
            lambda _records: None,
            lambda events: events.append(dict(events[1])),
            "pair-0.candidate_promotion_exactly_one",
        ),
        (
            "unassigned-promotion",
            lambda _records: None,
            lambda events: events.append({**events[1], "request_id": None}),
            "promotion_events_assigned_to_known_requests",
        ),
        (
            "fuzzy-completion-envelope",
            lambda _records: None,
            lambda events: events[1].update(
                {"request_id": "prefix-cmpl-saver-same-boundary:p00:candidate-0-deadbeef"}
            ),
            "promotion_events_assigned_to_known_requests",
        ),
        (
            "primer-physical-promotion",
            lambda _records: None,
            lambda events: events.append(
                {
                    **events[1],
                    "request_id": saver_bench._saver_same_boundary_request_id(
                        0, "primer"
                    ),
                }
            ),
            "pair-0.primer_promotion_events=0",
        ),
        (
            "reference-physical-promotion",
            lambda _records: None,
            lambda events: events.append(
                {
                    **events[1],
                    "request_id": saver_bench._saver_same_boundary_request_id(
                        0, "reference"
                    ),
                }
            ),
            "pair-0.reference_promotion_events=0",
        ),
        (
            "bool-blocks",
            lambda _records: None,
            lambda events: events[1].update({"blocks": True}),
            "pair-0.candidate_promotion_geometry_exact",
        ),
        (
            "token-geometry",
            lambda _records: None,
            lambda events: events[1].update({"tokens": 15}),
            "pair-0.candidate_promotion_geometry_exact",
        ),
        (
            "key-count-geometry",
            lambda _records: None,
            lambda events: events[1].update(
                {"blocks": 2, "tokens": 32, "completed_logical_positions": [0, 1]}
            ),
            "pair-0.candidate_promotion_geometry_exact",
        ),
        (
            "position-geometry",
            lambda _records: None,
            lambda events: events[1].update(
                {
                    "blocks": 2,
                    "tokens": 32,
                    "completed_key_ids": ["key-0", "key-other"],
                    "completed_logical_positions": [0],
                }
            ),
            "pair-0.candidate_promotion_geometry_exact",
        ),
        (
            "position-outside-cached-boundary",
            lambda _records: None,
            lambda events: events[1].update(
                {"completed_logical_positions": [999]}
            ),
            "pair-0.candidate_promotion_positions_within_cached_boundary",
        ),
        (
            "promotion-tokens-exceed-cached-boundary",
            lambda _records: None,
            lambda events: events[1].update(
                {
                    "blocks": 2,
                    "tokens": 32,
                    "completed_key_ids": ["key-0", "key-other"],
                    "completed_logical_positions": [0, 1],
                }
            ),
            "pair-0.candidate_promotion_tokens<=cached_boundary",
        ),
    ],
)
def test_saver_same_boundary_probe_rejects_invalid_per_request_evidence(
    tmp_path,
    case,
    mutate_records,
    mutate_events,
    expected_check,
):
    del case
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    mutate_records(records)
    mutate_events(events)
    args = _write_same_boundary_metrics(tmp_path, events)

    raw_metrics = saver_bench._read_saver_same_boundary_raw_metrics(args)
    result = _validate_same_boundary_probe(records, raw_metrics)

    assert result["passed"] is False
    assert result["checks"][expected_check] is False
    assert expected_check in result["failed_checks"]


def test_saver_same_boundary_probe_rejects_malformed_current_run_jsonl(tmp_path):
    records = _same_boundary_records()
    args = _write_same_boundary_metrics(tmp_path, _same_boundary_events(records))
    metrics_path = Path(args._metrics_path) / "probe-run.scheduler.p1.jsonl"
    with metrics_path.open("a", encoding="utf-8") as stream:
        stream.write("{truncated\n")

    raw_metrics = saver_bench._read_saver_same_boundary_raw_metrics(args)
    result = _validate_same_boundary_probe(records, raw_metrics)

    assert raw_metrics["parse_errors"]
    assert result["available"] is False
    assert result["passed"] is False
    assert result["checks"]["raw_metrics_parse_errors=0"] is False


def test_saver_same_boundary_probe_requires_current_raw_metrics_file(tmp_path):
    records = _same_boundary_records()
    metrics = tmp_path / "empty-metrics"
    metrics.mkdir()
    args = SimpleNamespace(
        _metrics_path=str(metrics),
        _metrics_run_id="probe-run",
        model="model-under-test",
    )

    raw_metrics = saver_bench._read_saver_same_boundary_raw_metrics(args)
    result = _validate_same_boundary_probe(records, raw_metrics)

    assert raw_metrics["files"] == []
    assert result["available"] is False
    assert result["passed"] is False
    assert result["checks"]["raw_metrics_files_present"] is False


@pytest.mark.parametrize(
    ("mutate", "expected_check"),
    [
        (
            lambda events: events[0].update({"git_dirty": True}),
            "run_identity_git_dirty=false",
        ),
        (
            lambda events: events[0].update({"git_commit": "different-commit"}),
            "run_identity_git_commit_matches_runner",
        ),
        (
            lambda events: events[0].pop("git_commit"),
            "run_identity_git_commit_unambiguous",
        ),
        (
            lambda events: events[0].update({"model_id": "different-model"}),
            "run_identity_model_matches_requested",
        ),
    ],
)
def test_saver_same_boundary_probe_requires_clean_expected_run_identity(
    tmp_path, mutate, expected_check
):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    mutate(events)
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["available"] is False
    assert result["passed"] is False
    assert result["checks"][expected_check] is False
    assert result["checks"]["run_identity_all_process_starts_match_runner"] is False


def test_saver_same_boundary_probe_requires_every_process_start_to_match_runner(
    tmp_path,
):
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    events.append(
        {
            "event": "process_start",
            "run_id": "probe-run",
            "git_commit": "test-commit",
            "git_dirty": False,
        }
    )
    args = _write_same_boundary_metrics(tmp_path, events)

    result = _validate_same_boundary_probe(
        records, saver_bench._read_saver_same_boundary_raw_metrics(args)
    )

    assert result["available"] is False
    assert result["passed"] is False
    assert result["checks"]["run_identity_all_process_starts_complete"] is False
    assert result["checks"]["run_identity_all_process_starts_match_runner"] is False


def test_saver_same_boundary_probe_requires_runtime_tokenizer_verification(tmp_path):
    records = _same_boundary_records()
    args = _write_same_boundary_metrics(tmp_path, _same_boundary_events(records))

    result = _validate_same_boundary_probe(
        records,
        saver_bench._read_saver_same_boundary_raw_metrics(args),
        runtime_tokenizer_verification={},
    )

    assert result["available"] is False
    assert result["passed"] is False
    assert result["checks"]["runtime_tokenizer_verified"] is False


class _LocalOnlyTokenizer:
    def encode(self, _prompt: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [1] * 16


def test_saver_same_boundary_tokenizer_preflight_runs_before_server_and_rejects_bad_proof(
    tmp_path, monkeypatch
):
    trace_path = _write_pair_trace(tmp_path / "trace")
    prepared = saver_bench._load_trace_pair_diagnostic_rows(
        str(trace_path), ["first-a", "repeat-a", "first-b", "repeat-b"]
    )
    args = SimpleNamespace(
        trace_pair_diagnostic_mode="saver-same-boundary",
        model="model-under-test",
    )
    observed = []

    monkeypatch.setattr(
        saver_bench, "_load_local_trace_tokenizer", lambda _path: _LocalOnlyTokenizer()
    )

    def verified(requests, manifest, _tokenizer):
        observed.append(len(requests))
        return {
            "verified": True,
            "source": "runtime tokenizer recomputation",
            "tokenizer": manifest["tokenizer"],
        }

    monkeypatch.setattr(saver_bench, "verify_formal_v2_token_lcp", verified)
    saver_bench._preflight_saver_same_boundary_tokenizer(args, prepared)

    assert observed == [4]
    assert args._trace_token_lcp_verification["verified"] is True
    assert set(args._saver_same_boundary_selected_prompt_tokens) == {
        "first-a",
        "repeat-a",
        "first-b",
        "repeat-b",
    }

    monkeypatch.setattr(
        saver_bench,
        "verify_formal_v2_token_lcp",
        lambda _requests, manifest, _tokenizer: {
            "verified": True,
            "source": "runtime tokenizer recomputation",
            "tokenizer": {**manifest["tokenizer"], "name_or_path": "wrong"},
        },
    )
    with pytest.raises(ValueError, match="runtime tokenizer verification failed"):
        saver_bench._preflight_saver_same_boundary_tokenizer(args, prepared)

    monkeypatch.setattr(
        saver_bench,
        "verify_formal_v2_token_lcp",
        lambda _requests, manifest, _tokenizer: {
            "verified": False,
            "source": "runtime tokenizer recomputation",
            "tokenizer": manifest["tokenizer"],
        },
    )
    with pytest.raises(ValueError, match="runtime tokenizer verification failed"):
        saver_bench._preflight_saver_same_boundary_tokenizer(args, prepared)


def test_saver_same_boundary_preflight_rejects_second_manifest_object_drift(
    tmp_path, monkeypatch
):
    trace_path = _write_pair_trace(tmp_path / "trace")
    prepared = saver_bench._load_trace_pair_diagnostic_rows(
        str(trace_path), ["first-a", "repeat-a", "first-b", "repeat-b"]
    )
    complete_requests, complete_manifest = saver_bench.load_trace(trace_path)
    args = SimpleNamespace(
        trace_pair_diagnostic_mode="saver-same-boundary",
        model="model-under-test",
    )
    monkeypatch.setattr(
        saver_bench, "_load_local_trace_tokenizer", lambda _path: _LocalOnlyTokenizer()
    )
    monkeypatch.setattr(
        saver_bench,
        "load_trace",
        lambda _path: (complete_requests, {**complete_manifest, "late_field": "drift"}),
    )

    with pytest.raises(ValueError, match="manifest changed during preflight"):
        saver_bench._preflight_saver_same_boundary_tokenizer(args, prepared)


def test_saver_same_boundary_final_trace_verification_rejects_late_manifest_drift(
    tmp_path,
):
    trace_path = _write_pair_trace(tmp_path / "trace")
    requests, manifest = saver_bench.load_trace(trace_path)
    args = SimpleNamespace(
        _saver_same_boundary_trace_preflight=(
            saver_bench._saver_same_boundary_trace_snapshot(
                trace_path, requests, manifest
            )
        )
    )
    manifest_path = trace_path.with_name("manifest.json")
    changed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed_manifest["late_non_trace_field"] = "drift"
    manifest_path.write_text(json.dumps(changed_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="trace changed after preflight"):
        saver_bench._verify_saver_same_boundary_trace_stability(args, trace_path)


def test_saver_same_boundary_preflight_failure_keeps_artifact_before_server_start(
    tmp_path, monkeypatch
):
    trace_path = _write_pair_trace(tmp_path / "trace")
    args = _diagnostic_args(
        trace_pair_diagnostic_mode="saver-same-boundary",
        connector_mode="saver-offload",
        saver_ssd_gb=1.0,
        output_dir=str(tmp_path / "failed-preflight"),
        diagnostic_trace_path=str(trace_path),
    )
    started = []
    monkeypatch.setattr(saver_bench, "_parse_args", lambda: args)
    monkeypatch.setattr(
        saver_bench,
        "_preflight_saver_same_boundary_tokenizer",
        lambda *_args: (_ for _ in ()).throw(ValueError("tokenizer LCP mismatch")),
    )
    monkeypatch.setattr(
        saver_bench, "_start_server", lambda *_args: started.append(True)
    )

    with pytest.raises(ValueError, match="tokenizer LCP mismatch"):
        saver_bench.main()

    assert started == []
    status = json.loads(
        (Path(args.output_dir) / "run_status.json").read_text(encoding="utf-8")
    )
    assert status["status"] == "failed"


def _run_same_boundary_isolated_first_failure(
    monkeypatch, tmp_path, diagnostic_chain: dict
) -> tuple[dict, list[str]]:
    order: list[str] = []
    args = SimpleNamespace(
        trace_pair_diagnostic_mode="saver-same-boundary",
        connector_mode="saver-offload",
        model="model-under-test",
        _saver_same_boundary_server_contract={
            "connector_mode": "saver-offload",
            "backing_mode": "eager",
            "store_admission_mode": "all",
            "metrics_mode": "diagnostic",
            "ssd_capacity_gb": 1.0,
            "block_tokens": 16,
        },
    )

    async def fake_run(_args):
        pair_index = _args._saver_same_boundary_selected_pair_index
        order.append(f"run-{pair_index}")
        return {
            "_saver_same_boundary_pending": True,
            "records": [],
            "expected_pair_indices": [pair_index],
        }

    def fake_start(_args):
        pair_index = _args._saver_same_boundary_selected_pair_index
        runtime_root = (
            Path(_args.runtime_parent) / f"run-{pair_index}"
        )
        runtime_root.mkdir(parents=True)
        _args._runtime_root = str(runtime_root)
        _args._metrics_run_id = f"run-{pair_index}"
        _args._server_pid = 100 + pair_index
        order.append(f"start-{pair_index}")
        return object()

    def fake_terminate(_proc):
        order.append("stop-0")
        return {"clean": True}

    def fake_finalize(_args, pending):
        assert order == ["start-0", "run-0", "stop-0"]
        order.append("read-0")
        return {
            "pair_index": pending["expected_pair_indices"][0],
            "available": False,
            "passed": False,
            "checks": {"pair-0.diagnostic_chain.preload_gate_failed": False},
            "failed_checks": [
                "pair-0.diagnostic_chain.preload_gate_failed"
            ],
            "pairs": [
                {
                    "pair_index": 0,
                    "diagnostic_chain": diagnostic_chain,
                }
            ],
            "pair_isolation": _args._saver_same_boundary_pair_isolation,
        }

    monkeypatch.setattr(saver_bench, "_require_artifact_owner", lambda _args: tmp_path)
    monkeypatch.setattr(saver_bench, "_start_server", fake_start)
    monkeypatch.setattr(saver_bench, "_run_trace_pair_diagnostic", fake_run)
    monkeypatch.setattr(saver_bench, "_terminate_owned_server", fake_terminate)
    monkeypatch.setattr(saver_bench, "_finalize_saver_same_boundary_diagnostic", fake_finalize)

    result = asyncio.run(
        saver_bench._run_saver_same_boundary_pair_isolated_diagnostic(args)
    )
    return result, order


def test_saver_same_boundary_pair_failure_stops_before_second_server(monkeypatch, tmp_path):
    result, order = _run_same_boundary_isolated_first_failure(
        monkeypatch,
        tmp_path,
        {
            "conflicting_terminal_events": [
                {
                    "event": {
                        "failure_code": "not_ssd_only_same_boundary"
                    }
                }
            ]
        },
    )

    assert order == ["start-0", "run-0", "stop-0", "read-0"]
    assert result["passed"] is False
    assert result["stopped_before_pair_index"] == 1
    assert result["first_failed_pair"] == {
        "pair_index": 0,
        "failure_code": "not_ssd_only_same_boundary",
        "failed_checks": [
            "pair-0.diagnostic_chain.preload_gate_failed"
        ],
        "error_type": None,
        "error": None,
    }
    assert result["pair_runs"][0]["pair_isolation"]["ssd_root"].endswith(
        "run-0/ssd"
    )


def _same_boundary_adapter_failure_chain(
    failure_code: str,
    *,
    timestamp_ns: int = 101,
    pair_nonce: str = "pair-nonce-0",
    gate_failure_code: str | None = None,
    gate_failure_timestamp_ns: int | None = None,
) -> dict:
    records = _same_boundary_records()
    events = _same_boundary_events(records)
    candidate = next(
        record
        for record in records
        if record["diagnostic_role"] == "candidate" and record["pair_index"] == 0
    )
    adapter = next(
        event
        for event in events
        if event.get("event") == "diagnostic_adapter_attested"
        and event.get("pair_index") == 0
    )
    adapter.update(
        success=False,
        failure_code=failure_code,
        evidence_contract="saver.same-boundary-preload.v1",
        pair_nonce=pair_nonce,
        timestamp_ns=timestamp_ns,
    )
    if gate_failure_code is not None:
        events.append(
            {
                "event": "diagnostic_preload_gate_failed",
                "run_id": "probe-run",
                "request_id": candidate["source_request_id"],
                "success": False,
                "probe_nonce": "probe-nonce",
                "pair_nonce": "pair-nonce-0",
                "pair_index": 0,
                "failure_code": gate_failure_code,
                "timestamp_ns": gate_failure_timestamp_ns,
            }
        )
    return saver_bench._saver_same_boundary_diagnostic_chain(
        events,
        candidate_request_id=candidate["source_request_id"],
        expected_run_id="probe-run",
        gate_params=_candidate_gate(0),
    )


@pytest.mark.parametrize(
    "failure_code",
    ["gpu_local_tokens_present", "adapter_ValueError"],
)
def test_same_boundary_first_failed_pair_preserves_adapter_failure_code(
    monkeypatch, tmp_path, failure_code
):
    chain = _same_boundary_adapter_failure_chain(failure_code)

    result, order = _run_same_boundary_isolated_first_failure(
        monkeypatch, tmp_path, chain
    )

    assert chain["checks"]["adapter_attestation_failed_exactly_zero"] is False
    assert chain["failed_terminal_events"][0]["event"]["failure_code"] == failure_code
    assert result["first_failed_pair"]["failure_code"] == failure_code
    assert "start-1" not in order
    assert "run-1" not in order


def test_same_boundary_first_failed_pair_ignores_adapter_failure_outside_envelope(
    monkeypatch, tmp_path
):
    chain = _same_boundary_adapter_failure_chain(
        "adapter_ValueError",
        timestamp_ns=1,
        pair_nonce="wrong-pair-nonce",
        gate_failure_code="in-envelope-gate-failure",
        gate_failure_timestamp_ns=107,
    )

    result, order = _run_same_boundary_isolated_first_failure(
        monkeypatch, tmp_path, chain
    )

    assert chain["failed_adapter_attestations"] == []
    assert result["first_failed_pair"]["failure_code"] == "in-envelope-gate-failure"
    assert "start-1" not in order


def test_same_boundary_first_failed_pair_uses_earliest_terminal_timestamp(
    monkeypatch, tmp_path
):
    chain = _same_boundary_adapter_failure_chain(
        "adapter_ValueError",
        timestamp_ns=108,
        gate_failure_code="earlier-gate-failure",
        gate_failure_timestamp_ns=107,
    )

    result, order = _run_same_boundary_isolated_first_failure(
        monkeypatch, tmp_path, chain
    )

    assert result["first_failed_pair"]["failure_code"] == "earlier-gate-failure"
    assert "start-1" not in order


def test_saver_same_boundary_pair_runs_are_isolated_after_each_raw_validation(
    monkeypatch, tmp_path
):
    order: list[str] = []
    args = SimpleNamespace(
        connector_mode="saver-offload",
        model="model-under-test",
        _saver_same_boundary_server_contract={
            "connector_mode": "saver-offload",
            "backing_mode": "eager",
            "store_admission_mode": "all",
            "metrics_mode": "diagnostic",
            "ssd_capacity_gb": 1.0,
            "block_tokens": 16,
        },
    )

    def fake_start(_args):
        pair_index = _args._saver_same_boundary_selected_pair_index
        runtime_root = Path(_args.runtime_parent) / f"run-{pair_index}"
        runtime_root.mkdir(parents=True)
        _args._runtime_root = str(runtime_root)
        _args._metrics_run_id = f"run-{pair_index}"
        _args._server_pid = 200 + pair_index
        order.append(f"start-{pair_index}")
        return SimpleNamespace(pair_index=pair_index)

    async def fake_run(_args):
        pair_index = _args._saver_same_boundary_selected_pair_index
        order.append(f"run-{pair_index}")
        return {"expected_pair_indices": [pair_index]}

    def fake_terminate(proc):
        order.append(f"stop-{proc.pair_index}")

    def fake_finalize(_args, pending):
        pair_index = pending["expected_pair_indices"][0]
        assert order[-1] == f"stop-{pair_index}"
        order.append(f"read-{pair_index}")
        return {
            "pair_index": pair_index,
            "available": True,
            "passed": True,
            "pairs": [{"pair_index": pair_index}],
            "pair_isolation": _args._saver_same_boundary_pair_isolation,
        }

    monkeypatch.setattr(saver_bench, "_require_artifact_owner", lambda _args: tmp_path)
    monkeypatch.setattr(saver_bench, "_start_server", fake_start)
    monkeypatch.setattr(saver_bench, "_run_trace_pair_diagnostic", fake_run)
    monkeypatch.setattr(saver_bench, "_terminate_owned_server", fake_terminate)
    monkeypatch.setattr(saver_bench, "_finalize_saver_same_boundary_diagnostic", fake_finalize)

    result = asyncio.run(
        saver_bench._run_saver_same_boundary_pair_isolated_diagnostic(args)
    )

    assert order == [
        "start-0", "run-0", "stop-0", "read-0",
        "start-1", "run-1", "stop-1", "read-1",
    ]
    assert result["passed"] is True
    assert result["performance_claim_eligible"] is False
    assert result["checks"]["pair_runs_independent"] is True
    assert [pair["pair_index"] for pair in result["pairs"]] == [0, 1]
