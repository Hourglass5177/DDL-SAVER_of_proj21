"""Minimal complete same-boundary oracle and formal control-flow contracts."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json

import pytest

import src.runtime.saver_bench as saver_bench
from experiments.run_competition_metrics import (
    _abort_failed_formal_same_boundary_gate,
    _same_boundary_correctness_gate,
)
from src.runtime.saver_bench import (
    _saver_same_boundary_request_id,
    _validate_saver_same_boundary_probe,
)


def _gate():
    return {
        "saver_diagnostic_gate": {
            "schema": "saver.same-boundary-preload.v1",
            "role": "candidate",
            "probe_nonce": "probe",
            "pair_nonce": "pair",
            "pair_index": 0,
            "require_gpu_local_absent": True,
        }
    }


def _sse(cached_tokens: int) -> bytes:
    return (
        "data: "
        + json.dumps({"choices": [{"text": "answer"}]})
        + "\n"
        + "data: "
        + json.dumps(
            {
                "usage": {
                    "prompt_tokens": 16,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                }
            }
        )
        + "\ndata: [DONE]\n"
    ).encode()


def _record(role: str, order: int):
    pressure_index = 0 if role == "pressure" else None
    request_id = _saver_same_boundary_request_id(
        0, role, pressure_index=pressure_index
    )
    cached = 0 if role == "primer" else 16
    raw = _sse(cached)
    prompt = "same prompt"
    token_digest = hashlib.sha256(
        json.dumps([1] * 16, separators=(",", ":")).encode()
    ).hexdigest()
    record = {
        "success": True,
        "source_request_id": request_id,
        "response_request_id": request_id,
        "source_trace_request_id": "first-0" if role == "primer" else "repeat-0",
        "source_prompt_token_evidence": (
            None
            if role == "pressure"
            else {
                "request_id": "first-0" if role == "primer" else "repeat-0",
                "token_count": 16,
                "token_ids_sha256": token_digest,
            }
        ),
        "diagnostic_role": role,
        "pair_index": 0,
        "pressure_index": pressure_index,
        "request_order": order,
        "request_payload": {"prompt": prompt},
        "source_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_tokens": 16,
        "expected_prompt_tokens": 16,
        "completion_tokens": 3,
        "expected_output_tokens": 3,
        "cached_tokens": cached,
        "output_text": "answer",
        "output_sha256": hashlib.sha256(b"answer").hexdigest(),
        "output_utf8_bytes_length": 6,
        "raw_sse": raw.decode(),
        "raw_sse_bytes_base64": base64.b64encode(raw).decode(),
        "raw_sse_bytes_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_sse_bytes_length": len(raw),
        "sse_parse_errors": [],
    }
    if role == "candidate":
        record["request_payload"]["kv_transfer_params"] = _gate()
    return record


def _records():
    return [_record(role, index) for index, role in enumerate(
        ("primer", "reference", "pressure", "candidate")
    )]


def _events():
    candidate = _saver_same_boundary_request_id(0, "candidate")
    envelope = {
        "run_id": "run",
        "request_id": candidate,
        "success": True,
        "probe_nonce": "probe",
        "pair_nonce": "pair",
        "pair_index": 0,
    }
    receipt = {
        "receipt_id": "receipt",
        "generation_digest": "generation",
        "key_ids": ["key"],
    }
    binding = [{"key_id": "key", "logical_position": 0}]
    return [
        {
            "event": "process_start",
            "run_id": "run",
            "git_commit": "commit",
            "git_dirty": False,
            "model_id": "model",
        },
        {
            "event": "diagnostic_adapter_attested",
            **envelope,
            "timestamp_ns": 1,
            "gpu_local_tokens": 0,
            "require_gpu_local_absent": True,
        },
        {
            "event": "diagnostic_ssd_receipt_acquired",
            **envelope,
            **receipt,
            "timestamp_ns": 2,
            "read_lease_acquired": True,
            "leased_key_count": 1,
            "generations": [1],
        },
        {
            "event": "diagnostic_preload_gate_passed",
            **envelope,
            **receipt,
            "timestamp_ns": 3,
            "gpu_local_tokens": 0,
            "logical_positions": [0],
            "key_position_pairs": binding,
        },
        {
            "event": "diagnostic_ssd_receipt_transferred",
            **envelope,
            **receipt,
            "timestamp_ns": 4,
            "lease_transferred": True,
            "executor_enqueued": True,
            "job_id": 7,
        },
        {
            "event": "ssd_load_complete",
            "run_id": "run",
            "success": True,
            "timestamp_ns": 5,
            "job_id": 7,
            "completed_key_ids": ["key"],
        },
        {
            "event": "promotion_gpu_load_completed",
            **envelope,
            "timestamp_ns": 6,
            "blocks": 1,
            "tokens": 16,
            "completed_key_ids": ["key"],
            "completed_logical_positions": [0],
            "key_position_pairs": binding,
        },
    ]


def _validate(records, events):
    tokenizer = {"name_or_path": "tokenizer"}
    return _validate_saver_same_boundary_probe(
        records,
        {
            "run_id": "run",
            "root": "metrics",
            "files": ["run.scheduler.jsonl"],
            "parse_errors": [],
            "foreign_events": [],
            "events": events,
        },
        expected_run_id="run",
        expected_model="model",
        expected_git_commit="commit",
        tokenizer_identity=tokenizer,
        runtime_tokenizer_verification={
            "verified": True,
            "source": "runtime tokenizer recomputation",
            "tokenizer": tokenizer,
        },
        block_tokens=16,
        expected_pair_indices=[0],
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
            "ssd_capacity_gb": 1,
            "block_tokens": 16,
            "candidate_gate_params_by_pair": {0: _gate()},
        },
    )


def test_complete_same_boundary_raw_causal_chain_passes():
    result = _validate(_records(), _events())
    assert result["available"] is True
    assert result["passed"] is True
    assert result["failed_checks"] == []


def _tamper(kind, records, events):
    by_name = {event["event"]: event for event in events}
    if kind == "receipt":
        by_name["diagnostic_ssd_receipt_transferred"]["receipt_id"] = "other"
    elif kind == "job":
        by_name["ssd_load_complete"]["job_id"] = 8
    elif kind == "key_position":
        by_name["promotion_gpu_load_completed"]["key_position_pairs"][0][
            "logical_position"
        ] = 1
        by_name["promotion_gpu_load_completed"]["completed_logical_positions"] = [1]
    elif kind == "request":
        by_name["promotion_gpu_load_completed"]["request_id"] = "foreign"
    elif kind == "run":
        by_name["diagnostic_ssd_receipt_transferred"]["run_id"] = "other"
    elif kind == "nonce":
        by_name["diagnostic_preload_gate_passed"]["pair_nonce"] = "other"
    elif kind == "event_order":
        by_name["ssd_load_complete"]["timestamp_ns"] = 3
    elif kind == "conflict_terminal":
        candidate = _saver_same_boundary_request_id(0, "candidate")
        events.append(
            {
                "event": "diagnostic_preload_gate_failed",
                "run_id": "run",
                "request_id": candidate,
                "success": False,
                "probe_nonce": "probe",
                "pair_nonce": "pair",
                "pair_index": 0,
                "timestamp_ns": 7,
            }
        )
    else:
        raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    (
        "receipt",
        "job",
        "key_position",
        "request",
        "run",
        "nonce",
        "event_order",
        "conflict_terminal",
    ),
)
def test_same_boundary_rejects_representative_causal_tampering(kind):
    records, events = copy.deepcopy(_records()), copy.deepcopy(_events())
    _tamper(kind, records, events)
    result = _validate(records, events)
    assert result["passed"] is False
    assert result["failed_checks"]


@pytest.mark.parametrize(
    "evidence, passed",
    (
        ({"available": True, "passed": True}, True),
        ({"available": False, "passed": True}, False),
        ({"available": True, "passed": False}, False),
        (None, False),
    ),
)
def test_formal_same_boundary_gate_has_positive_and_fail_closed_paths(evidence, passed):
    gate = _same_boundary_correctness_gate(evidence, required=True)
    assert gate["passed"] is passed
    if passed:
        _abort_failed_formal_same_boundary_gate(gate, required=True)
    else:
        with pytest.raises(RuntimeError, match="same-boundary"):
            _abort_failed_formal_same_boundary_gate(gate, required=True)


def test_real_pair_isolated_runner_stops_before_starting_second_pair(
    monkeypatch, tmp_path
):
    calls = []
    args = type("Args", (), {})()
    args.runtime_parent = None
    args.connector_mode = "saver-offload"
    args._saver_same_boundary_selected_pair_index = None
    args._saver_same_boundary_server_contract = {
        "connector_mode": "saver-offload",
        "backing_mode": "eager",
    }

    def start(current):
        pair = current._saver_same_boundary_selected_pair_index
        calls.append(("start", pair))
        current._runtime_root = current.runtime_parent
        current._server_pid = 100 + pair
        current._metrics_run_id = f"run-{pair}"
        return object()

    async def replay(current):
        pair = current._saver_same_boundary_selected_pair_index
        calls.append(("replay", pair))
        return {"expected_pair_indices": [pair]}

    def terminate(_process):
        calls.append(("terminate", args._saver_same_boundary_selected_pair_index))
        return {"clean": True}

    def finalize(current, pending):
        pair = current._saver_same_boundary_selected_pair_index
        calls.append(("finalize", pair))
        assert pending["expected_pair_indices"] == [pair]
        return {
            "pair_index": pair,
            "available": False,
            "passed": False,
            "checks": {"physical_chain": False},
            "failed_checks": ["physical_chain"],
            "pairs": [
                {
                    "pair_index": pair,
                    "diagnostic_chain": {
                        "failed_terminal_events": [
                            {"event": {"failure_code": "causal_chain_failed"}}
                        ]
                    },
                }
            ],
            "pair_isolation": current._saver_same_boundary_pair_isolation,
        }

    monkeypatch.setattr(saver_bench, "_require_artifact_owner", lambda _args: tmp_path)
    monkeypatch.setattr(saver_bench, "_start_server", start)
    monkeypatch.setattr(saver_bench, "_run_trace_pair_diagnostic", replay)
    monkeypatch.setattr(saver_bench, "_terminate_owned_server", terminate)
    monkeypatch.setattr(
        saver_bench, "_finalize_saver_same_boundary_diagnostic", finalize
    )

    result = asyncio.run(
        saver_bench._run_saver_same_boundary_pair_isolated_diagnostic(args)
    )

    assert calls == [
        ("start", 0),
        ("replay", 0),
        ("terminate", 0),
        ("finalize", 0),
    ]
    assert result["stopped_before_pair_index"] == 1
    assert result["first_failed_pair"]["pair_index"] == 0
    assert result["first_failed_pair"]["failure_code"] == "causal_chain_failed"
