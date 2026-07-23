import hashlib
import json
from argparse import Namespace

from experiments.run_competition_metrics import (
    _connectivity_evidence,
    _manifest_request_rate,
    run_connectivity,
)


def _request(prompt="locked prompt"):
    return {
        "request_id": "trace-0",
        "prompt": prompt,
        "phase": "cold_start",
        "session_id": "session-0",
        "tenant_id": "tenant-0",
    }


def _point():
    digest = hashlib.sha256(b"output").hexdigest()
    return {
        "passed": True,
        "git_commit": "abc123",
        "git_dirty": False,
        "resource": {"valid": True},
        "saver_physical_reuse": {"reuse_tier": None},
        "trace": {
            "request_identity": {
                "available": True,
                "matches": True,
                "response_available": True,
                "response_matches": True,
            },
            "arrival_replay_evidence": {"passed": True},
            "request_output_sha256": {"trace-0": digest},
            "phase_summary": {"cold_start": {"request_count": 1}},
        },
    }


def _args(tmp_path, request=None):
    request = request or _request()
    trace_path = tmp_path / "requests.jsonl"
    payload = (json.dumps(request, sort_keys=True, separators=(",", ":")) + "\n").encode()
    trace_path.write_bytes(payload)
    return Namespace(
        _trace_path=str(trace_path),
        _trace_requests=[request],
        _trace_manifest={
            "trace_schema_version": "saver.adaptive-trace.v2",
            "trace_sha256": hashlib.sha256(payload).hexdigest(),
            "arrival_process": {
                "type": "fixed",
                "request_rate": 0.5,
                "burstiness": 1.0,
                "profile_id": "low_pressure",
            },
            "arrival_profile": {
                "id": "low_pressure",
                "type": "fixed",
                "request_rate": 0.5,
                "burstiness": 1.0,
            },
        },
        _trace_token_lcp_verification={"verified": True},
    )


def test_connectivity_evidence_binds_prompt_hash_to_materialized_trace(tmp_path):
    args = _args(tmp_path)

    evidence = _connectivity_evidence(args, "saver-offload", _point())

    assert evidence["passed"] is True
    assert evidence["checks"]["materialized_trace_sha256"] is True
    assert evidence["checks"]["prompt_sha256_bound_to_materialized_rows"] is True
    assert evidence["request_prompt_sha256_source"].startswith("materialized JSONL")
    assert evidence["actual_reuse_tier"] == "none_observed"


def test_connectivity_evidence_rejects_in_memory_prompt_substitution(tmp_path):
    args = _args(tmp_path)
    args._trace_requests[0] = _request(prompt="substituted prompt")

    evidence = _connectivity_evidence(args, "saver-offload", _point())

    assert evidence["passed"] is False
    assert evidence["checks"]["prompt_sha256_bound_to_materialized_rows"] is False


def test_manifest_request_rate_rejects_missing_or_nonpositive_value():
    assert _manifest_request_rate({"arrival_process": {"request_rate": 0.25}}) == 0.25

    for manifest in ({}, {"arrival_process": {"request_rate": 0}}):
        try:
            _manifest_request_rate(manifest)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid connectivity rate was accepted")


def test_connectivity_runs_exactly_one_point_at_manifest_rate(monkeypatch, tmp_path):
    args = _args(tmp_path)
    args.port_base = 19000
    calls = []

    def fake_point(args, mode, offered_rps, attempt, run_dir, port):
        calls.append((mode, offered_rps, attempt, run_dir, port))
        run_dir.mkdir(parents=True)
        return _point()

    monkeypatch.setattr(
        "experiments.run_competition_metrics._run_goodput_point", fake_point
    )

    result = run_connectivity(args, "saver-offload", tmp_path / "connectivity")

    assert len(calls) == 1
    assert calls[0][1] == 0.5
    assert result["point_count"] == 1
    assert result["search_performed"] is False
    assert result["arrival_offsets_rescaled"] is False
    assert result["performance_claim_eligible"] is False
