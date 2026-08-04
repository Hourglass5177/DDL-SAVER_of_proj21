"""Run the preregistered Ghost-PACE v6 causal target without full calibration.

The first pass stops at event 51800 and is the cheap causal witness.  Only if
that pass keeps the target request's prefix open does a second online replay
continue to the request boundary at event 51967.  Later arrivals cannot affect
the already-emitted event-51439 decision; the driver verifies that its semantic
projection is identical across both passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import jsonl_bytes, sha256_bytes, sha256_json, write_json
from .evaluation import _reconstruct_hits
from .policies import GhostPACEPolicy
from .replay import PRODUCTION_BOUNDED, ReplayConfig, replay_access_stream


TARGET_DECISION_EVENT = 51439
TARGET_WITNESS_EVENT = 51800
TARGET_REQUEST_END_EVENT = 51967
TARGET_REQUEST_ID = "trace-00202"
TARGET_CONTENT_ID = (
    "chain-sha256-v1:72a50dfdfc322357ff97cd416d480d18b632a174712d1a529"
    "da2512ea21c5090"
)
TARGET_MIN_CONTINUOUS_TOKENS = 2720


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_prefixes(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    witness_rows: list[dict[str, Any]] = []
    completion_rows: list[dict[str, Any]] = []
    source_row_count = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            event_seq = int(row["event_seq"])
            if event_seq != source_row_count:
                raise ValueError("target access event_seq is not contiguous from zero")
            source_row_count += 1
            if event_seq <= TARGET_WITNESS_EVENT:
                witness_rows.append(row)
            if event_seq <= TARGET_REQUEST_END_EVENT:
                completion_rows.append(row)
    if len(witness_rows) != TARGET_WITNESS_EVENT + 1:
        raise ValueError("target access stream ends before causal witness")
    if len(completion_rows) != TARGET_REQUEST_END_EVENT + 1:
        raise ValueError("target access stream ends before request completion")
    return witness_rows, completion_rows, source_row_count


def _semantic_decision(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"decision_cpu_ns", "timing_ns"}
    }


def _target_observation(
    access_rows: Sequence[Mapping[str, Any]],
    decision_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    decision_by_event = {
        int(decision["event_seq"]): decision for decision in decision_rows
    }
    resident: OrderedDict[str, None] = OrderedDict()
    target_started = False
    target_prefix_open = True
    target_continuous_tokens = 0
    target_eligible_tokens = 0
    witness: dict[str, Any] | None = None

    for row in access_rows:
        event_seq = int(row["event_seq"])
        request_id = str(row["request_id"])
        content_id = str(row["logical_content_id"])
        token_start = int(row["token_start"])
        token_count = int(row["token_count"])
        hit = content_id in resident
        if request_id == TARGET_REQUEST_ID:
            if not target_started:
                if token_start != 0:
                    raise ValueError("target request does not start at token zero")
                target_started = True
            continuous_hit = hit and target_prefix_open
            target_eligible_tokens += token_count
            if continuous_hit:
                target_continuous_tokens += token_count
            else:
                target_prefix_open = False
            if event_seq == TARGET_WITNESS_EVENT:
                witness = {
                    "event_seq": event_seq,
                    "token_start": token_start,
                    "logical_content_id": content_id,
                    "hit": hit,
                    "continuous_hit": continuous_hit,
                    "continuous_tokens_through_event": target_continuous_tokens,
                }

        decision = decision_by_event.get(event_seq)
        if hit:
            if decision is not None:
                raise ValueError("target reconstruction saw eviction on a hit")
            resident.move_to_end(content_id)
            continue
        if decision is not None:
            for selected_id in decision["selected_logical_ids"]:
                if selected_id not in resident:
                    raise ValueError("target decision selects a nonresident key")
                resident.pop(str(selected_id))
        resident[content_id] = None

    if witness is None:
        raise ValueError("target witness event was not observed")
    return {
        "request_id": TARGET_REQUEST_ID,
        "eligible_tokens_seen": target_eligible_tokens,
        "continuous_prefix_hit_tokens": target_continuous_tokens,
        "prefix_open_at_end": target_prefix_open,
        "witness": witness,
    }


def _run_stage(
    rows: Sequence[Mapping[str, Any]],
    *,
    capacity_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = GhostPACEPolicy(
        diagnostic=True,
        diagnostic_event_seq=TARGET_DECISION_EVENT,
    )
    result = replay_access_stream(
        rows,
        policy=policy,
        config=ReplayConfig(
            capacity_bytes=capacity_bytes,
            mode=PRODUCTION_BOUNDED,
            diagnostic=True,
            diagnostic_event_seq=TARGET_DECISION_EVENT,
        ),
    )
    _reconstruct_hits(
        rows,
        result.decision_rows,
        capacity_bytes=capacity_bytes,
        replay_mode=PRODUCTION_BOUNDED,
    )
    decision = next(
        row
        for row in result.decision_rows
        if int(row["event_seq"]) == TARGET_DECISION_EVENT
    )
    candidate = next(
        (
            row
            for row in decision["candidate_table"]
            if row["logical_content_id"] == TARGET_CONTENT_ID
        ),
        None,
    )
    evidence = {
        "decision_event": TARGET_DECISION_EVENT,
        "selected_logical_ids": list(decision["selected_logical_ids"]),
        "reason": decision["reason"],
        "fallback_reason": decision["fallback_reason"],
        "policy_state_digest": decision["policy_state_digest"],
        "target_candidate": None if candidate is None else dict(candidate),
        "semantic_decision_sha256": sha256_json(_semantic_decision(decision)),
    }
    return (
        {
            "event_count": len(rows),
            "last_event_seq": int(rows[-1]["event_seq"]),
            "access_prefix_sha256": sha256_bytes(jsonl_bytes(rows)),
            "summary": dict(result.summary),
            "target": _target_observation(rows, result.decision_rows),
        },
        evidence,
    )


def _git_identity(repository: Path) -> dict[str, Any]:
    def run(*args: str) -> bytes:
        return subprocess.check_output(
            ("git", "-C", str(repository), *args),
            stderr=subprocess.DEVNULL,
        )

    diff = run("diff", "--binary")
    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD").decode().strip(),
        "dirty": bool(status),
        "status_sha256": sha256_bytes(status),
        "diff_sha256": sha256_bytes(diff),
    }


def run_target(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    access = args.access.resolve()
    access_manifest = args.access_manifest.resolve()
    repository = args.repository.resolve()
    source_sha256 = _file_sha256(access)
    manifest_sha256 = _file_sha256(access_manifest)
    if source_sha256 != args.expected_access_sha256:
        raise ValueError("target access SHA does not match preregistration")
    if manifest_sha256 != args.expected_manifest_sha256:
        raise ValueError("target access manifest SHA does not match preregistration")

    witness_rows, completion_rows, source_row_count = _load_prefixes(access)
    witness, witness_decision = _run_stage(
        witness_rows,
        capacity_bytes=args.capacity_bytes,
    )
    witness_pass = bool(
        witness["target"]["witness"]["hit"]
        and witness["target"]["witness"]["continuous_hit"]
        and witness["target"]["prefix_open_at_end"]
        and witness_decision["target_candidate"] is not None
        and not witness_decision["target_candidate"]["selected"]
        and witness_decision["fallback_reason"] is None
    )

    completion: dict[str, Any] | None = None
    completion_decision: dict[str, Any] | None = None
    if witness_pass:
        completion, completion_decision = _run_stage(
            completion_rows,
            capacity_bytes=args.capacity_bytes,
        )
    decision_stable = bool(
        completion_decision is not None
        and completion_decision["semantic_decision_sha256"]
        == witness_decision["semantic_decision_sha256"]
    )
    qualified = bool(
        witness_pass
        and completion is not None
        and completion["target"]["continuous_prefix_hit_tokens"]
        >= TARGET_MIN_CONTINUOUS_TOKENS
        and decision_stable
    )
    result = {
        "schema_version": "saver.ghost-pace-v6-target.v1",
        "qualification": {
            "passed": qualified,
            "causal_witness_passed": witness_pass,
            "completion_pass_ran": completion is not None,
            "event_51439_semantic_stable_after_later_arrivals": decision_stable,
            "minimum_continuous_prefix_hit_tokens": (
                TARGET_MIN_CONTINUOUS_TOKENS
            ),
        },
        "identity": {
            "policy_id": "ghost-pace.v6",
            "capacity_bytes": args.capacity_bytes,
            "replay_mode": PRODUCTION_BOUNDED,
            "source_access_sha256": source_sha256,
            "source_access_manifest_sha256": manifest_sha256,
            "source_row_count": source_row_count,
            "repository": _git_identity(repository),
        },
        "causal_witness": {
            **witness,
            "future_rows_passed": 0,
            "source_rows_after_witness_not_passed": (
                source_row_count - len(witness_rows)
            ),
            "event_51439": witness_decision,
        },
        "request_completion": (
            None
            if completion is None or completion_decision is None
            else {
                **completion,
                "rows_after_witness_passed_in_arrival_order": (
                    len(completion_rows) - len(witness_rows)
                ),
                "event_51439": completion_decision,
            }
        ),
    }
    manifest = {
        "schema_version": "saver.ghost-pace-v6-target-manifest.v1",
        "argv": list(sys.argv),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "inputs": {
            "access": str(access),
            "access_sha256": source_sha256,
            "access_manifest": str(access_manifest),
            "access_manifest_sha256": manifest_sha256,
        },
        "repository": result["identity"]["repository"],
        "driver_source_sha256": _file_sha256(Path(__file__).resolve()),
        "result_sha256": sha256_json(result),
    }
    return result, manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access", type=Path, required=True)
    parser.add_argument("--access-manifest", type=Path, required=True)
    parser.add_argument("--expected-access-sha256", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--capacity-bytes", type=int, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.capacity_bytes <= 0:
        raise ValueError("target capacity must be positive")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    result, manifest = run_target(args)
    write_json(output_dir / "target-result.json", result)
    write_json(output_dir / "target-manifest.json", manifest)
    print(json.dumps(result["qualification"], sort_keys=True))
    return 0 if result["qualification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
