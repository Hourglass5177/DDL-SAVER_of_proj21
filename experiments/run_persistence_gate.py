#!/usr/bin/env python3
"""Run and validate restart persistence plus targeted SSD corruption."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.artifacts import (
    load_jsonl_objects,
    write_sha256_manifest as _write_manifest,
)

_SAVER_PREFIX = struct.Struct("<8sII")
_SAVER_MAGIC = b"SVRKVSSD"
_SAVER_SCHEMA_VERSION = 1
_MAX_SAVER_HEADER_BYTES = 64 * 1024


def _require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty path: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _command(
    args: argparse.Namespace,
    output_dir: Path,
    ssd_root: Path,
    *,
    require_roundtrip: bool,
) -> list[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "src/runtime/saver_bench.py"),
        "--connector-mode",
        "saver-offload",
        "--workload",
        "tier_stress",
        "--model",
        args.model,
        "--context-len",
        str(args.context_len),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--output-len",
        str(args.output_len),
        "--lmcache-cpu-gb",
        str(args.cpu_gb),
        "--saver-ssd-gb",
        str(args.ssd_gb),
        "--saver-ssd-root",
        str(ssd_root),
        "--mlt-mode",
        "off",
        "--seed",
        str(args.seed),
        "--port",
        str(args.port),
        "--output-dir",
        str(output_dir),
    ]
    if require_roundtrip:
        command.append("--require-offload-roundtrip")
    if args.model_path:
        command.extend(["--model-path", args.model_path])
    if args.served_model_name:
        command.extend(["--served-model-name", args.served_model_name])
    if args.wsl:
        command.append("--wsl")
    return command


def _run(command: list[str], log_path: Path, hash_seed: str) -> None:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
    env["SAVER_LOAD_VERIFY"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"benchmark failed with exit code {result.returncode}; see {log_path}"
        )


def _events(run_dir: Path) -> list[dict[str, Any]]:
    result, parse_errors = load_jsonl_objects(
        sorted((run_dir / "raw_metrics").glob("*.jsonl"))
    )
    if parse_errors:
        raise RuntimeError(
            "persistence raw metrics contain "
            f"{len(parse_errors)} malformed records"
        )
    return sorted(result, key=lambda event: int(event.get("timestamp_ns", 0)))


def _result(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "single_result.json").read_text(encoding="utf-8"))


def _index(ssd_root: Path) -> tuple[Path, set[str]]:
    indexes = list(ssd_root.glob("*/index.sqlite3"))
    if len(indexes) != 1:
        raise RuntimeError(f"expected one SSD namespace, found {len(indexes)}")
    connection = sqlite3.connect(indexes[0])
    try:
        keys = {str(row[0]) for row in connection.execute("SELECT key FROM blocks")}
    finally:
        connection.close()
    return indexes[0], keys


def _indexed_path(ssd_root: Path, key: str) -> Path | None:
    index_path, _ = _index(ssd_root)
    connection = sqlite3.connect(index_path)
    try:
        row = connection.execute(
            "SELECT relpath FROM blocks WHERE key = ?", (key,)
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return index_path.parent / "blocks" / str(row[0])


def _saver_files(ssd_root: Path) -> int:
    return sum(1 for _ in ssd_root.glob("*/blocks/**/*.saver"))


def _successful_loads(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        event
        for event in events
        if event.get("event") == "ssd_load_complete"
        and event.get("success") is True
        and int(event.get("completed_blocks", 0) or 0) > 0
    ]


def _promotion_key_ids(event: dict[str, Any]) -> tuple[str, ...]:
    keys = _event_key_ids(event, "completed_key_ids")
    completed = int(
        event.get("completed_blocks", event.get("blocks", len(keys))) or 0
    )
    if len(keys) != completed:
        raise AssertionError(
            f"{event.get('event')}: completed key/count mismatch "
            f"({len(keys)} != {completed})"
        )
    return keys


def _physical_ssd_to_gpu_chain(
    events: list[dict[str, Any]],
    eligible_keys: set[str],
    *,
    require_store_before_load: bool,
    require_load_before_first_store: bool,
) -> dict[str, Any]:
    first_publication_ns = min(
        (
            int(event.get("timestamp_ns", 0))
            for event in events
            if event.get("event") == "ssd_store_published"
            and event.get("success") is True
        ),
        default=sys.maxsize,
    )
    stored_keys: set[str] = set()
    loaded_at: dict[str, int] = {}
    completed_keys: set[str] = set()
    completed_tokens = 0
    physical_read_bytes = 0

    for event in sorted(events, key=lambda item: int(item.get("timestamp_ns", 0))):
        name = event.get("event")
        timestamp_ns = int(event.get("timestamp_ns", 0))
        if name == "ssd_store_complete" and event.get("success") is True:
            stored_keys.update(_completed_key_ids(event))
        elif name == "ssd_load_complete" and event.get("success") is True:
            keys = _completed_key_ids(event)
            completed_bytes = int(event.get("completed_bytes", 0) or 0)
            if keys and completed_bytes <= 0:
                raise AssertionError(
                    "successful SSD load did not report physical completed bytes"
                )
            physical_read_bytes += completed_bytes
            for key in keys:
                if key not in eligible_keys:
                    continue
                if require_store_before_load and key not in stored_keys:
                    continue
                if (
                    require_load_before_first_store
                    and timestamp_ns >= first_publication_ns
                ):
                    continue
                loaded_at[key] = timestamp_ns
        elif (
            name == "promotion_gpu_load_completed"
            and event.get("success") is True
        ):
            keys = _promotion_key_ids(event)
            causal = {
                key
                for key in keys
                if key in loaded_at and loaded_at[key] <= timestamp_ns
            }
            completed_keys.update(causal)
            if keys and causal == set(keys):
                completed_tokens += int(event.get("tokens", 0) or 0)

    return {
        "completed_keys": completed_keys,
        "completed_tokens": completed_tokens,
        "physical_read_bytes": physical_read_bytes,
        "first_publication_timestamp_ns": (
            None if first_publication_ns == sys.maxsize else first_publication_ns
        ),
    }


def _assert_stage_identity(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    name: str,
) -> tuple[str, str]:
    config = result.get("config", {})
    run_id = str(config.get("run_id", "") or "")
    metrics_run_id = str(config.get("metrics_run_id", "") or "")
    commit = str(config.get("metrics_git_commit", "") or "")
    if not run_id or metrics_run_id != run_id:
        raise AssertionError(f"{name}: benchmark/metrics run identity mismatch")
    if not commit:
        raise AssertionError(f"{name}: metrics Git commit is missing")
    if config.get("metrics_git_dirty") is not False:
        raise AssertionError(f"{name}: persistence evidence requires a clean commit")
    event_run_ids = {str(event.get("run_id", "") or "") for event in events}
    if event_run_ids != {run_id}:
        raise AssertionError(
            f"{name}: raw metric run IDs do not match the result run ID"
        )
    return run_id, commit


def _assert_no_job_failures(
    events: list[dict[str, Any]],
    *,
    allow_corrupt_key: str | None = None,
) -> None:
    for event in events:
        name = event.get("event")
        if name == "ssd_store_complete" and event.get("success") is False:
            raise AssertionError("unexpected SSD store job failure")
        if name != "ssd_load_complete" or event.get("success") is not False:
            continue
        if (
            allow_corrupt_key
            and event.get("failed_key") == allow_corrupt_key
            and event.get("failure_code") == "checksum_mismatch"
        ):
            continue
        raise AssertionError("unexpected SSD load job failure")


def _assert_no_load_rejections(
    events: list[dict[str, Any]], name: str
) -> None:
    if any(event.get("event") == "ssd_load_rejected" for event in events):
        raise AssertionError(f"{name}: SSD load rejection is not allowed")


def _validate_restart_reuse(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    persisted_keys: set[str],
) -> dict[str, Any]:
    _assert_exact(result, "run2")
    run_id, commit = _assert_stage_identity(result, events, "run2")
    _assert_no_load_rejections(events, "run2")
    _assert_no_job_failures(events)
    chain = _physical_ssd_to_gpu_chain(
        events,
        persisted_keys,
        require_store_before_load=False,
        require_load_before_first_store=True,
    )
    completed_keys = set(chain["completed_keys"])
    if not completed_keys:
        raise AssertionError(
            "run2 did not restore a run1 key from SSD into the GPU "
            "before this run's first store"
        )
    system_read_bytes = int(
        result.get("system", {}).get("ssd_read_bytes", 0) or 0
    )
    external_hit_tokens = int(
        result.get("saver", {}).get("external_hit_tokens", 0) or 0
    )
    completed_blocks = int(
        result.get("saver", {}).get("ssd_gpu_load_completed_blocks", 0) or 0
    )
    if int(chain["physical_read_bytes"]) <= 0 or system_read_bytes <= 0:
        raise AssertionError("run2 reported no physical SSD read bytes")
    if int(chain["completed_tokens"]) <= 0 or external_hit_tokens <= 0:
        raise AssertionError("run2 reported no physical external hit tokens")
    if external_hit_tokens < int(chain["completed_tokens"]):
        raise AssertionError(
            "run2 external hit tokens do not cover causal SSD-to-GPU completions"
        )
    if completed_blocks < len(completed_keys):
        raise AssertionError(
            "run2 aggregate GPU completion blocks do not cover causal keys"
        )
    return {
        "run_id": run_id,
        "commit": commit,
        "reused_key_count": len(completed_keys),
        "physical_read_bytes": system_read_bytes,
        "external_hit_tokens": external_hit_tokens,
        "gpu_completed_blocks": completed_blocks,
        "first_store_timestamp_ns": chain["first_publication_timestamp_ns"],
    }


def _validate_corruption_recovery(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    persisted_keys: set[str],
    corrupt_key: str,
) -> dict[str, Any]:
    _assert_exact(result, "run3")
    run_id, commit = _assert_stage_identity(result, events, "run3")
    _assert_no_job_failures(events, allow_corrupt_key=corrupt_key)
    rejected = [
        event
        for event in events
        if event.get("event") == "ssd_load_rejected"
        and event.get("key_id") == corrupt_key
        and event.get("failure_code") == "checksum_mismatch"
        and event.get("quarantined") is True
    ]
    if not rejected:
        raise AssertionError("target corruption was not rejected and quarantined")
    unrelated_rejections = [
        event
        for event in events
        if event.get("event") == "ssd_load_rejected" and event not in rejected
    ]
    if unrelated_rejections:
        raise AssertionError("run3 reported an unrelated SSD load rejection")

    first_rejection_ns = min(
        int(event.get("timestamp_ns", 0)) for event in rejected
    )
    latest_rejection_ns: int | None = None
    publication_ns: int | None = None
    republication_ns: int | None = None
    valid_load_ns: int | None = None
    restored_after_republication = False
    for event in sorted(events, key=lambda item: int(item.get("timestamp_ns", 0))):
        name = event.get("event")
        timestamp_ns = int(event.get("timestamp_ns", 0))
        if event in rejected:
            latest_rejection_ns = timestamp_ns
            publication_ns = None
            republication_ns = None
            valid_load_ns = None
            restored_after_republication = False
        elif (
            name == "ssd_store_published"
            and event.get("success") is True
            and event.get("key_id") == corrupt_key
            and latest_rejection_ns is not None
            and timestamp_ns > latest_rejection_ns
        ):
            publication_ns = timestamp_ns
        elif name == "ssd_store_complete" and event.get("success") is True:
            if corrupt_key not in _completed_key_ids(event):
                continue
            if publication_ns is None or timestamp_ns < publication_ns:
                raise AssertionError(
                    "corrupt key completed store without post-rejection publication"
                )
            republication_ns = timestamp_ns
        elif name == "ssd_load_complete" and event.get("success") is True:
            if corrupt_key not in _completed_key_ids(event):
                continue
            if republication_ns is None or timestamp_ns < republication_ns:
                raise AssertionError(
                    "corrupt payload was reported as a successful SSD load"
                )
            valid_load_ns = timestamp_ns
        elif (
            name == "promotion_gpu_load_completed"
            and event.get("success") is True
        ):
            if corrupt_key not in _promotion_key_ids(event):
                continue
            if valid_load_ns is None or timestamp_ns < valid_load_ns:
                raise AssertionError(
                    "corrupt payload was reported as a successful GPU restore"
                )
            restored_after_republication = True

    unaffected = set(persisted_keys) - {corrupt_key}
    chain = _physical_ssd_to_gpu_chain(
        events,
        unaffected,
        require_store_before_load=False,
        require_load_before_first_store=False,
    )
    if not chain["completed_keys"]:
        raise AssertionError(
            "run3 did not restore any unaffected persisted key into the GPU"
        )
    system_read_bytes = int(
        result.get("system", {}).get("ssd_read_bytes", 0) or 0
    )
    external_hit_tokens = int(
        result.get("saver", {}).get("external_hit_tokens", 0) or 0
    )
    if int(chain["physical_read_bytes"]) <= 0 or system_read_bytes <= 0:
        raise AssertionError("run3 reported no physical SSD read bytes")
    if int(chain["completed_tokens"]) <= 0 or external_hit_tokens <= 0:
        raise AssertionError("run3 reported no unaffected physical external hit")
    if external_hit_tokens < int(chain["completed_tokens"]):
        raise AssertionError(
            "run3 external hit tokens do not cover unaffected causal "
            "SSD-to-GPU completions"
        )
    return {
        "run_id": run_id,
        "commit": commit,
        "first_rejected_timestamp_ns": first_rejection_ns,
        "latest_rejected_timestamp_ns": latest_rejection_ns,
        "target_republished": republication_ns is not None,
        "target_restored_after_republication": restored_after_republication,
        "unaffected_reused_key_count": len(chain["completed_keys"]),
        "unaffected_causal_tokens": int(chain["completed_tokens"]),
        "physical_read_bytes": system_read_bytes,
        "external_hit_tokens": external_hit_tokens,
    }


def _loaded_keys_before_first_store(
    loads: list[dict[str, Any]], stores: list[dict[str, Any]]
) -> set[str]:
    first_store_ns = (
        int(stores[0].get("timestamp_ns", 0)) if stores else sys.maxsize
    )
    return {
        key
        for event in loads
        if int(event.get("timestamp_ns", 0)) < first_store_ns
        for key in _completed_key_ids(event)
    }


def _event_key_ids(event: dict[str, Any], field: str) -> tuple[str, ...]:
    value = event.get(field, [])
    if not isinstance(value, list):
        raise AssertionError(f"{event.get('event')}: {field} must be a list")
    keys = tuple(str(key) for key in value)
    if len(keys) != len(set(keys)):
        raise AssertionError(f"{event.get('event')}: {field} contains duplicate keys")
    return keys


def _completed_key_ids(event: dict[str, Any]) -> tuple[str, ...]:
    completed = int(event.get("completed_blocks", 0) or 0)
    if "completed_key_ids" in event:
        keys = _event_key_ids(event, "completed_key_ids")
        if len(keys) != completed:
            raise AssertionError(
                f"{event.get('event')}: completed key/count mismatch "
                f"({len(keys)} != {completed})"
            )
        return keys
    if completed == 0:
        return ()
    attempted = _event_key_ids(event, "key_ids")
    attempted_blocks = int(event.get("attempted_blocks", len(attempted)) or 0)
    if event.get("success") is True and completed == attempted_blocks == len(attempted):
        return attempted
    raise AssertionError(
        f"{event.get('event')}: exact completed_key_ids telemetry is required"
    )


def _reconcile_persistence_events(
    initial_keys: set[str],
    events: list[dict[str, Any]],
    final_keys: set[str],
    final_file_count: int,
) -> dict[str, int]:
    ledger = set(initial_keys)
    completed_store_count = 0
    skipped_existing_count = 0
    evicted_count = 0
    rejected_count = 0

    for event in events:
        name = event.get("event")
        if name == "ssd_evict_complete" and event.get("success") is True:
            key = str(event.get("key_id", ""))
            if not key or key not in ledger:
                raise AssertionError("SSD eviction did not reference a present key")
            ledger.remove(key)
            evicted_count += 1
        elif name == "ssd_load_rejected":
            key = str(event.get("key_id", ""))
            if key:
                ledger.discard(key)
                rejected_count += 1
        elif name == "ssd_store_published" and event.get("success") is True:
            key = str(event.get("key_id", ""))
            if not key:
                raise AssertionError("SSD publication did not identify its key")
            if key in ledger:
                raise AssertionError(
                    "SSD store reported new physical publication for existing key: "
                    + key
                )
            ledger.add(key)
            completed_store_count += 1
        elif name == "ssd_store_complete":
            skipped = _event_key_ids(event, "skipped_existing_key_ids")
            skipped_existing_count += len(skipped)

    published = Counter(
        str(event.get("key_id"))
        for event in events
        if event.get("event") == "ssd_store_published"
        and event.get("success") is True
    )
    completed = Counter(
        key
        for event in events
        if event.get("event") == "ssd_store_complete"
        for key in _completed_key_ids(event)
    )
    if published != completed:
        raise AssertionError(
            "SSD physical publication events do not match completed store keys"
        )

    if ledger != final_keys:
        raise AssertionError(
            "SSD event ledger does not match the final index "
            f"(event_only={len(ledger - final_keys)}, "
            f"index_only={len(final_keys - ledger)})"
        )
    if final_file_count != len(final_keys):
        raise AssertionError(
            "SSD file/index mismatch "
            f"({final_file_count} files != {len(final_keys)} indexed keys)"
        )
    return {
        "completed_store_count": completed_store_count,
        "skipped_existing_count": skipped_existing_count,
        "evicted_count": evicted_count,
        "rejected_count": rejected_count,
    }


def _assert_exact(result: dict[str, Any], name: str) -> None:
    if result.get("phase", {}).get("num_errors") != 0:
        raise AssertionError(f"{name}: request errors were reported")
    if result.get("validation", {}).get("exact_match") is not True:
        raise AssertionError(f"{name}: output was not exact")


def _corrupt_key(ssd_root: Path, key: str) -> Path:
    index_path, _ = _index(ssd_root)
    connection = sqlite3.connect(index_path)
    try:
        row = connection.execute(
            "SELECT relpath FROM blocks WHERE key = ?", (key,)
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise RuntimeError(f"target key is absent from SSD index: {key}")
    path = index_path.parent / "blocks" / str(row[0])
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 0xFF
    path.write_bytes(payload)
    return path


def _validate_saver_file(path: Path, expected_key: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < _SAVER_PREFIX.size:
        raise AssertionError("replacement SSD block has a truncated header")
    magic, version, header_len = _SAVER_PREFIX.unpack_from(raw)
    if magic != _SAVER_MAGIC or version != _SAVER_SCHEMA_VERSION:
        raise AssertionError("replacement SSD block has an unsupported schema")
    if header_len <= 0 or header_len > _MAX_SAVER_HEADER_BYTES:
        raise AssertionError("replacement SSD block has an invalid header length")
    payload_offset = _SAVER_PREFIX.size + header_len
    if payload_offset > len(raw):
        raise AssertionError("replacement SSD block metadata is truncated")
    header = json.loads(raw[_SAVER_PREFIX.size:payload_offset])
    payload = raw[payload_offset:]
    actual_key = f"{header.get('block_hash')}:g{header.get('group')}"
    if actual_key != expected_key:
        raise AssertionError("replacement SSD block key does not match its index")
    if int(header.get("payload_size", -1)) != len(payload):
        raise AssertionError("replacement SSD block payload geometry is invalid")
    checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
    if checksum != header.get("checksum"):
        raise AssertionError("replacement SSD block checksum is invalid")
    return {
        "path": str(path),
        "payload_bytes": len(payload),
        "checksum": checksum,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--served-model-name")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ssd-root", type=Path, required=True)
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4608)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--output-len", type=int, default=4)
    parser.add_argument("--cpu-gb", type=float, default=0.25)
    parser.add_argument("--ssd-gb", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-seed", default="0")
    parser.add_argument("--port", type=int, default=18910)
    parser.add_argument("--wsl", action="store_true")
    return parser.parse_args()


def _execute(args: argparse.Namespace, report: dict[str, Any]) -> None:
    commands = report["commands"]

    corrupt_root = args.output_root / "corrupt-ssd"

    run1 = args.output_root / "run1-populate"
    run2 = args.output_root / "run2-restart"
    run_corrupt = args.output_root / "run3-corrupt"
    command = _command(
        args, run1, args.ssd_root, require_roundtrip=True
    )
    commands.append(command)
    _run(command, args.output_root / "run1.runner.log", args.hash_seed)
    result1 = _result(run1)
    _assert_exact(result1, "run1")
    events1 = _events(run1)
    run1_id, run1_commit = _assert_stage_identity(result1, events1, "run1")
    _assert_no_load_rejections(events1, "run1")
    gate1 = result1.get("functional_evidence_gate", {})
    if gate1.get("passed") is not True:
        raise AssertionError("run1 did not pass the same-run offload roundtrip gate")
    _, run1_keys = _index(args.ssd_root)
    run1_file_count = _saver_files(args.ssd_root)
    run1_chain = _physical_ssd_to_gpu_chain(
        events1,
        run1_keys,
        require_store_before_load=True,
        require_load_before_first_store=False,
    )
    target_keys = set(run1_chain["completed_keys"])
    if not target_keys:
        raise AssertionError("run1 did not complete a same-key SSD-to-GPU roundtrip")
    run1_reconciliation = _reconcile_persistence_events(
        set(), events1, run1_keys, run1_file_count
    )
    report.update(
        {
            "completed_stage": "run1-populate",
            "run1_run_id": run1_id,
            "git_commit": run1_commit,
            "run1_key_count": len(run1_keys),
            "run1_file_count": run1_file_count,
            "run1_roundtrip_key_count": len(target_keys),
            "run1_reconciliation": run1_reconciliation,
        }
    )
    shutil.copytree(args.ssd_root, corrupt_root)

    command = _command(
        args, run2, args.ssd_root, require_roundtrip=False
    )
    commands.append(command)
    _run(command, args.output_root / "run2.runner.log", args.hash_seed)
    result2 = _result(run2)
    events2 = _events(run2)
    restart_evidence = _validate_restart_reuse(result2, events2, run1_keys)
    if restart_evidence["commit"] != run1_commit:
        raise AssertionError("run2 Git commit differs from run1")
    if restart_evidence["run_id"] == run1_id:
        raise AssertionError("run2 reused the run1 metrics identity")
    loads2 = _successful_loads(events2)
    stores2 = [
        event
        for event in events2
        if event.get("event") == "ssd_store_published"
        and event.get("success") is True
    ]
    loaded_keys2 = {key for event in loads2 for key in _completed_key_ids(event)}
    reused_keys2 = loaded_keys2 & run1_keys
    reused_before_first_store = (
        _loaded_keys_before_first_store(loads2, stores2) & run1_keys
    )
    if not reused_keys2:
        raise AssertionError("run2 loaded keys do not intersect run1 persisted keys")
    if not reused_before_first_store:
        raise AssertionError(
            "run2 did not reuse a run1 key before this run's first store"
        )
    _, run2_keys = _index(args.ssd_root)
    run2_file_count = _saver_files(args.ssd_root)
    reconciliation = _reconcile_persistence_events(
        run1_keys, events2, run2_keys, run2_file_count
    )
    report.update(
        {
            "completed_stage": "run2-restart",
            "run2_key_count": len(run2_keys),
            "run2_file_count": run2_file_count,
            "run2_first_load_timestamp_ns": int(loads2[0]["timestamp_ns"]),
            "run2_first_store_timestamp_ns": restart_evidence[
                "first_store_timestamp_ns"
            ],
            "run2_reused_key_count": len(reused_keys2),
            "run2_reused_before_first_store_count": len(
                reused_before_first_store
            ),
            "run2_external_hit_tokens": int(
                result2.get("saver", {}).get("external_hit_tokens", 0)
            ),
            "run2_restart_evidence": restart_evidence,
            "run2_reconciliation": reconciliation,
        }
    )

    corrupt_key = sorted(target_keys)[0]
    corrupted_path = _corrupt_key(corrupt_root, corrupt_key)
    command = _command(
        args, run_corrupt, corrupt_root, require_roundtrip=False
    )
    commands.append(command)
    _run(command, args.output_root / "run3.runner.log", args.hash_seed)
    result3 = _result(run_corrupt)
    events3 = _events(run_corrupt)
    corruption_evidence = _validate_corruption_recovery(
        result3, events3, run1_keys, corrupt_key
    )
    if corruption_evidence["commit"] != run1_commit:
        raise AssertionError("run3 Git commit differs from run1")
    if corruption_evidence["run_id"] in {run1_id, restart_evidence["run_id"]}:
        raise AssertionError("run3 reused an earlier metrics identity")
    quarantine = list(corrupt_root.glob("*/quarantine/*.bad"))
    if not quarantine:
        raise AssertionError("corrupt SSD block was not preserved in quarantine")
    replacement_path = _indexed_path(corrupt_root, corrupt_key)
    if replacement_path is None:
        corrupt_key_final_state = "absent_after_rejection"
        replacement = None
    else:
        replacement = _validate_saver_file(replacement_path, corrupt_key)
        if corruption_evidence["target_republished"] is not True:
            raise AssertionError(
                "corrupt key exists without a post-rejection physical republication"
            )
        corrupt_key_final_state = "republished_valid"
    _, run3_keys = _index(corrupt_root)
    run3_file_count = _saver_files(corrupt_root)
    run3_reconciliation = _reconcile_persistence_events(
        run1_keys, events3, run3_keys, run3_file_count
    )
    report.update(
        {
            "status": "passed",
            "completed_stage": "run3-corrupt",
            "corrupt_key": corrupt_key,
            "corrupted_path": str(corrupted_path),
            "corrupt_key_final_state": corrupt_key_final_state,
            "corrupt_key_replacement": replacement,
            "quarantine_files": [str(path) for path in quarantine],
            "run3_corruption_evidence": corruption_evidence,
            "run3_reconciliation": run3_reconciliation,
            "exact_match": [
                result1["validation"]["exact_match"],
                result2["validation"]["exact_match"],
                result3["validation"]["exact_match"],
            ],
        }
    )


def main() -> None:
    args = _parse_args()
    args.output_root = args.output_root.resolve()
    args.ssd_root = args.ssd_root.resolve()
    _require_empty(args.output_root)
    _require_empty(args.ssd_root)
    report: dict[str, Any] = {
        "schema_version": 3,
        "status": "running",
        "completed_stage": "initialized",
        "python_hash_seed": args.hash_seed,
        "commands": [],
    }
    failure: Exception | None = None
    try:
        _execute(args, report)
    except Exception as exc:
        failure = exc
        report.update(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    report_path = args.output_root / "persistence_gate.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = _write_manifest(args.output_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest}")
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
