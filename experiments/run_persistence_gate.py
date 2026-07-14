#!/usr/bin/env python3
"""Run and validate restart persistence plus targeted SSD corruption."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]


def _require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty path: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _command(args: argparse.Namespace, output_dir: Path, ssd_root: Path) -> list[str]:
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
    result: list[dict[str, Any]] = []
    for path in sorted((run_dir / "raw_metrics").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                continue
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


def _write_manifest(root: Path) -> Path:
    manifest = root / "MANIFEST.sha256"
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != manifest:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            lines.append(
                f"{digest.hexdigest()}  "
                f"{path.relative_to(root).as_posix()}"
            )
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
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
    args = parser.parse_args()

    args.output_root = args.output_root.resolve()
    args.ssd_root = args.ssd_root.resolve()
    _require_empty(args.output_root)
    _require_empty(args.ssd_root)
    corrupt_root = args.output_root / "corrupt-ssd"

    run1 = args.output_root / "run1-populate"
    run2 = args.output_root / "run2-restart"
    run_corrupt = args.output_root / "run3-corrupt"
    commands: list[list[str]] = []

    command = _command(args, run1, args.ssd_root)
    commands.append(command)
    _run(command, args.output_root / "run1.runner.log", args.hash_seed)
    result1 = _result(run1)
    _assert_exact(result1, "run1")
    _, run1_keys = _index(args.ssd_root)
    run1_file_count = _saver_files(args.ssd_root)
    run1_loads = _successful_loads(_events(run1))
    if not run1_loads:
        raise AssertionError("run1 did not promote any SSD block")
    target_keys = set(run1_loads[-1].get("key_ids", []))
    if not target_keys:
        raise AssertionError("run1 SSD load event did not record key_ids")
    shutil.copytree(args.ssd_root, corrupt_root)

    command = _command(args, run2, args.ssd_root)
    commands.append(command)
    _run(command, args.output_root / "run2.runner.log", args.hash_seed)
    result2 = _result(run2)
    _assert_exact(result2, "run2")
    events2 = _events(run2)
    loads2 = _successful_loads(events2)
    stores2 = [
        event
        for event in events2
        if event.get("event") == "ssd_store_complete"
        and int(event.get("completed_blocks", 0) or 0) > 0
    ]
    if not loads2:
        raise AssertionError("run2 did not load a persisted SSD block")
    if stores2 and int(loads2[0]["timestamp_ns"]) >= int(stores2[0]["timestamp_ns"]):
        raise AssertionError("run2 SSD load did not precede this run's first store")
    loaded_keys2 = {key for event in loads2 for key in event.get("key_ids", [])}
    if not (loaded_keys2 & run1_keys):
        raise AssertionError("run2 loaded keys do not intersect run1 persisted keys")
    if _saver_files(args.ssd_root) != run1_file_count:
        raise AssertionError("identical restart workload created duplicate SSD files")
    if int(result2.get("saver", {}).get("external_hit_tokens", 0)) <= 0:
        raise AssertionError("run2 reported no physical external hit tokens")

    corrupt_key = sorted(target_keys)[0]
    corrupted_path = _corrupt_key(corrupt_root, corrupt_key)
    command = _command(args, run_corrupt, corrupt_root)
    commands.append(command)
    _run(command, args.output_root / "run3.runner.log", args.hash_seed)
    result3 = _result(run_corrupt)
    _assert_exact(result3, "run3")
    events3 = _events(run_corrupt)
    rejected = [
        event
        for event in events3
        if event.get("event") == "ssd_load_rejected"
        and event.get("key_id") == corrupt_key
        and event.get("failure_code") == "checksum_mismatch"
        and event.get("quarantined") is True
    ]
    if not rejected:
        raise AssertionError("target corruption was not rejected and quarantined")
    quarantine = list(corrupt_root.glob("*/quarantine/*.bad"))
    if not quarantine:
        raise AssertionError("corrupt SSD block was not preserved in quarantine")

    report = {
        "schema_version": 1,
        "status": "passed",
        "python_hash_seed": args.hash_seed,
        "commands": commands,
        "run1_key_count": len(run1_keys),
        "run1_file_count": run1_file_count,
        "run2_first_load_timestamp_ns": int(loads2[0]["timestamp_ns"]),
        "run2_first_store_timestamp_ns": (
            int(stores2[0]["timestamp_ns"]) if stores2 else None
        ),
        "run2_reused_key_count": len(loaded_keys2 & run1_keys),
        "corrupt_key": corrupt_key,
        "corrupted_path": str(corrupted_path),
        "quarantine_files": [str(path) for path in quarantine],
        "exact_match": [
            result1["validation"]["exact_match"],
            result2["validation"]["exact_match"],
            result3["validation"]["exact_match"],
        ],
    }
    (args.output_root / "persistence_gate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = _write_manifest(args.output_root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
