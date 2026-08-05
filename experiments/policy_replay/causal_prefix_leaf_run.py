"""Run one authority-bound causal-prefix-leaf analysis audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from .causal_prefix_leaf_signal import (
    BASELINE_REPLAY_MODE,
    build_causal_prefix_leaf_report,
    replay_causal_prefix_leaf_signal,
)
from .contracts import (
    ContractError,
    canonical_json_bytes,
)


def _repository_identity() -> tuple[str, bool]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(
            f"cannot observe causal-prefix repository identity: {exc}"
        ) from exc
    if not commit:
        raise ContractError("causal-prefix repository commit is empty")
    return commit, dirty


def _load_evaluation(
    path: Path, *, expected_sha256: str
) -> dict[str, Any]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ContractError("causal-prefix LRU evaluation SHA256 differs")
    try:
        evaluation = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(
            "causal-prefix LRU evaluation is not valid JSON"
        ) from exc
    if not isinstance(evaluation, dict):
        raise ContractError("causal-prefix LRU evaluation must be an object")
    return evaluation


class _CanonicalAccessRows:
    """Single-pass canonical JSONL reader with an inline SHA check."""

    def __init__(self, path: Path, *, expected_sha256: str) -> None:
        self.path = path
        self.expected_sha256 = expected_sha256
        self._consumed = False
        self._verified = False

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self._consumed:
            raise ContractError("causal-prefix access stream is single-use")
        self._consumed = True
        hasher = hashlib.sha256()
        try:
            handle = self.path.open("rb")
        except OSError as exc:
            raise ContractError(
                f"cannot open causal-prefix access stream: {exc}"
            ) from exc
        with handle:
            for line_number, line in enumerate(handle, start=1):
                hasher.update(line)
                if not line or not line.endswith(b"\n"):
                    raise ContractError(
                        "causal-prefix access JSONL must end every row with newline"
                    )
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ContractError(
                        "invalid causal-prefix access JSONL at line "
                        f"{line_number}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ContractError(
                        f"causal-prefix access row {line_number} must be an object"
                    )
                yield row
        if hasher.hexdigest() != self.expected_sha256:
            raise ContractError("causal-prefix access SHA256 differs")
        self._verified = True

    def require_verified(self) -> None:
        if not self._consumed or not self._verified:
            raise ContractError("causal-prefix access SHA256 was not verified")


def _write_new_canonical_json(path: Path, value: dict[str, Any]) -> str:
    if path.exists():
        raise ContractError("causal-prefix output path must be new")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(value)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def run_causal_prefix_leaf_analysis(
    *,
    access_path: Path,
    access_sha256: str,
    baseline_evaluation_path: Path,
    baseline_evaluation_sha256: str,
    capacity_bytes: int,
    output_path: Path,
    argv: Sequence[str],
) -> dict[str, Any]:
    """Verify authorities, replay once, and publish one compact JSON result."""
    if type(capacity_bytes) is not int or capacity_bytes <= 0:
        raise ContractError("causal-prefix capacity must be positive")
    if not argv or any(not isinstance(item, str) or not item for item in argv):
        raise ContractError("causal-prefix argv must be fully observed")

    baseline = _load_evaluation(
        baseline_evaluation_path,
        expected_sha256=baseline_evaluation_sha256,
    )
    baseline_identity = baseline["identity"]
    if (
        baseline_identity["policy_id"] != "lru-reference.v1"
        or baseline_identity["trace_role"] != "calibration"
        or baseline_identity["replay_mode"] != BASELINE_REPLAY_MODE
        or baseline_identity["capacity_bytes"] != capacity_bytes
        or baseline_identity["access_stream_sha256"] != access_sha256
    ):
        raise ContractError("causal-prefix LRU authority identity differs")

    repository_commit, repository_dirty = _repository_identity()
    rows = _CanonicalAccessRows(access_path, expected_sha256=access_sha256)
    replay = replay_causal_prefix_leaf_signal(
        rows,
        capacity_bytes=capacity_bytes,
    )
    rows.require_verified()
    report = build_causal_prefix_leaf_report(
        replay,
        baseline_evaluation=baseline,
        access_sha256=access_sha256,
        baseline_evaluation_sha256=baseline_evaluation_sha256,
        capacity_bytes=capacity_bytes,
        repository_commit=repository_commit,
        repository_dirty=repository_dirty,
        argv=argv,
    )
    output_sha256 = _write_new_canonical_json(output_path, report)
    return {
        "output": str(output_path),
        "output_sha256": output_sha256,
        "signal_go": report["gate"]["signal_go"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access", required=True, type=Path)
    parser.add_argument("--access-sha256", required=True)
    parser.add_argument(
        "--baseline-evaluation",
        "--evaluation",
        dest="baseline_evaluation",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--baseline-evaluation-sha256",
        "--evaluation-sha256",
        dest="baseline_evaluation_sha256",
        required=True,
    )
    parser.add_argument(
        "--capacity-bytes", "--capacity", dest="capacity_bytes", required=True, type=int
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    recorded_argv = list(sys.argv if argv is None else [parser.prog, *argv])
    try:
        result = run_causal_prefix_leaf_analysis(
            access_path=args.access,
            access_sha256=args.access_sha256,
            baseline_evaluation_path=args.baseline_evaluation,
            baseline_evaluation_sha256=args.baseline_evaluation_sha256,
            capacity_bytes=args.capacity_bytes,
            output_path=args.output,
            argv=recorded_argv,
        )
    except (ContractError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "run_causal_prefix_leaf_analysis"]
