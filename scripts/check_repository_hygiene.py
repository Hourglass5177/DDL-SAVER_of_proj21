#!/usr/bin/env python3
"""Reject tracked generated output and retired parallel entry points."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable


REPO = Path(__file__).resolve().parents[1]

ALLOWED_TRACKED_PATHS = frozenset({"experiments/results/.gitkeep"})
FORBIDDEN_EXACT_PATHS = frozenset(
    {
        "AGENTS.md",
        "CLAUDE.md",
        "configs/saver_lmcache.yaml",
        "docs/development-plan.md",
        "experiments/demo_byte_capacity.py",
        "experiments/run_ablation.py",
        "experiments/run_compression_experiments.py",
        "experiments/validate_inference_quality.py",
        "src/runtime/saver_analyse.py",
        "src/runtime/saver_pressure_bench.py",
    }
)
FORBIDDEN_TRACKED_PREFIXES = (
    "experiments/final_result/",
    "experiments/results/",
    "src/events/",
    "src/saver/lmcache_plugin/",
    "tmp/",
)


def hygiene_violations(paths: Iterable[str]) -> list[str]:
    """Return deterministic violations for repository-relative tracked paths."""

    violations: set[str] = set()
    for raw_path in paths:
        path = str(raw_path).replace("\\", "/").removeprefix("./")
        if path in ALLOWED_TRACKED_PATHS:
            continue
        if path in FORBIDDEN_EXACT_PATHS or any(
            path.startswith(prefix) for prefix in FORBIDDEN_TRACKED_PREFIXES
        ):
            violations.add(path)
    return sorted(violations)


def tracked_paths() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=True,
    )
    return [
        line
        for line in result.stdout.splitlines()
        if line and (REPO / line).exists()
    ]


def main() -> None:
    violations = hygiene_violations(tracked_paths())
    if violations:
        rendered = "\n".join(f"- {path}" for path in violations)
        raise SystemExit(f"repository hygiene violations:\n{rendered}")
    print("repository hygiene: passed")


if __name__ == "__main__":
    main()
