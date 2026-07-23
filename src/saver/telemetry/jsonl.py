"""Side-effect-free JSONL parsing shared by data-plane and runner tooling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def load_jsonl_objects(
    paths: Iterable[str | Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream JSONL objects and report every malformed or non-object line."""

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            stream = path.open("r", encoding="utf-8")
        except OSError as exc:
            errors.append(
                {
                    "path": str(path),
                    "line": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        with stream:
            try:
                for line_number, line in enumerate(stream, start=1):
                    try:
                        payload = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        errors.append(
                            {
                                "path": str(path),
                                "line": line_number,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        continue
                    if not isinstance(payload, dict):
                        errors.append(
                            {
                                "path": str(path),
                                "line": line_number,
                                "error": "JSONL record is not an object",
                            }
                        )
                        continue
                    records.append(payload)
            except UnicodeDecodeError as exc:
                errors.append(
                    {
                        "path": str(path),
                        "line": None,
                        "error": f"UnicodeDecodeError: {exc}",
                    }
                )
    return records, errors
