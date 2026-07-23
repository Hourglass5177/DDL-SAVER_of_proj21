"""Shared helpers for immutable run-scoped benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def sha256_file(path: str | Path, *, chunk_bytes: int = _HASH_CHUNK_BYTES) -> str:
    """Hash a file with bounded memory, including sparse and multi-GiB files."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256_manifest(root: str | Path) -> Path:
    """Atomically publish a deterministic manifest for one artifact tree."""
    root_path = Path(root)
    manifest = root_path / "MANIFEST.sha256"
    temporary = manifest.with_suffix(manifest.suffix + ".tmp")
    entries = [
        f"{sha256_file(path)}  {path.relative_to(root_path).as_posix()}"
        for path in sorted(root_path.rglob("*"))
        if path.is_file() and path not in {manifest, temporary}
    ]
    temporary.write_text(
        "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8"
    )
    os.replace(temporary, manifest)
    return manifest


def load_jsonl_objects(
    paths: Iterable[str | Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream JSONL objects and return every malformed/non-object line."""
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
