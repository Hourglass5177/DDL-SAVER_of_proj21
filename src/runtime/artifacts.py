"""Shared helpers for immutable run-scoped benchmark artifacts."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from src.saver.telemetry.jsonl import load_jsonl_objects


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
