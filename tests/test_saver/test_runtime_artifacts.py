import hashlib
import json

from src.runtime.artifacts import (
    load_jsonl_objects,
    sha256_file,
    write_sha256_manifest,
)


def test_sha256_file_streams_without_path_read_bytes(tmp_path, monkeypatch):
    payload = (b"0123456789abcdef" * 200_000) + b"tail"
    path = tmp_path / "large.bin"
    path.write_bytes(payload)

    monkeypatch.setattr(
        type(path),
        "read_bytes",
        lambda _self: (_ for _ in ()).throw(AssertionError("read_bytes forbidden")),
    )

    assert sha256_file(path, chunk_bytes=64 * 1024) == hashlib.sha256(
        payload
    ).hexdigest()


def test_manifest_is_deterministic_and_includes_empty_files(tmp_path):
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("", encoding="utf-8")

    manifest = write_sha256_manifest(tmp_path)
    first = manifest.read_text(encoding="utf-8")
    second = write_sha256_manifest(tmp_path).read_text(encoding="utf-8")

    assert first == second
    assert first.splitlines()[0].endswith("  a.txt")
    assert first.splitlines()[1].endswith("  b.txt")


def test_jsonl_loader_reports_malformed_and_non_object_records(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps({"event": "ok"}) + "\n{truncated\n[]\n",
        encoding="utf-8",
    )

    records, errors = load_jsonl_objects([path])

    assert records == [{"event": "ok"}]
    assert [error["line"] for error in errors] == [2, 3]
