"""Fail-closed content evidence for registered native benchmarks.

Formal runs execute the exact bytes read by :func:`build_native_input_snapshot`.
The same immutable snapshot is tokenized to derive APC identities, so a caller
cannot pair a pre-built identity with different trace, manifest, or event files.

Native result seals in this module are deliberately *unkeyed content seals*, not
signatures.  They detect divergence from a seal that a caller already possesses
or has pinned in an external CI record.  A party able to replace both artifacts
and the seal can create a new internally consistent seal; proving execution
authenticity requires an external trust anchor.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .benchmark_arms import arm_by_id
from .workload_identity import (
    ResolvedModelCacheDomain,
    TokenizedTraceIdentity,
    TokenizerLike,
    build_tokenized_trace_identity,
    canonical_digest,
)

EVIDENCE_BINDING_SCHEMA_VERSION = "saver.native-evidence-binding.v2"
NATIVE_RESULT_CONTENT_SEAL_SCHEMA_VERSION = "saver.native-result-content-seal.v1"
RUN_PROFILE_SCHEMA_VERSION = "saver.native-run-profile.v1"
REGISTERED_TRACE_SCHEMA_VERSION = "saver.registered-native-trace.v1"
NATIVE_RESULT_CONTENT_SEAL_FIELD = "native_result_content_seal"
NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD = "native_result_content_seal_digest"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_RESULT_PATH_CONTRACT = "result-json-parent-relative.v1"
_SERVER_LOG_CONTRACT = "exact-final-bytes-after-producer-close.v1"
_RESULT_FILE_NAME = "result.json"
_UNSEALED_RUNTIME_STATE = ("ssd",)
_REQUIRED_RESULT_ARTIFACTS = frozenset({"events", "requests.jsonl", "server.log"})
_OPTIONAL_DECLARED_ARTIFACTS = {
    "expected_recovery_shadow": "expected-recovery-shadow.json",
    "output_isolation": "output-isolation.json",
    "output_probe": "output-probe.json",
}
_MAX_RESULT_DOCUMENT_BYTES = 64 * 1024 * 1024
_HASH_CHUNK_BYTES = 8 * 1024 * 1024


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _stat_identity(value: os.stat_result) -> tuple[int, ...]:
    """Return fields that expose replacement or mutation during one scan."""

    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _require_secure_open_flags() -> tuple[int, int]:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory is None:
        raise RuntimeError("native result sealing requires O_NOFOLLOW and O_DIRECTORY")
    close_on_exec = getattr(os, "O_CLOEXEC", 0)
    return nofollow | close_on_exec, directory


def _result_root(result_path: Path) -> Path:
    path = Path(result_path)
    if path.name != _RESULT_FILE_NAME:
        raise ValueError("native result content seal requires a path named result.json")
    return path.parent


def _open_result_root(root: Path) -> tuple[int, tuple[int, ...]]:
    nofollow, directory = _require_secure_open_flags()
    try:
        path_stat = root.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"native result root does not exist: {root}") from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise ValueError(f"native result root must not be a symlink: {root}")
    if not stat.S_ISDIR(path_stat.st_mode):
        raise ValueError(f"native result root is not a directory: {root}")
    try:
        descriptor = os.open(root, os.O_RDONLY | nofollow | directory)
    except OSError as exc:
        raise RuntimeError(f"native result root changed while opening: {root}") from exc
    opened = os.fstat(descriptor)
    if _stat_identity(path_stat) != _stat_identity(opened):
        os.close(descriptor)
        raise RuntimeError(f"native result root changed while opening: {root}")
    return descriptor, _stat_identity(opened)


def _assert_result_root_stable(
    root: Path,
    descriptor: int,
    expected_identity: tuple[int, ...],
) -> None:
    opened = os.fstat(descriptor)
    try:
        path_stat = root.lstat()
    except FileNotFoundError as exc:
        raise RuntimeError("native result root disappeared while sealing") from exc
    if (
        _stat_identity(opened) != expected_identity
        or _stat_identity(path_stat) != expected_identity
    ):
        raise RuntimeError("native result root changed while sealing")


def _entry_stat(directory_fd: int, name: str, relative_path: str) -> os.stat_result:
    try:
        value = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"native result artifact disappeared while sealing: {relative_path}"
        ) from exc
    if stat.S_ISLNK(value.st_mode):
        raise ValueError(
            f"symlinks are forbidden in native result artifacts: {relative_path}"
        )
    return value


def _hash_regular_file_at(
    directory_fd: int,
    name: str,
    relative_path: str,
    before: os.stat_result,
) -> tuple[int, bytes]:
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(
            "native result artifact is not a regular file or directory: "
            f"{relative_path}"
        )
    nofollow, _ = _require_secure_open_flags()
    try:
        descriptor = os.open(name, os.O_RDONLY | nofollow, dir_fd=directory_fd)
    except OSError as exc:
        raise RuntimeError(
            f"native result artifact changed while opening: {relative_path}"
        ) from exc
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _stat_identity(opened) != _stat_identity(
            before
        ):
            raise RuntimeError(
                f"native result artifact changed while opening: {relative_path}"
            )
        digest = hashlib.sha256()
        byte_count = 0
        while chunk := os.read(descriptor, _HASH_CHUNK_BYTES):
            digest.update(chunk)
            byte_count += len(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    path_after = _entry_stat(directory_fd, name, relative_path)
    if (
        _stat_identity(after) != _stat_identity(before)
        or _stat_identity(path_after) != _stat_identity(before)
        or byte_count != before.st_size
    ):
        raise RuntimeError(
            f"native result artifact changed while hashing: {relative_path}"
        )
    return byte_count, digest.digest()


def _read_regular_file_at(
    directory_fd: int,
    name: str,
    *,
    label: str,
    max_bytes: int,
) -> bytes:
    before = _entry_stat(directory_fd, name, name)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} is not a regular file")
    if before.st_size > max_bytes:
        raise ValueError(f"{label} exceeds the bounded document size limit")
    nofollow, _ = _require_secure_open_flags()
    try:
        descriptor = os.open(name, os.O_RDONLY | nofollow, dir_fd=directory_fd)
    except OSError as exc:
        raise RuntimeError(f"{label} changed while opening") from exc
    try:
        opened = os.fstat(descriptor)
        if _stat_identity(opened) != _stat_identity(before):
            raise RuntimeError(f"{label} changed while opening")
        payload = bytearray()
        while chunk := os.read(descriptor, min(_HASH_CHUNK_BYTES, max_bytes + 1)):
            payload.extend(chunk)
            if len(payload) > max_bytes:
                raise ValueError(f"{label} exceeds the bounded document size limit")
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    path_after = _entry_stat(directory_fd, name, name)
    if (
        _stat_identity(after) != _stat_identity(before)
        or _stat_identity(path_after) != _stat_identity(before)
        or len(payload) != before.st_size
    ):
        raise RuntimeError(f"{label} changed while reading")
    return bytes(payload)


def _framed_update(digest: Any, payload: bytes) -> None:
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


@dataclass(frozen=True)
class _ArtifactTreeSnapshot:
    digest: str
    file_count: int
    directory_count: int
    total_bytes: int
    event_file_count: int
    top_level_artifacts: tuple[str, ...]


def _artifact_tree_snapshot(root_fd: int) -> _ArtifactTreeSnapshot:
    """Hash one stable traversal, streaming every regular file's bytes."""

    tree = hashlib.sha256()
    file_count = 0
    directory_count = 0
    total_bytes = 0
    event_file_count = 0

    def names_in(directory_fd: int) -> tuple[str, ...]:
        names = os.listdir(directory_fd)
        for name in names:
            try:
                name.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "native result artifact names must be valid UTF-8"
                ) from exc
        return tuple(sorted(names, key=os.fsencode))

    root_names_before = names_in(root_fd)
    artifact_names = tuple(
        name
        for name in root_names_before
        if name not in {_RESULT_FILE_NAME, *_UNSEALED_RUNTIME_STATE}
    )
    root_kinds: dict[str, str] = {}

    def walk(directory_fd: int, components: tuple[str, ...]) -> None:
        nonlocal file_count
        nonlocal directory_count
        nonlocal event_file_count
        nonlocal total_bytes

        directory_before = _stat_identity(os.fstat(directory_fd))
        names_before = names_in(directory_fd)
        for name in names_before:
            relative_components = (*components, name)
            relative_path = "/".join(relative_components)
            before = _entry_stat(directory_fd, name, relative_path)
            path_bytes = b"/".join(os.fsencode(part) for part in relative_components)
            if stat.S_ISDIR(before.st_mode):
                _framed_update(tree, b"directory")
                _framed_update(tree, path_bytes)
                directory_count += 1
                nofollow, directory = _require_secure_open_flags()
                try:
                    child_fd = os.open(
                        name,
                        os.O_RDONLY | nofollow | directory,
                        dir_fd=directory_fd,
                    )
                except OSError as exc:
                    raise RuntimeError(
                        "native result artifact directory changed while opening: "
                        f"{relative_path}"
                    ) from exc
                try:
                    if _stat_identity(os.fstat(child_fd)) != _stat_identity(before):
                        raise RuntimeError(
                            "native result artifact directory changed while opening: "
                            f"{relative_path}"
                        )
                    walk(child_fd, relative_components)
                finally:
                    os.close(child_fd)
                path_after = _entry_stat(directory_fd, name, relative_path)
                if _stat_identity(path_after) != _stat_identity(before):
                    raise RuntimeError(
                        "native result artifact directory changed while sealing: "
                        f"{relative_path}"
                    )
                continue
            byte_count, content_digest = _hash_regular_file_at(
                directory_fd,
                name,
                relative_path,
                before,
            )
            _framed_update(tree, b"regular-file")
            _framed_update(tree, path_bytes)
            _framed_update(tree, byte_count.to_bytes(8, "big"))
            _framed_update(tree, content_digest)
            file_count += 1
            total_bytes += byte_count
            if relative_components[0] == "events":
                event_file_count += 1
        if names_before != names_in(directory_fd) or directory_before != _stat_identity(
            os.fstat(directory_fd)
        ):
            relative = "/".join(components) or "."
            raise RuntimeError(
                f"native result artifact directory changed while sealing: {relative}"
            )

    for name in root_names_before:
        if name == _RESULT_FILE_NAME:
            value = _entry_stat(root_fd, name, name)
            if not stat.S_ISREG(value.st_mode):
                raise ValueError("native result document is not a regular file")
            continue
        if name in _UNSEALED_RUNTIME_STATE:
            value = _entry_stat(root_fd, name, name)
            if not stat.S_ISDIR(value.st_mode):
                raise ValueError(
                    f"excluded native runtime state is not a directory: {name}"
                )
            continue
        value = _entry_stat(root_fd, name, name)
        root_kinds[name] = (
            "directory" if stat.S_ISDIR(value.st_mode) else "regular-file"
        )

    missing = sorted(_REQUIRED_RESULT_ARTIFACTS.difference(artifact_names))
    if missing:
        raise ValueError("native result artifacts are missing: " + ", ".join(missing))
    if root_kinds.get("events") != "directory":
        raise ValueError("native result events artifact is not a directory")
    for name in ("requests.jsonl", "server.log"):
        if root_kinds.get(name) != "regular-file":
            raise ValueError(f"native result artifact is not a regular file: {name}")

    # Walk only the sealed namespace.  result.json is represented by its
    # seal-free payload digest; ssd/ is explicitly ephemeral runtime state.
    for name in artifact_names:
        value = _entry_stat(root_fd, name, name)
        path_bytes = os.fsencode(name)
        if stat.S_ISDIR(value.st_mode):
            _framed_update(tree, b"directory")
            _framed_update(tree, path_bytes)
            directory_count += 1
            nofollow, directory = _require_secure_open_flags()
            try:
                child_fd = os.open(
                    name,
                    os.O_RDONLY | nofollow | directory,
                    dir_fd=root_fd,
                )
            except OSError as exc:
                raise RuntimeError(
                    f"native result artifact directory changed while opening: {name}"
                ) from exc
            try:
                if _stat_identity(os.fstat(child_fd)) != _stat_identity(value):
                    raise RuntimeError(
                        "native result artifact directory changed while opening: "
                        f"{name}"
                    )
                walk(child_fd, (name,))
            finally:
                os.close(child_fd)
            path_after = _entry_stat(root_fd, name, name)
            if _stat_identity(path_after) != _stat_identity(value):
                raise RuntimeError(
                    f"native result artifact directory changed while sealing: {name}"
                )
            continue
        byte_count, content_digest = _hash_regular_file_at(
            root_fd,
            name,
            name,
            value,
        )
        _framed_update(tree, b"regular-file")
        _framed_update(tree, path_bytes)
        _framed_update(tree, byte_count.to_bytes(8, "big"))
        _framed_update(tree, content_digest)
        file_count += 1
        total_bytes += byte_count

    if root_names_before != names_in(root_fd):
        raise RuntimeError("native result root entries changed while sealing")
    if event_file_count == 0:
        raise ValueError("native result events artifact contains no files")
    _framed_update(tree, file_count.to_bytes(8, "big"))
    _framed_update(tree, directory_count.to_bytes(8, "big"))
    _framed_update(tree, total_bytes.to_bytes(16, "big"))
    return _ArtifactTreeSnapshot(
        digest=tree.hexdigest(),
        file_count=file_count,
        directory_count=directory_count,
        total_bytes=total_bytes,
        event_file_count=event_file_count,
        top_level_artifacts=artifact_names,
    )


def _stable_artifact_tree_snapshot(root_fd: int) -> _ArtifactTreeSnapshot:
    first = _artifact_tree_snapshot(root_fd)
    second = _artifact_tree_snapshot(root_fd)
    if first != second:
        raise RuntimeError("native result artifacts changed between seal scans")
    return first


def _read_file_once(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"evidence input is not a file: {path}")
    return path.read_bytes()


def model_artifact_digest(path: Path) -> str:
    """Hash every model artifact byte into a path-independent tree identity.

    Hugging Face snapshots commonly contain symlinks into a blob store.  The
    linked file contents are hashed, not the machine-specific target path.
    Files are stat-checked before and after reading so a concurrently modified
    model cannot receive a stable formal identity.
    """

    root = path.resolve()
    if not root.exists():
        raise ValueError(f"model artifact does not exist: {path}")

    def tree_entries() -> tuple[tuple[str, str], ...]:
        if root.is_file():
            return ((root.name, "regular-file"),)
        entries: list[tuple[str, str]] = []
        for directory, directory_names, file_names in os.walk(
            root,
            topdown=True,
            followlinks=False,
        ):
            parent = Path(directory)
            directory_names.sort()
            file_names.sort()
            for name in directory_names:
                item = parent / name
                relative = item.relative_to(root).as_posix()
                if item.is_symlink():
                    raise ValueError(
                        f"model artifact directory symlinks are forbidden: {relative}"
                    )
                entries.append((relative, "directory"))
            for name in file_names:
                item = parent / name
                relative = item.relative_to(root).as_posix()
                kind = "symlink-file" if item.is_symlink() else "regular-file"
                entries.append((relative, kind))
        return tuple(entries)

    entries_before = tree_entries()
    files = tuple(
        root if root.is_file() else root / relative
        for relative, kind in entries_before
        if kind != "directory"
    )
    if not files:
        raise ValueError("model artifact contains no files")
    tree = hashlib.sha256()
    file_index = 0
    for relative, kind in entries_before:
        encoded_entry = os.fsencode(relative)
        tree.update(len(encoded_entry).to_bytes(8, "big"))
        tree.update(encoded_entry)
        tree.update(kind.encode("ascii"))
        if kind == "directory":
            continue
        item = files[file_index]
        file_index += 1
        link_before = item.lstat()
        if kind == "symlink-file" and not stat.S_ISLNK(link_before.st_mode):
            raise RuntimeError(f"model symlink changed while hashing: {relative}")
        if kind == "regular-file" and not stat.S_ISREG(link_before.st_mode):
            raise RuntimeError(f"model file type changed while hashing: {relative}")
        content = hashlib.sha256()
        with item.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"model artifact is not a regular file: {relative}")
            while chunk := stream.read(8 * 1024 * 1024):
                content.update(chunk)
            after = os.fstat(stream.fileno())
        path_after = item.stat()
        link_after = item.lstat()
        file_identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        if file_identity_before != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or file_identity_before != (
            path_after.st_dev,
            path_after.st_ino,
            path_after.st_size,
            path_after.st_mtime_ns,
        ):
            raise RuntimeError(f"model artifact changed while hashing: {relative}")
        if (
            link_before.st_mode,
            link_before.st_ino,
            link_before.st_size,
            link_before.st_mtime_ns,
        ) != (
            link_after.st_mode,
            link_after.st_ino,
            link_after.st_size,
            link_after.st_mtime_ns,
        ):
            raise RuntimeError(f"model artifact link changed while hashing: {relative}")
        tree.update(before.st_size.to_bytes(8, "big"))
        tree.update(content.digest())
    if entries_before != tree_entries():
        raise RuntimeError("model artifact tree changed while hashing")
    return tree.hexdigest()


def _json_document(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise TypeError(f"{label} must contain one JSON object")
    return decoded


def _strict_json_document(payload: bytes, *, label: str) -> dict[str, Any]:
    """Decode a result document while rejecting ambiguous duplicate keys."""

    def object_from_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        decoded = json.loads(payload, object_pairs_hook=object_from_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise TypeError(f"{label} must contain one JSON object")
    return decoded


def _json_lines(payload: bytes, *, label: str) -> list[dict[str, Any]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} line {line_number} is not valid JSON") from exc
        if not isinstance(row, dict):
            raise TypeError(f"{label} line {line_number} must be a JSON object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{label} must not be empty")
    return rows


def canonical_json_rows_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Bind an ordered JSON-row stream without constructing one giant list."""

    digest = hashlib.sha256()
    count = 0
    for row in rows:
        row_digest = bytes.fromhex(canonical_digest(row))
        digest.update(len(row_digest).to_bytes(8, "big"))
        digest.update(row_digest)
        count += 1
    digest.update(count.to_bytes(8, "big"))
    return digest.hexdigest()


def _digest_jsonl_file(path: Path, *, label: str) -> tuple[str, str, int]:
    """Validate and hash raw/canonical JSONL in one bounded-memory pass."""

    if not path.is_file():
        raise ValueError(f"evidence input is not a file: {path}")
    raw = hashlib.sha256()
    content = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            raw.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"{label} line {line_number} is not valid UTF-8 JSON"
                ) from exc
            if not isinstance(row, dict):
                raise TypeError(f"{label} line {line_number} must be a JSON object")
            row_digest = bytes.fromhex(canonical_digest(row))
            content.update(len(row_digest).to_bytes(8, "big"))
            content.update(row_digest)
            count += 1
    if count == 0:
        raise ValueError(f"{label} must not be empty")
    content.update(count.to_bytes(8, "big"))
    return raw.hexdigest(), content.hexdigest(), count


@dataclass(frozen=True)
class NativeModelRoute:
    """One actual API route and its vLLM cache-isolation domain."""

    route: str
    served_model_name: str
    engine_id: str
    lora_name: str | None = None

    def validate(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (self.route, self.served_model_name, self.engine_id)
        ):
            raise ValueError("native model route is incomplete")
        ResolvedModelCacheDomain(self.engine_id, self.lora_name).validate()

    def as_dict(self) -> dict[str, str | None]:
        self.validate()
        return asdict(self)

    @property
    def cache_domain(self) -> ResolvedModelCacheDomain:
        self.validate()
        return ResolvedModelCacheDomain(self.engine_id, self.lora_name)


@dataclass(frozen=True)
class NativeRunProfile:
    """All non-policy settings that can affect a formal native result."""

    model_artifact_digest: str
    saver_build_digest: str
    vllm_build_digest: str
    resolved_server_config_digest: str
    resolved_kv_cache_config_digest: str
    runtime_environment_digest: str
    ssd_filesystem_digest: str
    client_contract_digest: str
    vllm_version: str
    request_rate: float
    gpu_blocks: int
    cpu_bytes: int
    ssd_bytes: int
    block_tokens: int
    max_model_len: int
    max_concurrency: int
    gpu_memory_utilization: float
    resource_sample_interval_s: float
    request_timeout_s: float
    served_model_name: str
    model_routes: tuple[NativeModelRoute, ...]
    store_admission_mode: str
    ssd_persistence_mode: str
    ssd_backing_mode: str
    ssd_last_copy_admission: bool
    promotion_destructive_threshold_blocks: int
    active_kv_streaming: bool
    active_kv_scratch_blocks: int
    allow_gpu_capacity_failure: bool
    regret2_hot_path_profiling: bool
    add_special_tokens: bool = False
    server_arguments: tuple[str, ...] = ()
    schema_version: str = RUN_PROFILE_SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != RUN_PROFILE_SCHEMA_VERSION:
            raise ValueError("native run profile schema is invalid")
        for field in (
            "model_artifact_digest",
            "saver_build_digest",
            "vllm_build_digest",
            "resolved_server_config_digest",
            "resolved_kv_cache_config_digest",
            "runtime_environment_digest",
            "ssd_filesystem_digest",
            "client_contract_digest",
        ):
            if not _SHA256.fullmatch(getattr(self, field)):
                raise ValueError(f"native run profile has invalid {field}")
        if self.vllm_version != "0.23.0":
            raise ValueError("formal benchmark is pinned to vLLM 0.23.0")
        positive_integers = (
            self.gpu_blocks,
            self.block_tokens,
            self.max_model_len,
            self.max_concurrency,
        )
        nonnegative_integers = (
            self.cpu_bytes,
            self.ssd_bytes,
            self.promotion_destructive_threshold_blocks,
            self.active_kv_scratch_blocks,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in positive_integers
        ) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in nonnegative_integers
        ):
            raise ValueError("native run profile integer geometry is invalid")
        positive_floats = (
            self.request_rate,
            self.gpu_memory_utilization,
            self.resource_sample_interval_s,
            self.request_timeout_s,
        )
        if (
            any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
                for value in positive_floats
            )
            or not 0.0 < self.gpu_memory_utilization <= 1.0
        ):
            raise ValueError("native run profile rate or ratio is invalid")
        if not isinstance(self.served_model_name, str) or not self.served_model_name:
            raise ValueError("native run profile needs a served model name")
        if not self.model_routes:
            raise ValueError("native run profile needs registered model routes")
        for route in self.model_routes:
            route.validate()
        route_names = tuple(route.route for route in self.model_routes)
        if len(set(route_names)) != len(route_names) or route_names != tuple(
            sorted(route_names)
        ):
            raise ValueError("native model routes must be unique and sorted")
        if self.store_admission_mode not in {"adaptive", "all"}:
            raise ValueError("native run store-admission mode is invalid")
        if self.ssd_persistence_mode != "run" or self.ssd_backing_mode != "deferred":
            raise ValueError("formal benchmark requires the registered SSD modes")
        if not all(
            isinstance(value, bool)
            for value in (
                self.ssd_last_copy_admission,
                self.active_kv_streaming,
                self.allow_gpu_capacity_failure,
                self.regret2_hot_path_profiling,
                self.add_special_tokens,
            )
        ):
            raise TypeError("native run profile flags must be boolean")
        if self.add_special_tokens:
            raise ValueError("formal business traces execute without special tokens")
        if self.regret2_hot_path_profiling:
            raise ValueError("formal benchmark disables hot-path diagnostics")
        if not self.ssd_last_copy_admission:
            raise ValueError("all formal arms require common last-copy admission")
        if self.active_kv_streaming != (self.active_kv_scratch_blocks > 0):
            raise ValueError("active-KV mode and scratch geometry disagree")
        if self.server_arguments:
            raise ValueError("formal benchmark forbids free-form server arguments")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["model_routes"] = [route.as_dict() for route in self.model_routes]
        payload["server_arguments"] = list(self.server_arguments)
        return payload

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())

    def cache_domains(self) -> dict[str, ResolvedModelCacheDomain]:
        self.validate()
        return {route.route: route.cache_domain for route in self.model_routes}


@dataclass(frozen=True)
class RegisteredTraceBinding:
    """Code-regenerated identity for one formal catalog point."""

    scenario_id: str
    point_id: str
    block_tokens: int
    request_ids_by_window: tuple[tuple[str, tuple[str, ...]], ...]
    window_roles: tuple[tuple[str, str], ...]
    trace_content_digest: str
    manifest_content_digest: str
    event_content_digest: str
    schema_version: str = REGISTERED_TRACE_SCHEMA_VERSION

    def validate(self) -> None:
        if (
            self.schema_version != REGISTERED_TRACE_SCHEMA_VERSION
            or not isinstance(self.scenario_id, str)
            or not self.scenario_id
            or not isinstance(self.point_id, str)
            or not self.point_id
            or isinstance(self.block_tokens, bool)
            or not isinstance(self.block_tokens, int)
            or self.block_tokens <= 0
        ):
            raise ValueError("registered native trace identity is incomplete")
        for value in (
            self.trace_content_digest,
            self.manifest_content_digest,
            self.event_content_digest,
        ):
            if not _SHA256.fullmatch(value):
                raise ValueError("registered native trace digest is invalid")
        windows = tuple(window for window, _ in self.request_ids_by_window)
        role_windows = tuple(window for window, _ in self.window_roles)
        if (
            not windows
            or any(not isinstance(window, str) or not window for window in windows)
            or windows != role_windows
            or len(set(windows)) != len(windows)
        ):
            raise ValueError("registered native trace windows disagree")
        request_ids = tuple(
            request_id
            for _, window_request_ids in self.request_ids_by_window
            for request_id in window_request_ids
        )
        if (
            any(
                not window_request_ids
                for _, window_request_ids in self.request_ids_by_window
            )
            or any(
                not isinstance(request_id, str) or not request_id
                for request_id in request_ids
            )
            or len(set(request_ids)) != len(request_ids)
        ):
            raise ValueError("registered native trace request IDs are invalid")
        roles = tuple(role for _, role in self.window_roles)
        if (
            any(role not in {"warmup", "score", "cooldown"} for role in roles)
            or "score" not in roles
            or roles
            != tuple(
                sorted(
                    roles,
                    key={"warmup": 0, "score": 1, "cooldown": 2}.get,
                )
            )
        ):
            raise ValueError("registered native trace window roles are invalid")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "point_id": self.point_id,
            "block_tokens": self.block_tokens,
            "request_ids_by_window": {
                window: list(request_ids)
                for window, request_ids in self.request_ids_by_window
            },
            "window_roles": dict(self.window_roles),
            "trace_content_digest": self.trace_content_digest,
            "manifest_content_digest": self.manifest_content_digest,
            "event_content_digest": self.event_content_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())


@dataclass(frozen=True)
class NativeEvidenceBinding:
    scenario_id: str
    point_id: str
    arm_id: str
    arm_digest: str
    registered_trace_digest: str
    trace_digest: str
    manifest_digest: str
    event_digest: str
    tokenized_identity_digest: str
    tokenizer_digest: str
    execution_token_ids_digest: str
    data_plane_digest: str
    scoring_contract_digest: str
    block_chain_digest: str
    run_profile_digest: str
    schema_version: str = EVIDENCE_BINDING_SCHEMA_VERSION

    def validate(self) -> None:
        if (
            self.schema_version != EVIDENCE_BINDING_SCHEMA_VERSION
            or not isinstance(self.scenario_id, str)
            or not self.scenario_id
            or not isinstance(self.point_id, str)
            or not self.point_id
            or not isinstance(self.arm_id, str)
            or not self.arm_id
        ):
            raise ValueError("native evidence binding identity is incomplete")
        for field in (
            "arm_digest",
            "registered_trace_digest",
            "trace_digest",
            "manifest_digest",
            "event_digest",
            "tokenized_identity_digest",
            "tokenizer_digest",
            "execution_token_ids_digest",
            "data_plane_digest",
            "scoring_contract_digest",
            "block_chain_digest",
            "run_profile_digest",
        ):
            if not _SHA256.fullmatch(getattr(self, field)):
                raise ValueError(f"native evidence binding has invalid {field}")

    def as_dict(self) -> dict[str, str]:
        self.validate()
        return asdict(self)

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())


@dataclass(frozen=True)
class NativeResultContentSeal:
    """Unkeyed, relocatable content identity for one finalized native result.

    The seal covers the complete semantic ``result.json`` payload except the
    seal fields themselves, plus exact bytes and relative paths for every
    result-root artifact except ``ssd/``.  ``server.log`` means the exact final
    bytes observed after its producer has stopped and closed the log.

    This is not a signature and cannot prove who produced a run.  Callers that
    need provenance must pin :attr:`digest` in an external trust anchor and
    pass that digest back to :func:`validate_resumed_evidence`.
    """

    result_payload_digest: str
    artifact_tree_digest: str
    artifact_file_count: int
    artifact_directory_count: int
    artifact_total_bytes: int
    event_file_count: int
    top_level_artifacts: tuple[str, ...]
    digest_algorithm: str = "sha256"
    path_contract: str = _RESULT_PATH_CONTRACT
    server_log_contract: str = _SERVER_LOG_CONTRACT
    excluded_runtime_state: tuple[str, ...] = _UNSEALED_RUNTIME_STATE
    schema_version: str = NATIVE_RESULT_CONTENT_SEAL_SCHEMA_VERSION

    def validate(self) -> None:
        if (
            self.schema_version != NATIVE_RESULT_CONTENT_SEAL_SCHEMA_VERSION
            or self.digest_algorithm != "sha256"
            or self.path_contract != _RESULT_PATH_CONTRACT
            or self.server_log_contract != _SERVER_LOG_CONTRACT
            or self.excluded_runtime_state != _UNSEALED_RUNTIME_STATE
        ):
            raise ValueError("native result content seal contract is invalid")
        for value in (self.result_payload_digest, self.artifact_tree_digest):
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError("native result content seal digest is invalid")
        counts = (
            self.artifact_file_count,
            self.artifact_directory_count,
            self.artifact_total_bytes,
            self.event_file_count,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts
        ):
            raise ValueError("native result content seal counts are invalid")
        if (
            self.artifact_file_count < 3
            or self.artifact_directory_count < 1
            or self.event_file_count < 1
            or self.event_file_count > self.artifact_file_count
        ):
            raise ValueError("native result content seal artifact set is incomplete")
        if (
            not isinstance(self.top_level_artifacts, tuple)
            or any(
                not isinstance(value, str) or not value
                for value in self.top_level_artifacts
            )
            or self.top_level_artifacts
            != tuple(sorted(self.top_level_artifacts, key=os.fsencode))
            or len(set(self.top_level_artifacts)) != len(self.top_level_artifacts)
            or not _REQUIRED_RESULT_ARTIFACTS.issubset(self.top_level_artifacts)
            or any(
                value in {_RESULT_FILE_NAME, *_UNSEALED_RUNTIME_STATE}
                for value in self.top_level_artifacts
            )
        ):
            raise ValueError(
                "native result content seal top-level artifacts are invalid"
            )

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "digest_algorithm": self.digest_algorithm,
            "path_contract": self.path_contract,
            "server_log_contract": self.server_log_contract,
            "excluded_runtime_state": list(self.excluded_runtime_state),
            "result_payload_digest": self.result_payload_digest,
            "artifact_tree_digest": self.artifact_tree_digest,
            "artifact_file_count": self.artifact_file_count,
            "artifact_directory_count": self.artifact_directory_count,
            "artifact_total_bytes": self.artifact_total_bytes,
            "event_file_count": self.event_file_count,
            "top_level_artifacts": list(self.top_level_artifacts),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> NativeResultContentSeal:
        expected_fields = {
            "schema_version",
            "digest_algorithm",
            "path_contract",
            "server_log_contract",
            "excluded_runtime_state",
            "result_payload_digest",
            "artifact_tree_digest",
            "artifact_file_count",
            "artifact_directory_count",
            "artifact_total_bytes",
            "event_file_count",
            "top_level_artifacts",
        }
        if set(payload) != expected_fields:
            raise ValueError("native result content seal fields are invalid")
        top_level = payload["top_level_artifacts"]
        excluded = payload["excluded_runtime_state"]
        if (
            not isinstance(top_level, Sequence)
            or isinstance(top_level, (str, bytes))
            or not isinstance(excluded, Sequence)
            or isinstance(excluded, (str, bytes))
        ):
            raise TypeError("native result content seal paths must be arrays")
        seal = cls(
            schema_version=payload["schema_version"],
            digest_algorithm=payload["digest_algorithm"],
            path_contract=payload["path_contract"],
            server_log_contract=payload["server_log_contract"],
            excluded_runtime_state=tuple(excluded),
            result_payload_digest=payload["result_payload_digest"],
            artifact_tree_digest=payload["artifact_tree_digest"],
            artifact_file_count=payload["artifact_file_count"],
            artifact_directory_count=payload["artifact_directory_count"],
            artifact_total_bytes=payload["artifact_total_bytes"],
            event_file_count=payload["event_file_count"],
            top_level_artifacts=tuple(top_level),
        )
        seal.validate()
        return seal

    @property
    def digest(self) -> str:
        return canonical_digest(self.as_dict())


@dataclass(frozen=True)
class NativeInputSnapshot:
    """Immutable input bytes plus identities computed from those bytes."""

    trace_bytes: bytes
    manifest_bytes: bytes
    event_digest: str
    event_count: int
    tokenized_identity: TokenizedTraceIdentity
    binding: NativeEvidenceBinding

    def execution_inputs(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Decode fresh execution objects without reading mutable files again."""

        return _json_lines(
            self.trace_bytes,
            label="trace snapshot",
        ), _json_document(self.manifest_bytes, label="manifest snapshot")


def build_native_input_snapshot(
    *,
    registered_trace: RegisteredTraceBinding,
    arm_id: str,
    run_profile: NativeRunProfile,
    trace_path: Path,
    manifest_path: Path,
    event_path: Path,
    tokenizer: TokenizerLike,
    max_in_memory_blocks: int = 100_000,
    scratch_dir: Path | None = None,
) -> NativeInputSnapshot:
    """Read once, verify against code-regenerated content, and bind execution."""

    registered_trace.validate()
    arm = arm_by_id(arm_id)
    run_profile.validate()
    if registered_trace.block_tokens != run_profile.block_tokens:
        raise ValueError("registered trace and native profile block sizes disagree")

    trace_bytes = _read_file_once(trace_path)
    manifest_bytes = _read_file_once(manifest_path)
    rows = _json_lines(trace_bytes, label="native trace")
    manifest = _json_document(manifest_bytes, label="native manifest")
    event_digest, event_content_digest, event_count = _digest_jsonl_file(
        event_path,
        label="native events",
    )
    if canonical_json_rows_digest(rows) != registered_trace.trace_content_digest:
        raise ValueError("native trace differs from its code-regenerated point")
    if canonical_digest(manifest) != registered_trace.manifest_content_digest:
        raise ValueError("native manifest differs from its code-regenerated point")
    if event_content_digest != registered_trace.event_content_digest:
        raise ValueError("native events differ from their code-regenerated point")
    if manifest.get("point_id") != registered_trace.point_id:
        raise ValueError("native manifest point ID differs from the registry")
    business = manifest.get("business_workload")
    if (
        not isinstance(business, Mapping)
        or business.get("catalog_id") != registered_trace.scenario_id
    ):
        raise ValueError("native manifest scenario differs from the registry")

    identity = build_tokenized_trace_identity(
        rows,
        tokenizer,
        block_tokens=registered_trace.block_tokens,
        add_special_tokens=run_profile.add_special_tokens,
        request_ids_by_window=dict(registered_trace.request_ids_by_window),
        window_roles=dict(registered_trace.window_roles),
        model_cache_domains=run_profile.cache_domains(),
        max_in_memory_blocks=max_in_memory_blocks,
        scratch_dir=scratch_dir,
    )
    binding = NativeEvidenceBinding(
        scenario_id=registered_trace.scenario_id,
        point_id=registered_trace.point_id,
        arm_id=arm.arm_id,
        arm_digest=arm.digest,
        registered_trace_digest=registered_trace.digest,
        trace_digest=_sha256_bytes(trace_bytes),
        manifest_digest=_sha256_bytes(manifest_bytes),
        event_digest=event_digest,
        tokenized_identity_digest=identity.digest,
        tokenizer_digest=identity.tokenizer_digest,
        execution_token_ids_digest=identity.execution_token_ids_digest,
        data_plane_digest=identity.data_plane_digest,
        scoring_contract_digest=identity.scoring_contract_digest,
        block_chain_digest=identity.block_chain_digest,
        run_profile_digest=run_profile.digest,
    )
    binding.validate()
    return NativeInputSnapshot(
        trace_bytes=trace_bytes,
        manifest_bytes=manifest_bytes,
        event_digest=event_digest,
        event_count=event_count,
        tokenized_identity=identity,
        binding=binding,
    )


def _seal_free_result_payload(result: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(result)
    payload.pop(NATIVE_RESULT_CONTENT_SEAL_FIELD, None)
    payload.pop(NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD, None)
    return payload


def _validate_artifact_declarations(
    result: Mapping[str, Any],
    top_level_artifacts: tuple[str, ...],
) -> None:
    """Check native-run artifact roles without trusting their absolute paths."""

    artifacts = result.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise TypeError("native result has no artifact declarations")
    required = {
        "events": "events",
        "requests": "requests.jsonl",
        "result": "result.json",
        "server_log": "server.log",
    }
    for role, expected_name in required.items():
        value = artifacts.get(role)
        if not isinstance(value, str) or not value or Path(value).name != expected_name:
            raise ValueError(f"native result artifact declaration is invalid: {role}")
    top_level = set(top_level_artifacts)
    for role, expected_name in _OPTIONAL_DECLARED_ARTIFACTS.items():
        value = artifacts.get(role)
        physically_present = expected_name in top_level
        declared_present = isinstance(value, str) and bool(value)
        if physically_present != declared_present:
            raise ValueError(
                f"native result optional artifact presence disagrees: {expected_name}"
            )
        if declared_present and Path(value).name != expected_name:
            raise ValueError(f"native result artifact declaration is invalid: {role}")


def _content_seal_from_snapshot(
    result: Mapping[str, Any],
    snapshot: _ArtifactTreeSnapshot,
) -> NativeResultContentSeal:
    seal = NativeResultContentSeal(
        result_payload_digest=canonical_digest(_seal_free_result_payload(result)),
        artifact_tree_digest=snapshot.digest,
        artifact_file_count=snapshot.file_count,
        artifact_directory_count=snapshot.directory_count,
        artifact_total_bytes=snapshot.total_bytes,
        event_file_count=snapshot.event_file_count,
        top_level_artifacts=snapshot.top_level_artifacts,
    )
    seal.validate()
    return seal


def build_native_result_content_seal(
    result: Mapping[str, Any],
    *,
    result_path: Path,
) -> NativeResultContentSeal:
    """Build an unkeyed seal over a finalized native result and artifacts.

    ``result_path`` must be named ``result.json``.  Its parent is the relocation
    root: artifact absolute paths reported inside the result are never used to
    locate evidence.  Every root entry except ``result.json`` and ephemeral
    ``ssd/`` state is sealed by relative path, entry type, byte length, and exact
    bytes.  Required artifacts are ``requests.jsonl``, a non-empty ``events/``
    tree, and ``server.log``.  The server log must already be final: exact bytes
    after the producer has stopped and closed it are the stable contract.

    Artifact files are streamed and the tree is scanned twice.  Symlinks,
    special files, replacement, and observed concurrent mutation fail closed.
    The returned object is a content seal, not a signature or proof of execution.
    """

    if not isinstance(result, Mapping):
        raise TypeError("native result must be a mapping")
    root = _result_root(result_path)
    root_fd, root_identity = _open_result_root(root)
    try:
        snapshot = _stable_artifact_tree_snapshot(root_fd)
        _validate_artifact_declarations(result, snapshot.top_level_artifacts)
        seal = _content_seal_from_snapshot(result, snapshot)
        _assert_result_root_stable(root, root_fd, root_identity)
        return seal
    finally:
        os.close(root_fd)


def _read_result_document_at(root_fd: int) -> dict[str, Any]:
    return _strict_json_document(
        _read_regular_file_at(
            root_fd,
            _RESULT_FILE_NAME,
            label="native result document",
            max_bytes=_MAX_RESULT_DOCUMENT_BYTES,
        ),
        label="native result document",
    )


def _validate_expected_binding(
    expected: NativeEvidenceBinding,
    result: Mapping[str, Any],
) -> None:
    expected.validate()
    actual = result.get("evidence_binding")
    if not isinstance(actual, Mapping):
        raise TypeError("resumed result has no native evidence binding")
    if dict(actual) != expected.as_dict():
        mismatches = [
            field
            for field, value in expected.as_dict().items()
            if actual.get(field) != value
        ]
        unexpected = sorted(set(actual).difference(expected.as_dict()))
        mismatches.extend(f"unexpected:{field}" for field in unexpected)
        raise ValueError("resumed result evidence mismatch: " + ", ".join(mismatches))
    if result.get("evidence_binding_digest") != expected.digest:
        raise ValueError("resumed result evidence digest mismatch")


def validate_resumed_evidence(
    expected: NativeEvidenceBinding,
    result: Mapping[str, Any],
    *,
    result_path: Path | None = None,
    expected_content_seal_digest: str | None = None,
) -> None:
    """Re-read and validate a sealed result against its exact input binding.

    This API is fail-closed: ``result_path`` is mandatory in practice, and the
    on-disk result plus every sealed artifact are independently re-read.  The
    supplied in-memory mapping must exactly match ``result.json``.  Moving the
    whole result directory is supported because artifact identity is relative
    to the directory containing ``result.json``; rewriting result fields is not.

    By itself, the unkeyed seal proves only that the artifacts still match the
    seal they carry.  It does not prove execution authenticity.  A CI system or
    other trust anchor may pin ``NativeResultContentSeal.digest`` externally and
    provide it through ``expected_content_seal_digest``.
    """

    if result_path is None:
        raise ValueError("resumed native evidence validation requires result_path")
    if not isinstance(result, Mapping):
        raise TypeError("resumed native result must be a mapping")
    root = _result_root(result_path)
    root_fd, root_identity = _open_result_root(root)
    try:
        disk_result = _read_result_document_at(root_fd)
        if canonical_digest(result) != canonical_digest(disk_result):
            raise ValueError("in-memory resumed result differs from result.json")
        _validate_expected_binding(expected, disk_result)

        seal_payload = disk_result.get(NATIVE_RESULT_CONTENT_SEAL_FIELD)
        if not isinstance(seal_payload, Mapping):
            raise TypeError("resumed result has no native result content seal")
        seal = NativeResultContentSeal.from_mapping(seal_payload)
        reported_digest = disk_result.get(NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD)
        if not isinstance(reported_digest, str) or not _SHA256.fullmatch(
            reported_digest
        ):
            raise ValueError("resumed result content seal digest is invalid")
        if reported_digest != seal.digest:
            raise ValueError("resumed result content seal digest mismatch")
        if expected_content_seal_digest is not None:
            if not isinstance(
                expected_content_seal_digest, str
            ) or not _SHA256.fullmatch(expected_content_seal_digest):
                raise ValueError("expected result content seal digest is invalid")
            if reported_digest != expected_content_seal_digest:
                raise ValueError(
                    "resumed result content seal differs from external record"
                )

        snapshot = _stable_artifact_tree_snapshot(root_fd)
        _validate_artifact_declarations(
            disk_result,
            snapshot.top_level_artifacts,
        )
        observed = _content_seal_from_snapshot(disk_result, snapshot)
        if observed != seal:
            mismatches = [
                field
                for field in seal.__dataclass_fields__
                if getattr(observed, field) != getattr(seal, field)
            ]
            raise ValueError(
                "resumed result content seal mismatch: " + ", ".join(mismatches)
            )

        disk_result_after = _read_result_document_at(root_fd)
        if canonical_digest(disk_result_after) != canonical_digest(disk_result):
            raise RuntimeError(
                "native result document changed during evidence validation"
            )
        _assert_result_root_stable(root, root_fd, root_identity)
    finally:
        os.close(root_fd)


__all__ = [
    "EVIDENCE_BINDING_SCHEMA_VERSION",
    "NATIVE_RESULT_CONTENT_SEAL_DIGEST_FIELD",
    "NATIVE_RESULT_CONTENT_SEAL_FIELD",
    "NATIVE_RESULT_CONTENT_SEAL_SCHEMA_VERSION",
    "REGISTERED_TRACE_SCHEMA_VERSION",
    "RUN_PROFILE_SCHEMA_VERSION",
    "NativeEvidenceBinding",
    "NativeInputSnapshot",
    "NativeModelRoute",
    "NativeResultContentSeal",
    "NativeRunProfile",
    "RegisteredTraceBinding",
    "build_native_input_snapshot",
    "build_native_result_content_seal",
    "canonical_json_rows_digest",
    "model_artifact_digest",
    "validate_resumed_evidence",
]
