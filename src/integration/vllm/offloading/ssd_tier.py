"""Crash-consistent SSD secondary tier for vLLM KV offloading."""

from __future__ import annotations

import hashlib
import errno
import json
import os
import sqlite3
import struct
import threading
import time
import zlib
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

import numpy as np

from vllm.v1.kv_offload.base import (
    OffloadKey,
    ReqContext,
    RequestOffloadingContext,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.tiering.base import (
    JobMetadata,
    JobResult,
    SecondaryTierManager,
)

from .metrics import OffloadMetrics
from .io_executor import DualPriorityBlockExecutor

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

    from .policy import SAVERPolicyCoordinator


_MAGIC = b"SVRKVSSD"
_SCHEMA_VERSION = 1
_PREFIX = struct.Struct("<8sII")
_MAX_HEADER_BYTES = 64 * 1024
_FAULT_MODES = {
    "none",
    "enospc_before_write",
    "error_after_publish",
    "cancel_before_load_commit",
}


class SSDFaultInjector:
    """One-shot phase fault used only by explicit correctness gates."""

    def __init__(self, mode: str = "none") -> None:
        normalized = str(mode).lower()
        if normalized not in _FAULT_MODES:
            raise ValueError(f"unknown SSD fault mode: {mode}")
        self.mode = normalized
        self._fired = False
        self._lock = threading.Lock()

    def trigger(self, phase: str) -> None:
        with self._lock:
            if self._fired or self.mode != phase:
                return
            self._fired = True
        if phase == "enospc_before_write":
            raise OSError(errno.ENOSPC, "injected SSD capacity failure")
        if phase == "cancel_before_load_commit":
            raise OSError(errno.ECANCELED, "injected SSD load cancellation")
        raise RuntimeError("injected SSD failure after payload publication")


@dataclass(frozen=True)
class _JobOutcome:
    success: bool
    attempted_blocks: int
    completed_blocks: int = 0
    completed_bytes: int = 0
    failure_code: str = ""
    failed_key: str = ""
    quarantined: bool = False
    completed_keys: tuple[str, ...] = ()
    skipped_existing_keys: tuple[str, ...] = ()
    policy_skipped_keys: tuple[str, ...] = ()
    resource_skipped_keys: tuple[str, ...] = ()
    timings_us: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _PendingJob:
    future: Future[_JobOutcome]
    keys: dict[str, OffloadKey]
    active_keys: frozenset[str]
    reservation: int
    direction: str
    start_ns: int
    # Deliberately excludes HTTP request identity: SSD completion is
    # asynchronous, and the scheduler cannot safely attribute it to a request.
    origin: str = "unknown"


@dataclass(frozen=True)
class _StoreBlockOutcome:
    key_text: str
    row: tuple[str, str, int, int, str, int] | None = None
    payload_bytes: int = 0
    directory: Path | None = None
    skipped_existing: bool = False
    failure_code: str = ""
    timings_us: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _LoadBlockOutcome:
    key_text: str
    success: bool
    failure_code: str = ""
    quarantined: bool = False
    timings_us: dict[str, float] = field(default_factory=dict)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _key_parts(key: OffloadKey) -> tuple[str, int]:
    return get_offload_block_hash(key).hex(), int(get_offload_group_idx(key))


def _key_text(key: OffloadKey) -> str:
    digest, group = _key_parts(key)
    return f"{digest}:g{group}"


class SAVERSSDSecondaryTier(SecondaryTierManager):
    """Persistent, bounded, whole-block SSD tier.

    The scheduler is the only owner of this object. Worker processes write
    their rank slices into the shared CPU mmap; vLLM calls ``submit_store``
    only after all worker transfers for the logical block have completed.
    """

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str = "saver_ssd",
        *,
        root_dir: str,
        capacity_bytes: int,
        namespace: dict[str, object],
        n_read_threads: int = 0,
        n_write_threads: int = 0,
        max_pending_jobs: int | None = None,
        max_pending_read_jobs: int | None = None,
        max_pending_write_jobs: int | None = None,
        max_pending_write_bytes: int | None = None,
        persistence_mode: str = "restart",
        coordinator: "SAVERPolicyCoordinator | None" = None,
        fault_injector: SSDFaultInjector | None = None,
    ) -> None:
        super().__init__(offloading_spec, primary_kv_view, tier_type)
        if capacity_bytes <= 0:
            raise ValueError("SSD capacity_bytes must be positive")
        if primary_kv_view.ndim != 2 or primary_kv_view.strides is None:
            raise ValueError("primary KV view must be a two-dimensional row view")

        self._block_size = int(primary_kv_view.shape[1])
        self._primary_bytes = primary_kv_view.cast("B")
        if capacity_bytes < self._block_size + _PREFIX.size:
            raise ValueError("SSD capacity cannot hold one complete logical block")
        self._capacity_bytes = int(capacity_bytes)
        try:
            effective_cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            effective_cpus = os.cpu_count() or 1
        read_threads = (
            int(n_read_threads)
            if int(n_read_threads) > 0
            else max(2, min(8, effective_cpus // 3))
        )
        write_threads = (
            int(n_write_threads)
            if int(n_write_threads) > 0
            else max(1, min(4, effective_cpus // 6))
        )
        legacy_limit = (
            max(1, int(max_pending_jobs)) if max_pending_jobs is not None else None
        )
        self._max_pending_read_jobs = max(
            1,
            int(
                max_pending_read_jobs
                if max_pending_read_jobs is not None
                else legacy_limit or 2 * read_threads
            ),
        )
        self._max_pending_write_jobs = max(
            1,
            int(
                max_pending_write_jobs
                if max_pending_write_jobs is not None
                else legacy_limit or 2 * write_threads
            ),
        )
        default_pending_bytes = max(self._block_size, len(self._primary_bytes) // 2)
        self._max_pending_write_bytes = max(
            self._block_size,
            int(
                max_pending_write_bytes
                if max_pending_write_bytes is not None
                else default_pending_bytes
            ),
        )
        self._persistence_mode = str(persistence_mode).lower()
        if self._persistence_mode not in {"run", "restart"}:
            raise ValueError("SSD persistence_mode must be run or restart")
        self._strict_durability = self._persistence_mode == "restart"
        self._checksum_algorithm = (
            "blake2b-128" if self._strict_durability else "crc32"
        )
        self._coordinator = coordinator
        self._fault_injector = fault_injector or SSDFaultInjector()
        self._namespace = dict(namespace)
        self._namespace["ssd_schema"] = _SCHEMA_VERSION
        self._namespace["ssd_checksum_algorithm"] = self._checksum_algorithm
        namespace_json = _canonical_json(self._namespace)
        self._namespace_id = hashlib.sha256(namespace_json).hexdigest()[:24]
        extra = getattr(offloading_spec, "extra_config", {})
        self._metrics = OffloadMetrics(
            str(extra.get("metrics_dir", Path(root_dir) / "metrics")),
            str(extra.get("metrics_run_id", "unscoped")),
            "scheduler",
            mode=str(extra.get("metrics_mode", "diagnostic")),
        )

        self._root = Path(root_dir).expanduser().resolve() / self._namespace_id
        self._blocks_dir = self._root / "blocks"
        self._quarantine_dir = self._root / "quarantine"
        self._blocks_dir.mkdir(parents=True, exist_ok=True)
        self._quarantine_dir.mkdir(parents=True, exist_ok=True)
        self._write_namespace(namespace_json)

        self._lock = threading.RLock()
        self._db = sqlite3.connect(
            self._root / "index.sqlite3", check_same_thread=False, timeout=30.0
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            f"PRAGMA synchronous={'FULL' if self._strict_durability else 'NORMAL'}"
        )
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS blocks (
                key TEXT PRIMARY KEY,
                relpath TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                payload_size INTEGER NOT NULL,
                checksum TEXT NOT NULL,
                last_access_ns INTEGER NOT NULL
            )
            """
        )
        self._db.commit()

        self._active_keys: set[str] = set()
        self._pending_access_ns: dict[str, int] = {}
        self._reserved_bytes = 0
        self._jobs: dict[int, _PendingJob] = {}
        max_queued_tasks = max(
            64,
            len(primary_kv_view),
            self._max_pending_write_bytes // self._block_size,
        )
        self._executor = DualPriorityBlockExecutor(
            read_workers=read_threads,
            write_workers=write_threads,
            max_queued_tasks=max_queued_tasks,
        )
        self._reconcile()
        if self._coordinator is not None:
            self._coordinator.update_ssd_stats(self.stats())

    @property
    def namespace_id(self) -> str:
        return self._namespace_id

    def _write_namespace(self, payload: bytes) -> None:
        path = self._root / "namespace.json"
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("SSD namespace digest collision")
            return
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        self._write_all(tmp, payload, sync_data=self._strict_durability)
        os.replace(tmp, path)
        if self._strict_durability:
            self._fsync_dir(path.parent)

    def _relative_path(self, key: OffloadKey) -> Path:
        digest, group = _key_parts(key)
        return Path(digest[:2]) / digest[2:4] / f"{digest}.g{group}.saver"

    def _absolute_path(self, relative: str | Path) -> Path:
        return self._blocks_dir / relative

    def _header(self, key: OffloadKey, checksum: str) -> dict[str, object]:
        digest, group = _key_parts(key)
        return {
            "schema": _SCHEMA_VERSION,
            "namespace": self._namespace_id,
            "block_hash": digest,
            "group": group,
            "payload_size": self._block_size,
            "checksum": checksum,
            "checksum_algorithm": self._checksum_algorithm,
            "codec_requested": "none",
            "codec_effective": "none",
        }

    @staticmethod
    def _write_all(
        path: Path,
        payload: bytes | memoryview,
        *,
        sync_data: bool = True,
    ) -> tuple[float, float]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        write_started = time.perf_counter_ns()
        write_finished = write_started
        sync_finished = write_started
        try:
            view = memoryview(payload)
            offset = 0
            while offset < len(view):
                written = os.write(fd, view[offset:])
                if written <= 0:
                    raise OSError("short SSD write")
                offset += written
            write_finished = time.perf_counter_ns()
            if sync_data:
                os.fdatasync(fd)
            sync_finished = time.perf_counter_ns()
        finally:
            os.close(fd)
        return (
            (write_finished - write_started) / 1_000.0,
            (sync_finished - write_finished) / 1_000.0,
        )

    @staticmethod
    def _writev_all(
        path: Path,
        payloads: tuple[bytes | memoryview, ...],
        *,
        sync_data: bool,
    ) -> tuple[float, float]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        write_started = time.perf_counter_ns()
        write_finished = write_started
        sync_finished = write_started
        views = [memoryview(payload) for payload in payloads if len(payload)]
        try:
            index = 0
            offset = 0
            while index < len(views):
                current = [views[index][offset:], *views[index + 1 :]]
                written = os.writev(fd, current)
                if written <= 0:
                    raise OSError("short SSD write")
                while index < len(views) and written >= len(views[index]) - offset:
                    written -= len(views[index]) - offset
                    index += 1
                    offset = 0
                if index < len(views):
                    offset += written
            write_finished = time.perf_counter_ns()
            if sync_data:
                os.fdatasync(fd)
            sync_finished = time.perf_counter_ns()
        finally:
            for view in views:
                view.release()
            os.close(fd)
        return (
            (write_finished - write_started) / 1_000.0,
            (sync_finished - write_finished) / 1_000.0,
        )

    @staticmethod
    def _pread_exact(fd: int, target: memoryview, offset: int) -> None:
        completed = 0
        while completed < len(target):
            if hasattr(os, "preadv"):
                read = os.preadv(fd, [target[completed:]], offset + completed)
            else:
                chunk = os.pread(fd, len(target) - completed, offset + completed)
                read = len(chunk)
                target[completed : completed + read] = chunk
            if read <= 0:
                raise ValueError("truncated SSD block payload")
            completed += read

    @staticmethod
    def _combine_futures(
        futures: list[Future[Any]],
        finalize: Callable[[list[Any]], _JobOutcome],
    ) -> Future[_JobOutcome]:
        aggregate: Future[_JobOutcome] = Future()
        if not futures:
            aggregate.set_result(finalize([]))
            return aggregate
        lock = threading.Lock()
        remaining = len(futures)
        results: list[Any] = [None] * remaining

        def complete(index: int, future: Future[Any]) -> None:
            nonlocal remaining
            try:
                result: Any = future.result()
            except BaseException as exc:
                result = exc
            with lock:
                results[index] = result
                remaining -= 1
                is_last = remaining == 0
            if not is_last:
                return
            try:
                outcome = finalize(results)
            except BaseException as exc:
                aggregate.set_exception(exc)
            else:
                aggregate.set_result(outcome)

        for index, future in enumerate(futures):
            future.add_done_callback(lambda done, i=index: complete(i, done))
        return aggregate

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _encode_file(self, key: OffloadKey, payload: bytes) -> tuple[bytes, str]:
        checksum = self._checksum(payload)
        header = _canonical_json(self._header(key, checksum))
        if len(header) > _MAX_HEADER_BYTES:
            raise ValueError("SSD block header is unexpectedly large")
        return _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(header)) + header + payload, checksum

    def _validate_header(
        self, header: dict[str, object], *, expected_key: str | None
    ) -> None:
        key_text = f"{header.get('block_hash')}:g{header.get('group')}"
        if expected_key is not None and key_text != expected_key:
            raise ValueError("SSD block key mismatch")
        if header.get("namespace") != self._namespace_id:
            raise ValueError("SSD block namespace mismatch")
        if int(header.get("payload_size", -1)) != self._block_size:
            raise ValueError("SSD block payload geometry mismatch")
        if header.get("checksum_algorithm") != self._checksum_algorithm:
            raise ValueError("unsupported SSD checksum algorithm")

    def _checksum(self, payload: bytes | bytearray | memoryview) -> str:
        if self._checksum_algorithm == "crc32":
            return f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}"
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _read_header(
        self, fd: int, *, expected_key: str | None
    ) -> tuple[dict[str, object], int]:
        prefix = os.pread(fd, _PREFIX.size, 0)
        if len(prefix) != _PREFIX.size:
            raise ValueError("truncated SSD block header")
        magic, version, header_len = _PREFIX.unpack(prefix)
        if magic != _MAGIC or version != _SCHEMA_VERSION:
            raise ValueError("unsupported SSD block schema")
        if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError("invalid SSD block header length")
        raw_header = os.pread(fd, header_len, _PREFIX.size)
        if len(raw_header) != header_len:
            raise ValueError("truncated SSD block metadata")
        header = json.loads(raw_header)
        self._validate_header(header, expected_key=expected_key)
        return header, _PREFIX.size + header_len

    def _decode_bytes(
        self, raw: bytes, expected_key: str | None = None
    ) -> tuple[dict, bytes]:
        if len(raw) < _PREFIX.size:
            raise ValueError("truncated SSD block header")
        magic, version, header_len = _PREFIX.unpack_from(raw)
        if magic != _MAGIC or version != _SCHEMA_VERSION:
            raise ValueError("unsupported SSD block schema")
        if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError("invalid SSD block header length")
        payload_offset = _PREFIX.size + header_len
        if payload_offset > len(raw):
            raise ValueError("truncated SSD block metadata")
        header = json.loads(raw[_PREFIX.size:payload_offset])
        payload = raw[payload_offset:]
        self._validate_header(header, expected_key=expected_key)
        if len(payload) != self._block_size:
            raise ValueError("truncated SSD block payload")
        checksum = self._checksum(payload)
        if checksum != header.get("checksum"):
            raise ValueError("SSD block checksum mismatch")
        return header, payload

    def _decode_file(self, path: Path, expected_key: str | None = None) -> tuple[dict, bytes]:
        return self._decode_bytes(path.read_bytes(), expected_key=expected_key)

    @staticmethod
    def _failure_code(exc: BaseException) -> str:
        if isinstance(exc, OSError):
            if exc.errno == errno.ENOSPC:
                return "enospc"
            if exc.errno == errno.ECANCELED:
                return "canceled"
            if "short ssd write" in str(exc).lower():
                return "short_write"
            return f"oserror_{exc.errno or 'unknown'}"
        message = str(exc).lower()
        for marker, code in (
            ("checksum", "checksum_mismatch"),
            ("truncated", "truncated"),
            ("namespace", "namespace_mismatch"),
            ("key mismatch", "key_mismatch"),
            ("geometry", "geometry_mismatch"),
            ("schema", "schema_mismatch"),
            ("short ssd write", "short_write"),
            ("injected ssd failure after payload publication", "after_publish"),
        ):
            if marker in message:
                return code
        return type(exc).__name__.lower()

    def _quarantine(self, path: Path) -> None:
        if not path.exists():
            return
        self._quarantine_dir.mkdir(parents=True, exist_ok=True)
        target = self._quarantine_dir / f"{path.name}.{time.time_ns()}.bad"
        try:
            os.replace(path, target)
        except OSError:
            path.unlink(missing_ok=True)

    def _reconcile(self) -> None:
        for tmp in self._blocks_dir.rglob("*.tmp.*"):
            tmp.unlink(missing_ok=True)

        with self._lock:
            rows = list(self._db.execute("SELECT key, relpath, file_size FROM blocks"))
            for key, relpath, file_size in rows:
                path = self._absolute_path(relpath)
                if not path.is_file() or path.stat().st_size != int(file_size):
                    self._db.execute("DELETE FROM blocks WHERE key = ?", (key,))

            known = {
                row[0] for row in self._db.execute("SELECT relpath FROM blocks")
            }

            for path in self._blocks_dir.rglob("*.saver"):
                relpath = str(path.relative_to(self._blocks_dir))
                if relpath in known:
                    continue
                try:
                    header, payload = self._decode_file(path)
                    key = f"{header['block_hash']}:g{header['group']}"
                    self._db.execute(
                        "INSERT OR REPLACE INTO blocks VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            key,
                            relpath,
                            path.stat().st_size,
                            len(payload),
                            header["checksum"],
                            time.time_ns(),
                        ),
                    )
                except Exception:
                    self._quarantine(path)
            self._db.commit()

    def _used_bytes(self) -> int:
        row = self._db.execute("SELECT COALESCE(SUM(file_size), 0) FROM blocks").fetchone()
        return int(row[0] if row else 0)

    def _record_access_locked(self, key_text: str, timestamp_ns: int) -> None:
        self._pending_access_ns[key_text] = max(
            int(timestamp_ns), self._pending_access_ns.get(key_text, 0)
        )

    def _flush_accesses_locked(self) -> None:
        if not self._pending_access_ns:
            return
        updates = tuple(
            (timestamp_ns, key_text)
            for key_text, timestamp_ns in self._pending_access_ns.items()
        )
        self._db.executemany(
            "UPDATE blocks SET last_access_ns = ? WHERE key = ?",
            updates,
        )
        self._db.commit()
        self._pending_access_ns.clear()

    def _pending_job_count_locked(self, direction: str) -> int:
        return sum(1 for pending in self._jobs.values() if pending.direction == direction)

    def _evict_for(self, required: int, protected: set[str]) -> tuple[bool, float]:
        started_ns = time.perf_counter_ns()
        with self._lock:
            shortage = (
                self._used_bytes()
                + self._reserved_bytes
                + required
                - self._capacity_bytes
            )
            if shortage <= 0:
                self._reserved_bytes += required
                return True, (time.perf_counter_ns() - started_ns) / 1_000.0

            exclusions = protected | self._active_keys
            rows = self._db.execute(
                "SELECT key, relpath, file_size, last_access_ns FROM blocks"
            ).fetchall()
            rows.sort(
                key=lambda row: self._pending_access_ns.get(row[0], int(row[3]))
            )
            victims: list[tuple[str, str, int]] = []
            reclaimed = 0
            for key, relpath, file_size, _last_access_ns in rows:
                if key in exclusions:
                    continue
                victims.append((key, relpath, int(file_size)))
                reclaimed += int(file_size)
                if reclaimed >= shortage:
                    break
            if reclaimed < shortage:
                return False, (time.perf_counter_ns() - started_ns) / 1_000.0

            synced_dirs: set[Path] = set()
            for key, relpath, _file_size in victims:
                victim_path = self._absolute_path(relpath)
                victim_path.unlink(missing_ok=True)
                synced_dirs.add(victim_path.parent)
                self._pending_access_ns.pop(key, None)
            if self._strict_durability:
                for directory in synced_dirs:
                    self._fsync_dir(directory)
            self._db.executemany(
                "DELETE FROM blocks WHERE key = ?",
                ((key,) for key, _relpath, _file_size in victims),
            )
            self._db.commit()
            for key, _relpath, file_size in victims:
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent_by_id(key)
                self._metrics.record(
                    "ssd_evict_complete",
                    success=True,
                    key_id=key,
                    blocks=1,
                    bytes=int(file_size),
                )
            self._reserved_bytes += required
            return True, (time.perf_counter_ns() - started_ns) / 1_000.0

    def _lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext | None,
        *,
        apply_policy: bool,
    ) -> bool | None:
        key_text = _key_text(key)
        with self._lock:
            row = self._db.execute(
                "SELECT relpath, file_size FROM blocks WHERE key = ?", (key_text,)
            ).fetchone()
            if row is None:
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent(key)
                return False
            path = self._absolute_path(row[0])
            if not path.is_file() or path.stat().st_size != int(row[1]):
                self._db.execute("DELETE FROM blocks WHERE key = ?", (key_text,))
                self._db.commit()
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent(key)
                return False
            if self._coordinator is not None:
                self._coordinator.observe_ssd_resident(key)
                self._coordinator.update_ssd_stats(self.stats())
                if apply_policy:
                    decision = self._coordinator.decide_load(
                        key,
                        saved_tokens=self._coordinator.block_tokens,
                        req_id=(
                            req_context.req_id if req_context is not None else None
                        ),
                    )
                    if not decision.admit:
                        return False
            self._record_access_locked(key_text, time.time_ns())
            return True

    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext | None = None,
    ) -> bool | None:
        return self._lookup(key, req_context, apply_policy=True)

    def lookup_for_plan(
        self,
        key: OffloadKey,
        req_context: ReqContext | None = None,
    ) -> bool | None:
        """Check physical residency; request-level admission happens in manager."""
        return self._lookup(key, req_context, apply_policy=False)

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @staticmethod
    def _job_origin(job_metadata: JobMetadata, direction: str) -> str:
        if direction == "load":
            return "promotion_load" if job_metadata.is_promotion else "secondary_load"
        if job_metadata.req_context.req_id == "__saver_deferred_backing__":
            return "deferred_backing"
        return "foreground_store"

    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        now = time.time_ns()
        with self._lock:
            for key in keys:
                self._record_access_locked(_key_text(key), now)

    def submit_store(self, job_metadata: JobMetadata) -> None:
        origin = self._job_origin(job_metadata, "store")
        keys = list(job_metadata.keys)
        selected_indexes = [
            index
            for index, key in enumerate(keys)
            if self._coordinator is None or self._coordinator.should_persist(key)
        ]
        selected_index_set = set(selected_indexes)
        selected_keys = [keys[index] for index in selected_indexes]
        skipped_keys = [
            key for index, key in enumerate(keys) if index not in selected_index_set
        ]
        filtered_job = JobMetadata(
            job_id=job_metadata.job_id,
            keys=selected_keys,
            block_ids=np.asarray(job_metadata.block_ids)[selected_indexes],
            is_promotion=job_metadata.is_promotion,
            req_context=job_metadata.req_context,
        )
        key_map = {_key_text(key): key for key in keys}
        key_texts = {_key_text(key) for key in selected_keys}
        skipped_key_texts = tuple(_key_text(key) for key in skipped_keys)
        if not selected_keys:
            future: Future[_JobOutcome] = Future()
            future.set_result(
                _JobOutcome(
                    success=True,
                    attempted_blocks=len(keys),
                    policy_skipped_keys=skipped_key_texts,
                )
            )
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(),
                reservation=0,
                direction="store",
                start_ns=time.monotonic_ns(),
                origin=origin,
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())
            return
        with self._lock:
            existing = {
                row[0]
                for row in self._db.execute(
                    "SELECT key, relpath, file_size FROM blocks "
                    f"WHERE key IN ({','.join('?' for _ in key_texts)})",
                    tuple(key_texts),
                )
                if self._absolute_path(row[1]).is_file()
                and self._absolute_path(row[1]).stat().st_size == int(row[2])
            } if key_texts else set()
            new_key_texts = key_texts - existing
            estimate = sum(
                _PREFIX.size
                + len(
                    _canonical_json(
                        self._header(
                            key,
                            "0" * (8 if self._checksum_algorithm == "crc32" else 32),
                        )
                    )
                )
                + self._block_size
                for key in selected_keys
                if _key_text(key) in new_key_texts
            )
            if not new_key_texts:
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=True,
                        attempted_blocks=len(keys),
                        skipped_existing_keys=tuple(sorted(existing)),
                        policy_skipped_keys=skipped_key_texts,
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=time.monotonic_ns(),
                    origin=origin,
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            pending_writes = self._pending_job_count_locked("store")
            byte_budget_exceeded = (
                self._reserved_bytes + estimate > self._max_pending_write_bytes
                and pending_writes > 0
            )
            if (
                pending_writes >= self._max_pending_write_jobs
                or byte_budget_exceeded
            ):
                resource_skipped = tuple(sorted(new_key_texts))
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=True,
                        attempted_blocks=len(keys),
                        failure_code="write_backpressure",
                        skipped_existing_keys=tuple(sorted(existing)),
                        policy_skipped_keys=skipped_key_texts,
                        resource_skipped_keys=resource_skipped,
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=time.monotonic_ns(),
                    origin=origin,
                )
                self._metrics.record(
                    "ssd_store_backpressure",
                    success=True,
                    origin=origin,
                    blocks=len(resource_skipped),
                    bytes=estimate,
                    reason=(
                        "pending_write_jobs"
                        if pending_writes >= self._max_pending_write_jobs
                        else "pending_write_bytes"
                    ),
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            try:
                capacity_available, evict_us = self._evict_for(estimate, key_texts)
            except Exception as exc:
                capacity_available = False
                evict_us = 0.0
                failure_code = self._failure_code(exc)
            else:
                failure_code = "" if capacity_available else "capacity_exhausted"
            if failure_code:
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(keys),
                        failure_code=failure_code,
                        skipped_existing_keys=tuple(sorted(existing)),
                        policy_skipped_keys=skipped_key_texts,
                        timings_us={"evict_us": evict_us},
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=time.monotonic_ns(),
                    origin=origin,
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            self._active_keys.update(key_texts)
            if self._coordinator is not None:
                for key in selected_keys:
                    self._coordinator.mark_ssd_pending(key)
        enqueued_ns = time.monotonic_ns()
        calls = [
            (self._store_block, (key, int(block_id), enqueued_ns))
            for key, block_id in zip(filtered_job.keys, filtered_job.block_ids)
        ]
        try:
            block_futures = self._executor.submit_batch("store", calls)
        except RuntimeError:
            block_futures = []
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=True,
                    attempted_blocks=len(keys),
                    failure_code="write_backpressure",
                    skipped_existing_keys=tuple(sorted(existing)),
                    policy_skipped_keys=skipped_key_texts,
                    resource_skipped_keys=tuple(sorted(new_key_texts)),
                    timings_us={"evict_us": evict_us},
                )
            )
        else:
            future = self._combine_futures(
                block_futures,
                lambda results: self._finalize_store_blocks(
                    results,
                    attempted_blocks=len(keys),
                    policy_skipped_keys=skipped_key_texts,
                    enqueued_ns=enqueued_ns,
                    evict_us=evict_us,
                ),
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(key_texts),
                reservation=estimate,
                direction="store",
                start_ns=time.monotonic_ns(),
                origin=origin,
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())

    def _store_block(
        self,
        key: OffloadKey,
        block_id: int,
        enqueued_ns: int,
    ) -> _StoreBlockOutcome:
        worker_started_ns = time.monotonic_ns()
        timings_us = {
            "queue_wait_us": max(
                0.0,
                (worker_started_ns - enqueued_ns) / 1_000.0,
            ),
            "snapshot_copy_us": 0.0,
            "encode_checksum_us": 0.0,
            "write_us": 0.0,
            "data_sync_us": 0.0,
            "rename_dir_sync_us": 0.0,
        }
        key_text = _key_text(key)
        tmp: Path | None = None
        payload: memoryview | None = None
        try:
            with self._lock:
                existing = self._db.execute(
                    "SELECT relpath FROM blocks WHERE key = ?", (key_text,)
                ).fetchone()
            if existing is not None and self._absolute_path(existing[0]).is_file():
                return _StoreBlockOutcome(
                    key_text=key_text,
                    skipped_existing=True,
                    timings_us=timings_us,
                )
            offset = block_id * self._block_size
            payload = self._primary_bytes[offset : offset + self._block_size]
            encode_started = time.perf_counter_ns()
            checksum = self._checksum(payload)
            header = _canonical_json(self._header(key, checksum))
            if len(header) > _MAX_HEADER_BYTES:
                raise ValueError("SSD block header is unexpectedly large")
            prefix = _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(header))
            timings_us["encode_checksum_us"] = (
                time.perf_counter_ns() - encode_started
            ) / 1_000.0
            relative = self._relative_path(key)
            final = self._absolute_path(relative)
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp = final.with_suffix(
                final.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}"
            )
            self._fault_injector.trigger("enospc_before_write")
            write_us, sync_us = self._writev_all(
                tmp,
                (prefix, header, payload),
                sync_data=self._strict_durability,
            )
            timings_us["write_us"] = write_us
            timings_us["data_sync_us"] = sync_us
            rename_started = time.perf_counter_ns()
            os.replace(tmp, final)
            timings_us["rename_dir_sync_us"] = (
                time.perf_counter_ns() - rename_started
            ) / 1_000.0
            self._fault_injector.trigger("error_after_publish")
            file_size = len(prefix) + len(header) + self._block_size
            return _StoreBlockOutcome(
                key_text=key_text,
                row=(
                    key_text,
                    str(relative),
                    file_size,
                    self._block_size,
                    checksum,
                    time.time_ns(),
                ),
                payload_bytes=self._block_size,
                directory=final.parent,
                timings_us=timings_us,
            )
        except Exception as exc:
            try:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return _StoreBlockOutcome(
                key_text=key_text,
                failure_code=self._failure_code(exc),
                timings_us=timings_us,
            )
        finally:
            if payload is not None:
                payload.release()

    def _finalize_store_blocks(
        self,
        results: list[Any],
        *,
        attempted_blocks: int,
        policy_skipped_keys: tuple[str, ...],
        enqueued_ns: int,
        evict_us: float,
    ) -> _JobOutcome:
        timings_us = {
            "queue_wait_us": 0.0,
            "snapshot_copy_us": 0.0,
            "encode_checksum_us": 0.0,
            "write_us": 0.0,
            "data_sync_us": 0.0,
            "rename_dir_sync_us": 0.0,
            "index_commit_us": 0.0,
            "evict_us": float(evict_us),
        }
        outcomes: list[_StoreBlockOutcome] = []
        for result in results:
            if isinstance(result, _StoreBlockOutcome):
                outcomes.append(result)
            else:
                outcomes.append(
                    _StoreBlockOutcome(
                        key_text="",
                        failure_code=self._failure_code(
                            result
                            if isinstance(result, BaseException)
                            else RuntimeError("missing SSD store result")
                        ),
                    )
                )
        for outcome in outcomes:
            for field, value in outcome.timings_us.items():
                if field == "queue_wait_us":
                    timings_us[field] = max(timings_us[field], value)
                else:
                    timings_us[field] += value
        prepared = [outcome for outcome in outcomes if outcome.row is not None]
        rows = [outcome.row for outcome in prepared if outcome.row is not None]
        success = not any(outcome.failure_code for outcome in outcomes)
        failure = next((outcome for outcome in outcomes if outcome.failure_code), None)
        if rows:
            try:
                sync_started = time.perf_counter_ns()
                if self._strict_durability:
                    for directory in {
                        outcome.directory
                        for outcome in prepared
                        if outcome.directory is not None
                    }:
                        self._fsync_dir(directory)
                timings_us["rename_dir_sync_us"] += (
                    time.perf_counter_ns() - sync_started
                ) / 1_000.0
                commit_started = time.perf_counter_ns()
                with self._lock:
                    self._db.executemany(
                        "INSERT OR REPLACE INTO blocks VALUES (?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                    self._db.commit()
                timings_us["index_commit_us"] = (
                    time.perf_counter_ns() - commit_started
                ) / 1_000.0
            except Exception as exc:
                success = False
                failure = _StoreBlockOutcome(
                    key_text=prepared[0].key_text,
                    failure_code=self._failure_code(exc),
                )
                prepared.clear()

        completed_keys = [outcome.key_text for outcome in prepared]
        completed_bytes = sum(outcome.payload_bytes for outcome in prepared)
        for outcome in prepared:
            self._metrics.record(
                "ssd_store_published",
                success=True,
                key_id=outcome.key_text,
                blocks=1,
                bytes=outcome.payload_bytes,
            )
        timings_us["total_worker_us"] = (
            time.monotonic_ns() - enqueued_ns
        ) / 1_000.0
        return _JobOutcome(
            success=success,
            attempted_blocks=attempted_blocks,
            completed_blocks=len(completed_keys),
            completed_bytes=completed_bytes,
            failure_code=failure.failure_code if failure is not None else "",
            failed_key=failure.key_text if failure is not None else "",
            completed_keys=tuple(completed_keys),
            skipped_existing_keys=tuple(
                outcome.key_text for outcome in outcomes if outcome.skipped_existing
            ),
            policy_skipped_keys=policy_skipped_keys,
            timings_us=timings_us,
        )

    def submit_load(self, job_metadata: JobMetadata) -> None:
        origin = self._job_origin(job_metadata, "load")
        key_map = {_key_text(key): key for key in job_metadata.keys}
        key_texts = set(key_map)
        index_started_ns = time.perf_counter_ns()
        with self._lock:
            if self._pending_job_count_locked("load") >= self._max_pending_read_jobs:
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(job_metadata.keys),
                        failure_code="queue_full",
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="load",
                    start_ns=time.monotonic_ns(),
                    origin=origin,
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            rows = {
                row[0]: row[1]
                for row in self._db.execute(
                    "SELECT key, relpath FROM blocks "
                    f"WHERE key IN ({','.join('?' for _ in key_texts)})",
                    tuple(key_texts),
                )
            } if key_texts else {}
            missing = key_texts - rows.keys()
            if missing:
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(job_metadata.keys),
                        failure_code="index_miss",
                        failed_key=sorted(missing)[0],
                        timings_us={
                            "index_lookup_us": (
                                time.perf_counter_ns() - index_started_ns
                            )
                            / 1_000.0
                        },
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="load",
                    start_ns=time.monotonic_ns(),
                    origin=origin,
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            self._active_keys.update(key_texts)
        enqueued_ns = time.monotonic_ns()
        index_lookup_us = (time.perf_counter_ns() - index_started_ns) / 1_000.0
        # A promotion is visible only as a complete logical prefix. Read into
        # one job-scoped staging area in every durability mode, then commit to
        # the primary slots only after every block passes validation.
        staging = bytearray(len(job_metadata.keys) * self._block_size)
        calls = []
        for index, (key, block_id) in enumerate(
            zip(job_metadata.keys, job_metadata.block_ids)
        ):
            key_text = _key_text(key)
            calls.append(
                (
                    self._load_block,
                    (
                        key,
                        int(block_id),
                        self._absolute_path(rows[key_text]),
                        enqueued_ns,
                        staging,
                        index,
                    ),
                )
            )
        try:
            block_futures = self._executor.submit_batch("load", calls)
        except RuntimeError:
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=False,
                    attempted_blocks=len(job_metadata.keys),
                    failure_code="queue_full",
                    timings_us={"index_lookup_us": index_lookup_us},
                )
            )
        else:
            future = self._combine_futures(
                block_futures,
                lambda results: self._finalize_load_blocks(
                    results,
                    job=job_metadata,
                    staging=staging,
                    enqueued_ns=enqueued_ns,
                    index_lookup_us=index_lookup_us,
                ),
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(key_texts),
                reservation=0,
                direction="load",
                start_ns=time.monotonic_ns(),
                origin=origin,
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())

    def _load_block(
        self,
        key: OffloadKey,
        block_id: int,
        path: Path,
        enqueued_ns: int,
        staging: bytearray,
        staging_index: int,
    ) -> _LoadBlockOutcome:
        worker_started_ns = time.monotonic_ns()
        timings_us = {
            "queue_wait_us": max(
                0.0,
                (worker_started_ns - enqueued_ns) / 1_000.0,
            ),
            "read_us": 0.0,
            "decode_checksum_us": 0.0,
        }
        key_text = _key_text(key)
        del block_id
        target = memoryview(staging)[
            staging_index * self._block_size : (staging_index + 1)
            * self._block_size
        ]
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                decode_started = time.perf_counter_ns()
                header, payload_offset = self._read_header(
                    fd, expected_key=key_text
                )
                timings_us["decode_checksum_us"] += (
                    time.perf_counter_ns() - decode_started
                ) / 1_000.0
                read_started = time.perf_counter_ns()
                self._pread_exact(fd, target, payload_offset)
                timings_us["read_us"] = (
                    time.perf_counter_ns() - read_started
                ) / 1_000.0
            finally:
                os.close(fd)
            checksum_started = time.perf_counter_ns()
            checksum = self._checksum(target)
            if checksum != header.get("checksum"):
                raise ValueError("SSD block checksum mismatch")
            timings_us["decode_checksum_us"] += (
                time.perf_counter_ns() - checksum_started
            ) / 1_000.0
            return _LoadBlockOutcome(
                key_text=key_text,
                success=True,
                timings_us=timings_us,
            )
        except Exception as exc:
            failure_code = self._failure_code(exc)
            with self._lock:
                self._db.execute("DELETE FROM blocks WHERE key = ?", (key_text,))
                self._db.commit()
                self._quarantine(path)
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent(key)
            self._metrics.record(
                "ssd_load_rejected",
                success=False,
                key_id=key_text,
                failure_code=failure_code,
                quarantined=True,
            )
            return _LoadBlockOutcome(
                key_text=key_text,
                success=False,
                failure_code=failure_code,
                quarantined=True,
                timings_us=timings_us,
            )
        finally:
            target.release()

    def _finalize_load_blocks(
        self,
        results: list[Any],
        *,
        job: JobMetadata,
        staging: bytearray,
        enqueued_ns: int,
        index_lookup_us: float,
    ) -> _JobOutcome:
        timings_us = {
            "queue_wait_us": 0.0,
            "index_lookup_us": index_lookup_us,
            "read_us": 0.0,
            "decode_checksum_us": 0.0,
            "cpu_commit_us": 0.0,
        }
        outcomes: list[_LoadBlockOutcome] = []
        for result in results:
            if isinstance(result, _LoadBlockOutcome):
                outcomes.append(result)
            else:
                outcomes.append(
                    _LoadBlockOutcome(
                        key_text="",
                        success=False,
                        failure_code=self._failure_code(
                            result
                            if isinstance(result, BaseException)
                            else RuntimeError("missing SSD load result")
                        ),
                    )
                )
        for outcome in outcomes:
            for field, value in outcome.timings_us.items():
                if field == "queue_wait_us":
                    timings_us[field] = max(timings_us[field], value)
                else:
                    timings_us[field] += value
        failure = next((outcome for outcome in outcomes if not outcome.success), None)
        if failure is None:
            try:
                self._fault_injector.trigger("cancel_before_load_commit")
                commit_started = time.perf_counter_ns()
                staging_view = memoryview(staging)
                try:
                    for index, block_id in enumerate(job.block_ids):
                        source = staging_view[
                            index * self._block_size : (index + 1)
                            * self._block_size
                        ]
                        offset = int(block_id) * self._block_size
                        self._primary_bytes[
                            offset : offset + self._block_size
                        ] = source
                        source.release()
                finally:
                    staging_view.release()
                timings_us["cpu_commit_us"] = (
                    time.perf_counter_ns() - commit_started
                ) / 1_000.0
            except Exception as exc:
                failure = _LoadBlockOutcome(
                    key_text="",
                    success=False,
                    failure_code=self._failure_code(exc),
                )
        timings_us["total_worker_us"] = (
            time.monotonic_ns() - enqueued_ns
        ) / 1_000.0
        if failure is not None:
            return _JobOutcome(
                success=False,
                attempted_blocks=len(job.keys),
                failure_code=failure.failure_code,
                failed_key=failure.key_text,
                quarantined=failure.quarantined,
                timings_us=timings_us,
            )
        return _JobOutcome(
            success=True,
            attempted_blocks=len(job.keys),
            completed_blocks=len(job.keys),
            completed_bytes=len(job.keys) * self._block_size,
            completed_keys=tuple(_key_text(key) for key in job.keys),
            timings_us=timings_us,
        )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        finished: list[JobResult] = []
        with self._lock:
            for job_id, pending in list(self._jobs.items()):
                if not pending.future.done():
                    continue
                try:
                    outcome = pending.future.result()
                except Exception as exc:
                    outcome = _JobOutcome(
                        success=False,
                        attempted_blocks=len(pending.keys),
                        failure_code=self._failure_code(exc),
                    )
                self._active_keys.difference_update(pending.active_keys)
                self._reserved_bytes = max(
                    0, self._reserved_bytes - pending.reservation
                )
                del self._jobs[job_id]
                finished.append(JobResult(job_id=job_id, success=outcome.success))
                latency_s = (
                    time.monotonic_ns() - pending.start_ns
                ) / 1_000_000_000.0
                if self._coordinator is not None:
                    completed = set(outcome.completed_keys) | set(
                        outcome.skipped_existing_keys
                    )
                    skipped = set(outcome.policy_skipped_keys) | set(
                        outcome.resource_skipped_keys
                    )
                    resource_skipped = set(outcome.resource_skipped_keys)
                    for key_id, key in pending.keys.items():
                        if (
                            pending.direction == "store"
                            and key_id in resource_skipped
                        ):
                            self._coordinator.mark_ssd_skipped(
                                key,
                                reason=outcome.failure_code or "write_backpressure",
                            )
                            continue
                        if pending.direction == "store" and key_id not in skipped:
                            self._coordinator.mark_ssd_result(
                                key,
                                success=key_id in completed,
                            )
                    if pending.direction == "load":
                        self._coordinator.mark_load_result(
                            pending.keys.values(),
                            success=outcome.success,
                        )
                    if outcome.success and outcome.completed_blocks > 0:
                        self._coordinator.record_ssd_latency(
                            pending.direction,
                            latency_s * 1_000_000.0,
                            blocks=outcome.completed_blocks,
                        )
                    self._coordinator.update_ssd_stats(self.stats())
                self._metrics.record(
                    f"ssd_{pending.direction}_complete",
                    success=outcome.success,
                    attempted_blocks=outcome.attempted_blocks,
                    completed_blocks=outcome.completed_blocks,
                    blocks=outcome.completed_blocks,
                    bytes=outcome.completed_bytes,
                    completed_bytes=outcome.completed_bytes,
                    key_ids=sorted(pending.keys),
                    attempted_key_ids=sorted(pending.keys),
                    completed_key_ids=list(outcome.completed_keys),
                    skipped_existing_key_ids=list(outcome.skipped_existing_keys),
                    policy_skipped_key_ids=list(outcome.policy_skipped_keys),
                    resource_skipped_key_ids=list(outcome.resource_skipped_keys),
                    failure_code=outcome.failure_code,
                    failed_key=outcome.failed_key,
                    quarantined=outcome.quarantined,
                    latency_s=latency_s,
                    durability=self._persistence_mode,
                    origin=pending.origin,
                    **outcome.timings_us,
                )
        return finished

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            count = int(self._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0])
            pending_reads = self._pending_job_count_locked("load")
            pending_writes = self._pending_job_count_locked("store")
            queued_reads, queued_writes = self._executor.queue_sizes()
            return {
                "namespace": self._namespace_id,
                "blocks": count,
                "used_bytes": self._used_bytes(),
                "capacity_bytes": self._capacity_bytes,
                "reserved_bytes": self._reserved_bytes,
                "pending_jobs": len(self._jobs),
                "pending_read_jobs": pending_reads,
                "max_pending_read_jobs": self._max_pending_read_jobs,
                "pending_write_jobs": pending_writes,
                "pending_write_bytes": self._reserved_bytes,
                "queued_read_blocks": queued_reads,
                "queued_write_blocks": queued_writes,
                "persistence_mode": self._persistence_mode,
            }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
        list(self.get_finished_jobs())
        with self._lock:
            self._flush_accesses_locked()
            self._db.close()
        self._metrics.flush()
