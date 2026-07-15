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
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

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


@dataclass(frozen=True)
class _PendingJob:
    future: Future[_JobOutcome]
    keys: dict[str, OffloadKey]
    active_keys: frozenset[str]
    reservation: int
    direction: str
    start_ns: int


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
        n_read_threads: int = 2,
        n_write_threads: int = 1,
        max_pending_jobs: int = 64,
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
        self._max_pending_jobs = max(1, int(max_pending_jobs))
        self._coordinator = coordinator
        self._fault_injector = fault_injector or SSDFaultInjector()
        self._namespace = dict(namespace)
        self._namespace["ssd_schema"] = _SCHEMA_VERSION
        namespace_json = _canonical_json(self._namespace)
        self._namespace_id = hashlib.sha256(namespace_json).hexdigest()[:24]
        extra = getattr(offloading_spec, "extra_config", {})
        self._metrics = OffloadMetrics(
            str(extra.get("metrics_dir", Path(root_dir) / "metrics")),
            str(extra.get("metrics_run_id", "unscoped")),
            "scheduler",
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
        self._db.execute("PRAGMA synchronous=FULL")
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
        self._reserved_bytes = 0
        self._jobs: dict[int, _PendingJob] = {}
        self._reads = ThreadPoolExecutor(
            max_workers=max(1, int(n_read_threads)), thread_name_prefix="saver-ssd-read"
        )
        self._writes = ThreadPoolExecutor(
            max_workers=max(1, int(n_write_threads)), thread_name_prefix="saver-ssd-write"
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
        self._write_all(tmp, payload)
        os.replace(tmp, path)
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
            "checksum_algorithm": "blake2b-128",
            "codec_requested": "none",
            "codec_effective": "none",
        }

    @staticmethod
    def _write_all(path: Path, payload: bytes | memoryview) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            view = memoryview(payload)
            offset = 0
            while offset < len(view):
                written = os.write(fd, view[offset:])
                if written <= 0:
                    raise OSError("short SSD write")
                offset += written
            os.fdatasync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _encode_file(self, key: OffloadKey, payload: bytes) -> tuple[bytes, str]:
        checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
        header = _canonical_json(self._header(key, checksum))
        if len(header) > _MAX_HEADER_BYTES:
            raise ValueError("SSD block header is unexpectedly large")
        return _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(header)) + header + payload, checksum

    def _decode_file(self, path: Path, expected_key: str | None = None) -> tuple[dict, bytes]:
        raw = path.read_bytes()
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
        key_text = f"{header.get('block_hash')}:g{header.get('group')}"
        if expected_key is not None and key_text != expected_key:
            raise ValueError("SSD block key mismatch")
        if header.get("namespace") != self._namespace_id:
            raise ValueError("SSD block namespace mismatch")
        if int(header.get("payload_size", -1)) != self._block_size:
            raise ValueError("SSD block payload geometry mismatch")
        if len(payload) != self._block_size:
            raise ValueError("truncated SSD block payload")
        checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
        if checksum != header.get("checksum"):
            raise ValueError("SSD block checksum mismatch")
        return header, payload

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

    def _evict_for(self, required: int, protected: set[str]) -> bool:
        with self._lock:
            while self._used_bytes() + self._reserved_bytes + required > self._capacity_bytes:
                exclusions = protected | self._active_keys
                rows = self._db.execute(
                    "SELECT key, relpath, file_size FROM blocks ORDER BY last_access_ns ASC"
                ).fetchall()
                victim = next((row for row in rows if row[0] not in exclusions), None)
                if victim is None:
                    return False
                key, relpath, file_size = victim
                victim_path = self._absolute_path(relpath)
                victim_path.unlink(missing_ok=True)
                self._fsync_dir(victim_path.parent)
                self._db.execute("DELETE FROM blocks WHERE key = ?", (key,))
                self._db.commit()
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
            return True

    def lookup(self, key: OffloadKey, req_context: ReqContext | None = None) -> bool | None:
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
                decision = self._coordinator.decide_load(
                    key,
                    saved_tokens=self._coordinator.block_tokens,
                )
                if not decision.admit:
                    return False
            self._db.execute(
                "UPDATE blocks SET last_access_ns = ? WHERE key = ?",
                (time.time_ns(), key_text),
            )
            self._db.commit()
            return True

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        now = time.time_ns()
        with self._lock:
            self._db.executemany(
                "UPDATE blocks SET last_access_ns = ? WHERE key = ?",
                ((now, _key_text(key)) for key in keys),
            )
            self._db.commit()

    def submit_store(self, job_metadata: JobMetadata) -> None:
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
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())
            return
        with self._lock:
            existing = {
                row[0]
                for row in self._db.execute(
                    f"SELECT key FROM blocks WHERE key IN ({','.join('?' for _ in key_texts)})",
                    tuple(key_texts),
                )
            } if key_texts else set()
            estimate = sum(
                _PREFIX.size
                + len(_canonical_json(self._header(key, "0" * 32)))
                + self._block_size
                for key in selected_keys
                if _key_text(key) not in existing
            )
            failure_code = ""
            if len(self._jobs) >= self._max_pending_jobs:
                failure_code = "queue_full"
            elif not self._evict_for(estimate, key_texts):
                failure_code = "capacity_exhausted"
            if failure_code:
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(keys),
                        failure_code=failure_code,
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
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            self._active_keys.update(key_texts)
            if self._coordinator is not None:
                for key in selected_keys:
                    self._coordinator.mark_ssd_pending(key)
        future = self._writes.submit(
            self._store_job,
            filtered_job,
            len(keys),
            skipped_key_texts,
        )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(key_texts),
                reservation=estimate,
                direction="store",
                start_ns=time.monotonic_ns(),
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())

    def _store_job(
        self,
        job: JobMetadata,
        attempted_blocks: int | None = None,
        policy_skipped_keys: tuple[str, ...] = (),
    ) -> _JobOutcome:
        success = True
        completed_blocks = 0
        completed_bytes = 0
        failure_code = ""
        failed_key = ""
        completed_keys: list[str] = []
        skipped_existing_keys: list[str] = []
        for key, block_id in zip(job.keys, job.block_ids):
            key_text = _key_text(key)
            tmp: Path | None = None
            with self._lock:
                existing = self._db.execute(
                    "SELECT relpath FROM blocks WHERE key = ?", (key_text,)
                ).fetchone()
            if existing is not None and self._absolute_path(existing[0]).is_file():
                skipped_existing_keys.append(key_text)
                continue
            try:
                offset = int(block_id) * self._block_size
                payload = bytes(self._primary_bytes[offset : offset + self._block_size])
                encoded, checksum = self._encode_file(key, payload)
                relative = self._relative_path(key)
                final = self._absolute_path(relative)
                final.parent.mkdir(parents=True, exist_ok=True)
                tmp = final.with_suffix(
                    final.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}"
                )
                self._fault_injector.trigger("enospc_before_write")
                self._write_all(tmp, encoded)
                os.replace(tmp, final)
                self._fsync_dir(final.parent)
                self._fault_injector.trigger("error_after_publish")
                with self._lock:
                    self._db.execute(
                        "INSERT OR REPLACE INTO blocks VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            key_text,
                            str(relative),
                            len(encoded),
                            len(payload),
                            checksum,
                            time.time_ns(),
                        ),
                    )
                    self._db.commit()
                completed_blocks += 1
                completed_bytes += len(payload)
                completed_keys.append(key_text)
                self._metrics.record(
                    "ssd_store_published",
                    success=True,
                    key_id=key_text,
                    blocks=1,
                    bytes=len(payload),
                )
            except Exception as exc:
                success = False
                failure_code = failure_code or self._failure_code(exc)
                failed_key = failed_key or key_text
                try:
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return _JobOutcome(
            success=success,
            attempted_blocks=(
                len(job.keys) if attempted_blocks is None else attempted_blocks
            ),
            completed_blocks=completed_blocks,
            completed_bytes=completed_bytes,
            failure_code=failure_code,
            failed_key=failed_key,
            completed_keys=tuple(completed_keys),
            skipped_existing_keys=tuple(skipped_existing_keys),
            policy_skipped_keys=policy_skipped_keys,
        )

    def submit_load(self, job_metadata: JobMetadata) -> None:
        key_map = {_key_text(key): key for key in job_metadata.keys}
        key_texts = set(key_map)
        with self._lock:
            if len(self._jobs) >= self._max_pending_jobs:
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
                )
                if self._coordinator is not None:
                    self._coordinator.update_ssd_stats(self.stats())
                return
            self._active_keys.update(key_texts)
        future = self._reads.submit(self._load_job, job_metadata)
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(key_texts),
                reservation=0,
                direction="load",
                start_ns=time.monotonic_ns(),
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())

    def _load_job(self, job: JobMetadata) -> _JobOutcome:
        staged: list[tuple[int, bytes]] = []
        try:
            for key, block_id in zip(job.keys, job.block_ids):
                key_text = _key_text(key)
                with self._lock:
                    row = self._db.execute(
                        "SELECT relpath FROM blocks WHERE key = ?", (key_text,)
                    ).fetchone()
                if row is None:
                    return _JobOutcome(
                        success=False,
                        attempted_blocks=len(job.keys),
                        failure_code="index_miss",
                        failed_key=key_text,
                    )
                path = self._absolute_path(row[0])
                try:
                    _, payload = self._decode_file(path, expected_key=key_text)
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
                    return _JobOutcome(
                        success=False,
                        attempted_blocks=len(job.keys),
                        failure_code=failure_code,
                        failed_key=key_text,
                        quarantined=True,
                    )
                staged.append((int(block_id), payload))
            self._fault_injector.trigger("cancel_before_load_commit")
            for block_id, payload in staged:
                offset = block_id * self._block_size
                self._primary_bytes[offset : offset + self._block_size] = payload
            return _JobOutcome(
                success=True,
                attempted_blocks=len(job.keys),
                completed_blocks=len(staged),
                completed_bytes=sum(len(payload) for _, payload in staged),
                completed_keys=tuple(_key_text(key) for key in job.keys),
            )
        except Exception as exc:
            return _JobOutcome(
                success=False,
                attempted_blocks=len(job.keys),
                failure_code=self._failure_code(exc),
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
                    for key_id, key in pending.keys.items():
                        if pending.direction == "store" and key_id not in set(
                            outcome.policy_skipped_keys
                        ):
                            self._coordinator.mark_ssd_result(
                                key,
                                success=key_id in completed,
                            )
                    if pending.direction == "load":
                        self._coordinator.mark_load_result(
                            pending.keys.values(),
                            success=outcome.success,
                        )
                    self._coordinator.record_ssd_latency(
                        pending.direction,
                        latency_s * 1_000_000.0,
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
                    failure_code=outcome.failure_code,
                    failed_key=outcome.failed_key,
                    quarantined=outcome.quarantined,
                    latency_s=latency_s,
                )
        return finished

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            count = int(self._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0])
            return {
                "namespace": self._namespace_id,
                "blocks": count,
                "used_bytes": self._used_bytes(),
                "capacity_bytes": self._capacity_bytes,
                "reserved_bytes": self._reserved_bytes,
                "pending_jobs": len(self._jobs),
            }

    def shutdown(self) -> None:
        self._reads.shutdown(wait=True, cancel_futures=False)
        self._writes.shutdown(wait=True, cancel_futures=False)
        list(self.get_finished_jobs())
        with self._lock:
            self._db.commit()
            self._db.close()
