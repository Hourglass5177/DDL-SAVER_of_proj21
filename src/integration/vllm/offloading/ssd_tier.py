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
from collections import OrderedDict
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

from .codec import IdentityCodec, Payload
from .metrics import OffloadMetrics
from .io_executor import CancelDisposition, DualPriorityBlockExecutor

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

    from .policy import SAVERPolicyCoordinator


_MAGIC = b"SVRKVSSD"
_SCHEMA_VERSION = 1
_PREFIX = struct.Struct("<8sII")
_MAX_HEADER_BYTES = 64 * 1024
_RUN_SLAB_MAGIC = b"SVRSLAB1"
_RUN_SLAB_PREFIX = struct.Struct("<8sI32sIiII")
_FAULT_MODES = {
    "none",
    "enospc_before_write",
    "short_write_after_partial",
    "error_after_publish",
    "cancel_before_load_commit",
    "queue_saturation",
}


class SSDFaultInjector:
    """One-shot phase fault used only by explicit correctness gates."""

    _QUEUE_SATURATION_TIMEOUT_S = 2.0

    def __init__(
        self,
        mode: str = "none",
        *,
        queue_saturation_timeout_s: float = _QUEUE_SATURATION_TIMEOUT_S,
    ) -> None:
        normalized = str(mode).lower()
        if normalized not in _FAULT_MODES:
            raise ValueError(f"unknown SSD fault mode: {mode}")
        if queue_saturation_timeout_s <= 0:
            raise ValueError("queue saturation timeout must be positive")
        self.mode = normalized
        self._fired = False
        self._lock = threading.Lock()
        # Queue saturation is deliberately an in-process, runner-configured
        # diagnostic aid.  It never monkeypatches process-global I/O and has a
        # hard timeout so a failed test cannot strand an SSD worker.
        self._queue_saturation_timeout_s = float(queue_saturation_timeout_s)
        self._queue_barrier_entered = threading.Event()
        self._queue_barrier_released = threading.Event()
        self._queue_barrier_claimed = False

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

    @property
    def queue_saturation_enabled(self) -> bool:
        return self.mode == "queue_saturation"

    def before_store_write(self) -> None:
        """Run an optional store-write diagnostic without changing normal I/O."""
        if self.queue_saturation_enabled:
            self.hold_first_store_write()

    def consume_partial_write(self) -> bool:
        """Claim the one store that must fail after writing a positive prefix."""
        with self._lock:
            if self._fired or self.mode != "short_write_after_partial":
                return False
            self._fired = True
            return True

    def hold_first_store_write(self) -> None:
        """Hold one store worker until backpressure or a bounded timeout.

        The second store submission observes the intentionally occupied
        pending-job slot and calls :meth:`release_queue_saturation`.  The
        executor's global load priority lets queued reads use any worker not
        already executing a store; running writes are not preempted.
        """
        with self._lock:
            if not self.queue_saturation_enabled or self._queue_barrier_claimed:
                return
            self._queue_barrier_claimed = True
        self._queue_barrier_entered.set()
        self._queue_barrier_released.wait(self._queue_saturation_timeout_s)
        # Make timeout terminal as well: no later submit can leave a stale
        # blocked diagnostic barrier behind.
        self._queue_barrier_released.set()

    def release_queue_saturation(self) -> None:
        if self.queue_saturation_enabled:
            self._queue_barrier_released.set()

    def wait_for_queue_saturation(self, timeout_s: float) -> bool:
        """Testing-only observation point; never used on normal data paths."""
        return self._queue_barrier_entered.wait(timeout_s)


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
    skipped_pending_keys: tuple[str, ...] = ()
    policy_skipped_keys: tuple[str, ...] = ()
    resource_skipped_keys: tuple[str, ...] = ()
    timings_us: dict[str, float] = field(default_factory=dict)
    # These timestamps are monotonic and only describe the SSD worker's
    # all-or-nothing load stages.  Missing phases are represented as None at
    # emission time, never as a fabricated zero timestamp.
    stage_timestamps_ns: dict[str, int | None] | None = None


@dataclass(frozen=True)
class _PendingJob:
    future: Future[_JobOutcome]
    keys: dict[str, OffloadKey]
    active_keys: frozenset[str]
    reservation: int
    direction: str
    start_ns: int
    read_reservation: int = 0
    # Deliberately excludes HTTP request identity: SSD completion is
    # asynchronous, and the scheduler cannot safely attribute it to a request.
    origin: str = "unknown"
    cancel_event: threading.Event | None = None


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


@dataclass(frozen=True)
class _RunStoreStripeOutcome:
    success: bool
    entries: tuple[tuple[str, "_CatalogEntry"], ...] = ()
    failure_code: str = ""
    timings_us: dict[str, float] = field(default_factory=dict)


@dataclass
class _CatalogEntry:
    relpath: str
    file_size: int
    payload_size: int
    checksum: str
    last_access_ns: int
    slot_index: int | None = None
    # Process-local publication identity.  It is intentionally not persisted:
    # restart reload itself is a new publication boundary.
    generation: int = 0


@dataclass(frozen=True)
class _DiagnosticReceiptEntry:
    key_id: str
    generation: int
    relpath: str
    file_size: int
    checksum: str
    slot_index: int | None


@dataclass(frozen=True)
class DiagnosticResidentReceipt:
    schema: str
    receipt_id: str
    request_id: str
    probe_nonce: str
    pair_nonce: str
    pair_index: int
    created_ns: int
    entries: tuple[_DiagnosticReceiptEntry, ...]
    generation_digest: str


@dataclass(frozen=True)
class DiagnosticLoadSubmission:
    receipt_id: str
    generation_digest: str
    lease_transferred: bool
    executor_enqueued: bool
    failure_code: str = ""


@dataclass(frozen=True)
class _DiagnosticSubmitStatus:
    lease_transferred: bool
    executor_enqueued: bool
    failure_code: str = ""


class DiagnosticReceiptError(RuntimeError):
    """Raised when an SSD residency receipt cannot be consumed atomically."""


class _PreadvShortReadError(ValueError):
    """Records which vectored target encountered EOF during a slab read."""

    def __init__(self, target_index: int) -> None:
        super().__init__("truncated SSD block payload")
        self.target_index = target_index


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
        extra = getattr(offloading_spec, "extra_config", {})
        self._fault_injector = fault_injector or SSDFaultInjector()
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
        if self._fault_injector.queue_saturation_enabled:
            # The diagnostic barrier occupies exactly one store job.  Keeping
            # this limit in the tier, rather than changing global executor
            # behavior, makes the following store deterministically fail-open.
            self._max_pending_write_jobs = 1
        requested_pending_write_bytes = max_pending_write_bytes
        self._max_pending_read_bytes = max(
            self._block_size,
            int(
                extra.get(
                    "ssd_max_pending_read_bytes",
                    max(self._block_size, len(self._primary_bytes)),
                )
            ),
        )
        self._io_stripe_bytes = max(
            self._block_size,
            int(extra.get("ssd_io_stripe_bytes", 8 * 1024 * 1024)),
        )
        self._persistence_mode = str(persistence_mode).lower()
        if self._persistence_mode not in {"run", "restart"}:
            raise ValueError("SSD persistence_mode must be run or restart")
        self._strict_durability = self._persistence_mode == "restart"
        self._run_slab_enabled = not self._strict_durability
        self._codec = IdentityCodec()
        if self._run_slab_enabled and not (
            self._codec.fixed_size and isinstance(self._codec, IdentityCodec)
        ):
            raise ValueError("SSD run slab only supports fixed-size identity codec")
        self._checksum_algorithm = (
            "blake2b-128" if self._strict_durability else "crc32"
        )
        self._coordinator = coordinator
        legacy_namespace = dict(namespace)
        supplied_codec = legacy_namespace.pop("ssd_codec", None)
        if supplied_codec not in (None, self._codec.namespace_identity):
            raise ValueError("SSD namespace codec identity conflicts with runtime")
        legacy_namespace["ssd_schema"] = _SCHEMA_VERSION
        legacy_namespace["ssd_checksum_algorithm"] = self._checksum_algorithm
        codec_namespace = dict(legacy_namespace)
        codec_namespace["ssd_codec"] = self._codec.namespace_identity
        legacy_namespace_json = _canonical_json(legacy_namespace)
        codec_namespace_json = _canonical_json(codec_namespace)
        self._legacy_namespace_id = hashlib.sha256(legacy_namespace_json).hexdigest()[:24]
        codec_namespace_id = hashlib.sha256(codec_namespace_json).hexdigest()[:24]
        root_base = Path(root_dir).expanduser().resolve()
        # A namespace schema change intentionally invalidates recomputable old
        # cache roots.  The decoder understands an identity-v0 header for an
        # explicit migration tool, but the live tier never mixes new v1
        # publications into a namespace that lacks codec identity.
        self._namespace = codec_namespace
        namespace_json = codec_namespace_json
        self._namespace_id = codec_namespace_id
        if self._run_slab_enabled:
            record_bytes = _RUN_SLAB_PREFIX.size + self._block_size
        else:
            probe_key = b"\0" * 16 + (0).to_bytes(4, "big")
            record_bytes = (
                _PREFIX.size
                + len(_canonical_json(self._header(probe_key, "0" * 32)))
                + self._block_size
            )
        self._capacity_blocks = self._capacity_bytes // record_bytes
        # Account in physical queued bytes, including durable headers. The
        # default permits one primary-pool working set; explicit configuration
        # remains a hard limit and can intentionally reject a larger batch.
        default_pending_bytes = record_bytes * len(primary_kv_view)
        self._max_pending_write_bytes = max(
            self._block_size,
            int(
                requested_pending_write_bytes
                if requested_pending_write_bytes is not None
                else default_pending_bytes
            ),
        )
        self._metrics = OffloadMetrics(
            str(extra.get("metrics_dir", Path(root_dir) / "metrics")),
            str(extra.get("metrics_run_id", "unscoped")),
            "scheduler",
            mode=str(extra.get("metrics_mode", "diagnostic")),
        )
        self._promotion_execution_funnel_enabled = (
            self._metrics.mode == "diagnostic"
        )

        self._root = root_base / self._namespace_id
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
        self._active_key_refs: dict[str, int] = {}
        self._next_catalog_generation = 0
        self._next_diagnostic_receipt_id = 0
        self._diagnostic_receipts: dict[str, DiagnosticResidentReceipt] = {}
        self._diagnostic_receipt_by_request: dict[str, str] = {}
        self._pending_access_ns: dict[str, int] = {}
        self._catalog: OrderedDict[str, _CatalogEntry] = OrderedDict()
        self._used_bytes_cached = 0
        self._run_slot_size = _RUN_SLAB_PREFIX.size + self._block_size
        self._run_slot_count = self._capacity_bytes // self._run_slot_size
        self._run_slab_fd: int | None = None
        self._run_free_slots: list[int] = []
        self._retired_run_slots: dict[str, int] = {}
        self._reserved_bytes = 0
        self._pending_read_bytes = 0
        self._jobs: dict[int, _PendingJob] = {}
        self._completion_poll_calls = 0
        self._completion_poll_jobs_examined = 0
        self._completion_poll_completed_jobs = 0
        self._completion_poll_cpu_ns = 0
        self._completion_poll_summary_emitted = False
        # Completion-poll telemetry must survive an external server teardown.
        # Keep a tier-local source/sequence so the aggregate consumer can use
        # a pre-shutdown cumulative snapshot without summing it with the final
        # shutdown summary.  This is diagnostic-only state: summary/off retain
        # the existing no-poll-timing/no-event path.
        self._completion_poll_source_id = (
            f"ssd-tier-p{os.getpid()}-{id(self):x}"
            if self._promotion_execution_funnel_enabled
            else None
        )
        self._completion_poll_snapshot_seq = 0
        self._completion_poll_last_snapshot_ns: int | None = None
        self._completion_poll_emit_lock = threading.Lock()
        self._completion_poll_observation_started_ns = (
            time.monotonic_ns()
            if self._promotion_execution_funnel_enabled
            else None
        )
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
        if self._run_slab_enabled:
            if self._run_slot_count < 1:
                raise ValueError("SSD run slab cannot hold one complete block")
            slab_path = self._root / "run-slab.bin"
            self._run_slab_fd = os.open(
                slab_path,
                os.O_CREAT | os.O_RDWR | os.O_TRUNC,
                0o600,
            )
            os.ftruncate(
                self._run_slab_fd,
                self._run_slot_count * self._run_slot_size,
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

    def _header(
        self,
        key: OffloadKey,
        checksum: str,
        *,
        encoded_size: int | None = None,
    ) -> dict[str, object]:
        digest, group = _key_parts(key)
        physical_size = self._block_size if encoded_size is None else int(encoded_size)
        header: dict[str, object] = {
            "schema": _SCHEMA_VERSION,
            "namespace": self._namespace_id,
            "block_hash": digest,
            "group": group,
            "payload_size": self._block_size,
            "checksum": checksum,
            "checksum_algorithm": self._checksum_algorithm,
        }
        header.update(self._codec.header_fields(encoded_size=physical_size))
        return header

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
    def _preadv_exact(fd: int, targets: list[memoryview], offset: int) -> None:
        """Fill contiguous targets, retaining the target index on EOF.

        The normal run-slab path supplies alternating header and payload views
        for physically contiguous slots, so one ``preadv`` fills the whole
        run.  Short reads are retried from the exact remaining iovec; EOF
        remains a corruption failure rather than publishing a partial block.
        """
        if not targets:
            return
        if not hasattr(os, "preadv"):
            completed = 0
            for index, target in enumerate(targets):
                try:
                    SAVERSSDSecondaryTier._pread_exact(
                        fd, target, offset + completed
                    )
                except ValueError as exc:
                    if "truncated" in str(exc).lower():
                        raise _PreadvShortReadError(index) from exc
                    raise
                completed += len(target)
            return

        completed = 0
        target_index = 0
        target_offset = 0
        while target_index < len(targets):
            first = targets[target_index][target_offset:]
            try:
                current = [first, *targets[target_index + 1 :]]
                read = os.preadv(fd, current, offset + completed)
            finally:
                first.release()
            if read <= 0:
                raise _PreadvShortReadError(target_index)
            completed += read
            while target_index < len(targets):
                remaining = len(targets[target_index]) - target_offset
                if read < remaining:
                    target_offset += read
                    break
                read -= remaining
                target_index += 1
                target_offset = 0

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

    def _encode_file(self, key: OffloadKey, payload: Payload) -> tuple[bytes, str]:
        encoded = self._codec.encode(payload)
        checksum = self._checksum(encoded)
        header = _canonical_json(
            self._header(key, checksum, encoded_size=len(encoded))
        )
        if len(header) > _MAX_HEADER_BYTES:
            raise ValueError("SSD block header is unexpectedly large")
        # This helper is only used by tests/capacity probes.  The store path
        # below retains the original memoryview and writes it with writev.
        return (
            _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(header))
            + header
            + bytes(encoded),
            checksum,
        )

    def _validate_header(
        self, header: dict[str, object], *, expected_key: str | None
    ) -> int:
        key_text = f"{header.get('block_hash')}:g{header.get('group')}"
        if expected_key is not None and key_text != expected_key:
            raise ValueError("SSD block key mismatch")
        if header.get("namespace") != self._namespace_id:
            raise ValueError("SSD block namespace mismatch")
        payload_size = header.get("payload_size")
        if (
            isinstance(payload_size, bool)
            or not isinstance(payload_size, int)
            or payload_size != self._block_size
        ):
            raise ValueError("SSD block payload geometry mismatch")
        if header.get("checksum_algorithm") != self._checksum_algorithm:
            raise ValueError("unsupported SSD checksum algorithm")
        return self._codec.validate_header(header, logical_size=self._block_size)

    def _checksum(self, payload: bytes | bytearray | memoryview) -> str:
        if self._checksum_algorithm == "crc32":
            return f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}"
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _read_header(
        self, fd: int, *, expected_key: str | None
    ) -> tuple[dict[str, object], int, int]:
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
        encoded_size = self._validate_header(header, expected_key=expected_key)
        return header, _PREFIX.size + header_len, encoded_size

    def _decode_bytes(
        self, raw: bytes, expected_key: str | None = None
    ) -> tuple[dict, Payload]:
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
        encoded = raw[payload_offset:]
        encoded_size = self._validate_header(header, expected_key=expected_key)
        if len(encoded) != encoded_size:
            raise ValueError("truncated SSD block payload")
        checksum = self._checksum(encoded)
        if checksum != header.get("checksum"):
            raise ValueError("SSD block checksum mismatch")
        payload = self._codec.decode(encoded, logical_size=self._block_size)
        return header, payload

    def _decode_file(
        self, path: Path, expected_key: str | None = None
    ) -> tuple[dict, Payload]:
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
            ("codec", "codec_mismatch"),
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
            if self._run_slab_enabled:
                self._db.execute("DELETE FROM blocks")
                self._db.commit()
                for path in self._blocks_dir.rglob("*.saver"):
                    path.unlink(missing_ok=True)
                self._catalog.clear()
                self._used_bytes_cached = 0
                self._retired_run_slots.clear()
                self._run_free_slots = list(range(self._run_slot_count - 1, -1, -1))
                return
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
            self._reload_catalog_locked()

    def _reload_catalog_locked(self) -> None:
        rows = self._db.execute(
            "SELECT key, relpath, file_size, payload_size, checksum, "
            "last_access_ns FROM blocks ORDER BY last_access_ns"
        )
        catalog: OrderedDict[str, _CatalogEntry] = OrderedDict()
        for key, relpath, file_size, payload_size, checksum, last_access_ns in rows:
            catalog[str(key)] = _CatalogEntry(
                relpath=str(relpath),
                file_size=int(file_size),
                payload_size=int(payload_size),
                checksum=str(checksum),
                last_access_ns=int(last_access_ns),
                generation=self._new_catalog_generation_locked(),
            )
        self._catalog = catalog
        self._used_bytes_cached = sum(
            entry.file_size for entry in self._catalog.values()
        )

    def _publish_catalog_rows_locked(
        self,
        rows: Iterable[tuple[str, str, int, int, str, int]],
    ) -> None:
        for key, relpath, file_size, payload_size, checksum, last_access_ns in rows:
            previous = self._catalog.get(key)
            if previous is not None:
                self._used_bytes_cached -= previous.file_size
                self._catalog.pop(key, None)
            entry = _CatalogEntry(
                relpath=str(relpath),
                file_size=int(file_size),
                payload_size=int(payload_size),
                checksum=str(checksum),
                last_access_ns=int(last_access_ns),
                generation=self._new_catalog_generation_locked(),
            )
            self._catalog[key] = entry
            self._used_bytes_cached += entry.file_size

    def _new_catalog_generation_locked(self) -> int:
        self._next_catalog_generation += 1
        return self._next_catalog_generation

    def _remove_catalog_key_locked(self, key_text: str) -> _CatalogEntry | None:
        entry = self._catalog.pop(key_text, None)
        if entry is not None:
            self._used_bytes_cached = max(
                0, self._used_bytes_cached - entry.file_size
            )
            if (
                entry.slot_index is not None
            ):
                if self._active_key_refs.get(key_text, 0) > 0:
                    self._retired_run_slots[key_text] = entry.slot_index
                elif entry.slot_index not in self._run_free_slots:
                    self._run_free_slots.append(entry.slot_index)
        self._pending_access_ns.pop(key_text, None)
        return entry

    def _used_bytes(self) -> int:
        return self._used_bytes_cached

    def _record_access_locked(self, key_text: str, timestamp_ns: int) -> None:
        entry = self._catalog.get(key_text)
        if entry is None:
            return
        entry.last_access_ns = max(entry.last_access_ns, int(timestamp_ns))
        self._catalog.move_to_end(key_text)
        self._pending_access_ns[key_text] = max(
            int(timestamp_ns), self._pending_access_ns.get(key_text, 0)
        )

    def _flush_accesses_locked(self) -> None:
        if not self._pending_access_ns:
            return
        updates = tuple(
            (timestamp_ns, key_text)
            for key_text, timestamp_ns in self._pending_access_ns.items()
            if key_text in self._catalog
        )
        if updates:
            self._db.executemany(
                "UPDATE blocks SET last_access_ns = ? WHERE key = ?",
                updates,
            )
            self._db.commit()
        self._pending_access_ns.clear()

    def _pending_job_count_locked(self, direction: str) -> int:
        return sum(1 for pending in self._jobs.values() if pending.direction == direction)

    def _hold_active_keys_locked(self, keys: Iterable[str]) -> None:
        for key in keys:
            self._active_key_refs[key] = self._active_key_refs.get(key, 0) + 1
            self._active_keys.add(key)

    def _release_active_keys_locked(self, keys: Iterable[str]) -> None:
        for key in keys:
            remaining = self._active_key_refs.get(key, 0) - 1
            if remaining > 0:
                self._active_key_refs[key] = remaining
                continue
            self._active_key_refs.pop(key, None)
            self._active_keys.discard(key)
            retired_slot = self._retired_run_slots.pop(key, None)
            if (
                retired_slot is not None
                and retired_slot not in self._run_free_slots
            ):
                self._run_free_slots.append(retired_slot)

    def acquire_diagnostic_resident_receipt(
        self,
        keys: Iterable[OffloadKey],
        *,
        request_id: str,
        probe_nonce: str,
        pair_nonce: str,
        pair_index: int,
    ) -> DiagnosticResidentReceipt:
        """Atomically attest current catalog generations and acquire their lease."""
        key_list = list(keys)
        key_ids = tuple(_key_text(key) for key in key_list)
        if (
            not key_ids
            or len(set(key_ids)) != len(key_ids)
            or not request_id
            or not probe_nonce
            or not pair_nonce
            or isinstance(pair_index, bool)
            or not isinstance(pair_index, int)
        ):
            raise DiagnosticReceiptError("invalid diagnostic receipt request")
        with self._lock:
            if request_id in self._diagnostic_receipt_by_request:
                raise DiagnosticReceiptError(
                    "request already owns a diagnostic receipt"
                )
            if len(self._diagnostic_receipts) >= self._max_pending_read_jobs:
                raise DiagnosticReceiptError("diagnostic receipt limit exhausted")
            missing = [key_id for key_id in key_ids if key_id not in self._catalog]
            if missing:
                raise DiagnosticReceiptError(
                    f"diagnostic resident key missing: {missing[0]}"
                )
            entries = tuple(
                _DiagnosticReceiptEntry(
                    key_id=key_id,
                    generation=self._catalog[key_id].generation,
                    relpath=self._catalog[key_id].relpath,
                    file_size=self._catalog[key_id].file_size,
                    checksum=self._catalog[key_id].checksum,
                    slot_index=self._catalog[key_id].slot_index,
                )
                for key_id in key_ids
            )
            generation_digest = hashlib.sha256(
                _canonical_json(
                    [
                        {
                            "key_id": entry.key_id,
                            "generation": entry.generation,
                            "relpath": entry.relpath,
                            "file_size": entry.file_size,
                            "checksum": entry.checksum,
                            "slot_index": entry.slot_index,
                        }
                        for entry in entries
                    ]
                )
            ).hexdigest()
            self._next_diagnostic_receipt_id += 1
            receipt = DiagnosticResidentReceipt(
                schema="saver.same-boundary-preload.v1",
                receipt_id=(
                    f"{self._namespace_id}:r{self._next_diagnostic_receipt_id}"
                ),
                request_id=request_id,
                probe_nonce=probe_nonce,
                pair_nonce=pair_nonce,
                pair_index=pair_index,
                created_ns=time.monotonic_ns(),
                entries=entries,
                generation_digest=generation_digest,
            )
            self._hold_active_keys_locked(key_ids)
            self._diagnostic_receipts[receipt.receipt_id] = receipt
            self._diagnostic_receipt_by_request[request_id] = receipt.receipt_id
        self._metrics.record(
            "diagnostic_ssd_receipt_acquired",
            success=True,
            evidence_contract=receipt.schema,
            request_id=request_id,
            probe_nonce=probe_nonce,
            pair_nonce=pair_nonce,
            pair_index=pair_index,
            receipt_id=receipt.receipt_id,
            generation_digest=receipt.generation_digest,
            read_lease_acquired=True,
            leased_key_count=len(entries),
            key_ids=list(key_ids),
            generations=[entry.generation for entry in entries],
        )
        return receipt

    def release_diagnostic_resident_receipt(
        self,
        receipt: DiagnosticResidentReceipt,
        *,
        reason: str,
    ) -> bool:
        with self._lock:
            registered = self._diagnostic_receipts.get(receipt.receipt_id)
            if registered != receipt:
                return False
            self._diagnostic_receipts.pop(receipt.receipt_id, None)
            self._diagnostic_receipt_by_request.pop(receipt.request_id, None)
            self._release_active_keys_locked(
                entry.key_id for entry in receipt.entries
            )
        self._metrics.record(
            "diagnostic_ssd_receipt_released",
            success=True,
            request_id=receipt.request_id,
            probe_nonce=receipt.probe_nonce,
            pair_nonce=receipt.pair_nonce,
            pair_index=receipt.pair_index,
            receipt_id=receipt.receipt_id,
            generation_digest=receipt.generation_digest,
            reason=reason,
            key_ids=[entry.key_id for entry in receipt.entries],
        )
        return True

    def _consume_diagnostic_receipt_locked(
        self,
        job_metadata: JobMetadata,
        receipt: DiagnosticResidentReceipt,
    ) -> tuple[str, ...]:
        registered = self._diagnostic_receipts.get(receipt.receipt_id)
        failure = ""
        if registered != receipt:
            raise DiagnosticReceiptError("unknown or already consumed receipt")
        key_ids = tuple(_key_text(key) for key in job_metadata.keys)
        if receipt.request_id != job_metadata.req_context.req_id:
            failure = "request_mismatch"
        elif key_ids != tuple(entry.key_id for entry in receipt.entries):
            failure = "key_mismatch"
        else:
            for snapshot in receipt.entries:
                current = self._catalog.get(snapshot.key_id)
                if current is None:
                    failure = "catalog_missing"
                    break
                if (
                    current.generation != snapshot.generation
                    or current.relpath != snapshot.relpath
                    or current.file_size != snapshot.file_size
                    or current.checksum != snapshot.checksum
                    or current.slot_index != snapshot.slot_index
                ):
                    failure = "catalog_generation_changed"
                    break
        self._diagnostic_receipts.pop(receipt.receipt_id, None)
        self._diagnostic_receipt_by_request.pop(receipt.request_id, None)
        if failure:
            self._release_active_keys_locked(
                entry.key_id for entry in receipt.entries
            )
            raise DiagnosticReceiptError(failure)
        return key_ids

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
            victims: list[tuple[str, str, int]] = []
            reclaimed = 0
            for key, entry in self._catalog.items():
                if key in exclusions:
                    continue
                victims.append((key, entry.relpath, entry.file_size))
                reclaimed += entry.file_size
                if reclaimed >= shortage:
                    break
            if reclaimed < shortage:
                return False, (time.perf_counter_ns() - started_ns) / 1_000.0

            synced_dirs: set[Path] = set()
            for key, relpath, _file_size in victims:
                if not self._run_slab_enabled:
                    victim_path = self._absolute_path(relpath)
                    victim_path.unlink(missing_ok=True)
                    synced_dirs.add(victim_path.parent)
                self._remove_catalog_key_locked(key)
            if self._strict_durability:
                for directory in synced_dirs:
                    self._fsync_dir(directory)
            if not self._run_slab_enabled:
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
            resident = key_text in self._catalog
            if resident:
                self._record_access_locked(key_text, time.time_ns())
        if not resident:
            if self._coordinator is not None:
                self._coordinator.mark_ssd_absent(key)
            return False
        if self._coordinator is not None:
            self._coordinator.observe_ssd_resident(key)
            if apply_policy:
                decision = self._coordinator.decide_load(
                    key,
                    saved_tokens=self._coordinator.block_tokens,
                    req_id=(req_context.req_id if req_context is not None else None),
                )
                if not decision.admit:
                    return False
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

    @staticmethod
    def _pwrite_all(fd: int, payload: bytes | memoryview, offset: int) -> None:
        view = memoryview(payload)
        try:
            completed = 0
            while completed < len(view):
                written = os.pwrite(fd, view[completed:], offset + completed)
                if written <= 0:
                    raise OSError("short SSD write")
                completed += written
        finally:
            view.release()

    @staticmethod
    def _pwrite_header_payload(
        fd: int,
        header: bytes,
        payload: memoryview,
        offset: int,
    ) -> None:
        if hasattr(os, "pwritev"):
            vectors = [memoryview(header), payload]
            try:
                completed = 0
                total = len(header) + len(payload)
                while completed < total:
                    remaining = completed
                    current: list[memoryview] = []
                    for vector in vectors:
                        if remaining >= len(vector):
                            remaining -= len(vector)
                            continue
                        current.append(vector[remaining:])
                        remaining = 0
                    try:
                        written = os.pwritev(fd, current, offset + completed)
                    finally:
                        for view in current:
                            view.release()
                    if written <= 0:
                        raise OSError("short SSD write")
                    completed += written
            finally:
                vectors[0].release()
            return
        SAVERSSDSecondaryTier._pwrite_all(fd, header, offset)
        SAVERSSDSecondaryTier._pwrite_all(fd, payload, offset + len(header))

    def _stripe_assignments(
        self, assignments: tuple[Any, ...]
    ) -> list[tuple[Any, ...]]:
        blocks_per_stripe = max(1, self._io_stripe_bytes // self._run_slot_size)
        return [
            assignments[index : index + blocks_per_stripe]
            for index in range(0, len(assignments), blocks_per_stripe)
        ]

    def _run_store_stripe(
        self,
        assignments: tuple[tuple[OffloadKey, int, int], ...],
        enqueued_ns: int,
    ) -> _RunStoreStripeOutcome:
        if self._run_slab_fd is None:
            raise RuntimeError("run slab is not initialized")
        timings_us = {
            "queue_wait_us": max(
                0.0, (time.monotonic_ns() - enqueued_ns) / 1_000.0
            ),
            "snapshot_copy_us": 0.0,
            "encode_checksum_us": 0.0,
            "write_us": 0.0,
            "data_sync_us": 0.0,
            "rename_dir_sync_us": 0.0,
            "index_commit_us": 0.0,
        }
        published: list[tuple[str, _CatalogEntry]] = []
        try:
            for key, block_id, slot_index in assignments:
                key_text = _key_text(key)
                copy_started = time.perf_counter_ns()
                offset = block_id * self._block_size
                payload = self._primary_bytes[
                    offset : offset + self._block_size
                ]
                timings_us["snapshot_copy_us"] += (
                    time.perf_counter_ns() - copy_started
                ) / 1_000.0
                encode_started = time.perf_counter_ns()
                digest = bytes(get_offload_block_hash(key))
                if len(digest) > 32:
                    raise ValueError("offload block hash exceeds run slab header")
                checksum = zlib.crc32(payload) & 0xFFFFFFFF
                prefix = _RUN_SLAB_PREFIX.pack(
                    _RUN_SLAB_MAGIC,
                    _SCHEMA_VERSION,
                    digest.ljust(32, b"\0"),
                    len(digest),
                    int(get_offload_group_idx(key)),
                    checksum,
                    self._block_size,
                )
                timings_us["encode_checksum_us"] += (
                    time.perf_counter_ns() - encode_started
                ) / 1_000.0
                self._fault_injector.trigger("enospc_before_write")
                self._fault_injector.before_store_write()
                write_started = time.perf_counter_ns()
                try:
                    if self._fault_injector.consume_partial_write():
                        written = os.pwrite(
                            self._run_slab_fd,
                            prefix[: max(1, len(prefix) // 2)],
                            slot_index * self._run_slot_size,
                        )
                        if written <= 0:
                            raise OSError("injected zero-byte short SSD write")
                        raise OSError("injected partial short SSD write")
                    self._pwrite_header_payload(
                        self._run_slab_fd,
                        prefix,
                        payload,
                        slot_index * self._run_slot_size,
                    )
                finally:
                    payload.release()
                timings_us["write_us"] += (
                    time.perf_counter_ns() - write_started
                ) / 1_000.0
                published.append(
                    (
                        key_text,
                        _CatalogEntry(
                            relpath="run-slab.bin",
                            file_size=self._run_slot_size,
                            payload_size=self._block_size,
                            checksum=f"{checksum:08x}",
                            last_access_ns=time.time_ns(),
                            slot_index=slot_index,
                        ),
                    )
                )
            success = True
            failure_code = ""
        except Exception as exc:
            success = False
            failure_code = self._failure_code(exc)
        timings_us["total_worker_us"] = (
            time.monotonic_ns() - enqueued_ns
        ) / 1_000.0
        return _RunStoreStripeOutcome(
            success=success,
            entries=tuple(published) if success else (),
            failure_code=failure_code,
            timings_us=timings_us,
        )

    def _finalize_run_store_stripes(
        self,
        results: list[Any],
        *,
        assignments: tuple[tuple[OffloadKey, int, int], ...],
        attempted_blocks: int,
        skipped_existing_keys: tuple[str, ...],
        skipped_pending_keys: tuple[str, ...],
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
        stripes: list[_RunStoreStripeOutcome] = []
        for result in results:
            stripe = (
                result
                if isinstance(result, _RunStoreStripeOutcome)
                else _RunStoreStripeOutcome(
                    success=False,
                    failure_code=self._failure_code(
                        result
                        if isinstance(result, BaseException)
                        else RuntimeError("missing run-slab store stripe result")
                    ),
                )
            )
            stripes.append(stripe)
            for field, value in stripe.timings_us.items():
                if field == "queue_wait_us":
                    timings_us[field] = max(timings_us[field], value)
                else:
                    timings_us[field] = timings_us.get(field, 0.0) + value
        failure = next((stripe for stripe in stripes if not stripe.success), None)
        entries = tuple(entry for stripe in stripes for entry in stripe.entries)
        if failure is None:
            try:
                self._fault_injector.trigger("error_after_publish")
                with self._lock:
                    for key_text, entry in entries:
                        entry.generation = self._new_catalog_generation_locked()
                        self._catalog[key_text] = entry
                        self._used_bytes_cached += entry.file_size
            except Exception as exc:
                failure = _RunStoreStripeOutcome(
                    success=False,
                    failure_code=self._failure_code(exc),
                )
        if failure is not None:
            with self._lock:
                for _key, _block_id, slot_index in assignments:
                    if slot_index not in self._run_free_slots:
                        self._run_free_slots.append(slot_index)
            entries = ()
        timings_us["total_worker_us"] = (
            time.monotonic_ns() - enqueued_ns
        ) / 1_000.0
        completed_keys = tuple(key_text for key_text, _entry in entries)
        resource_skipped_keys = (
            tuple(sorted(_key_text(key) for key, _block_id, _slot in assignments))
            if failure is not None and failure.failure_code == "enospc"
            else ()
        )
        return _JobOutcome(
            success=failure is None,
            attempted_blocks=attempted_blocks,
            completed_blocks=len(completed_keys),
            completed_bytes=len(completed_keys) * self._block_size,
            failure_code=failure.failure_code if failure is not None else "",
            completed_keys=completed_keys,
            skipped_existing_keys=skipped_existing_keys,
            skipped_pending_keys=skipped_pending_keys,
            policy_skipped_keys=policy_skipped_keys,
            resource_skipped_keys=resource_skipped_keys,
            timings_us=timings_us,
        )

    def _submit_run_store(self, job_metadata: JobMetadata) -> None:
        origin = self._job_origin(job_metadata, "store")
        keys = list(job_metadata.keys)
        selected = [
            (index, key)
            for index, key in enumerate(keys)
            if self._coordinator is None or self._coordinator.should_persist(key)
        ]
        selected_indexes = {index for index, _key in selected}
        policy_skipped = tuple(
            _key_text(key)
            for index, key in enumerate(keys)
            if index not in selected_indexes
        )
        key_map = {_key_text(key): key for key in keys}
        now_ns = time.monotonic_ns()
        with self._lock:
            existing = {
                _key_text(key)
                for _index, key in selected
                if _key_text(key) in self._catalog
            }
            pending = {
                _key_text(key)
                for _index, key in selected
                if _key_text(key) in self._active_keys
                and _key_text(key) not in self._catalog
            }
            new = [
                (index, key)
                for index, key in selected
                if _key_text(key) not in existing | pending
            ]
            estimate = len(new) * self._run_slot_size
            pending_writes = self._pending_job_count_locked("store")
            over_budget = (
                pending_writes >= self._max_pending_write_jobs
                or (
                    self._reserved_bytes + estimate
                    > self._max_pending_write_bytes
                )
                or not self._executor.can_submit(
                    len(self._stripe_assignments(tuple(new)))
                )
            )
            if not new:
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=True,
                        attempted_blocks=len(keys),
                        skipped_existing_keys=tuple(sorted(existing)),
                        skipped_pending_keys=tuple(sorted(pending)),
                        policy_skipped_keys=policy_skipped,
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=now_ns,
                    origin=origin,
                )
                return
            if over_budget:
                self._fault_injector.release_queue_saturation()
                future: Future[_JobOutcome] = Future()
                resource_skipped = tuple(
                    sorted(_key_text(key) for _index, key in new)
                )
                future.set_result(
                    _JobOutcome(
                        success=True,
                        attempted_blocks=len(keys),
                        failure_code="write_backpressure",
                        skipped_existing_keys=tuple(sorted(existing)),
                        skipped_pending_keys=tuple(sorted(pending)),
                        policy_skipped_keys=policy_skipped,
                        resource_skipped_keys=resource_skipped,
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=now_ns,
                    origin=origin,
                )
                return
            available, evict_us = self._evict_for(
                estimate, {_key_text(key) for _index, key in selected}
            )
            if not available or len(self._run_free_slots) < len(new):
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(keys),
                        failure_code="capacity_exhausted",
                        skipped_existing_keys=tuple(sorted(existing)),
                        skipped_pending_keys=tuple(sorted(pending)),
                        policy_skipped_keys=policy_skipped,
                        timings_us={"evict_us": evict_us},
                    )
                )
                self._jobs[job_metadata.job_id] = _PendingJob(
                    future=future,
                    keys=key_map,
                    active_keys=frozenset(),
                    reservation=0,
                    direction="store",
                    start_ns=now_ns,
                    origin=origin,
                )
                return
            assignments = tuple(
                (
                    key,
                    int(job_metadata.block_ids[index]),
                    self._run_free_slots.pop(),
                )
                for index, key in new
            )
            active = frozenset(_key_text(key) for _index, key in new)
            self._hold_active_keys_locked(active)
            if self._coordinator is not None:
                for _index, key in new:
                    self._coordinator.mark_ssd_pending(key)
        enqueued_ns = time.monotonic_ns()
        try:
            stripe_futures = self._executor.submit_batch(
                "store",
                [
                    (self._run_store_stripe, (stripe, enqueued_ns))
                    for stripe in self._stripe_assignments(assignments)
                ],
                job_id=job_metadata.job_id,
            )
            future = self._combine_futures(
                stripe_futures,
                lambda results: self._finalize_run_store_stripes(
                    results,
                    assignments=assignments,
                    attempted_blocks=len(keys),
                    skipped_existing_keys=tuple(sorted(existing)),
                    skipped_pending_keys=tuple(sorted(pending)),
                    policy_skipped_keys=policy_skipped,
                    enqueued_ns=enqueued_ns,
                    evict_us=evict_us,
                ),
            )
        except RuntimeError:
            self._fault_injector.release_queue_saturation()
            with self._lock:
                for _key, _block_id, slot_index in assignments:
                    self._run_free_slots.append(slot_index)
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=True,
                    attempted_blocks=len(keys),
                    failure_code="write_backpressure",
                    skipped_existing_keys=tuple(sorted(existing)),
                    skipped_pending_keys=tuple(sorted(pending)),
                    policy_skipped_keys=policy_skipped,
                    resource_skipped_keys=tuple(sorted(active)),
                )
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=active,
                reservation=estimate,
                direction="store",
                start_ns=now_ns,
                origin=origin,
            )

    def submit_store(self, job_metadata: JobMetadata) -> None:
        if self._run_slab_enabled:
            self._submit_run_store(job_metadata)
            return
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
            existing = key_texts & self._catalog.keys()
            pending = (key_texts - existing) & self._active_keys
            new_key_texts = key_texts - existing - pending
            new_indexes = [
                index
                for index in selected_indexes
                if _key_text(keys[index]) in new_key_texts
            ]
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
                        skipped_pending_keys=tuple(sorted(pending)),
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
            )
            if (
                pending_writes >= self._max_pending_write_jobs
                or byte_budget_exceeded
                or not self._executor.can_submit(len(new_key_texts))
            ):
                self._fault_injector.release_queue_saturation()
                resource_skipped = tuple(sorted(new_key_texts))
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=True,
                        attempted_blocks=len(keys),
                        failure_code="write_backpressure",
                        skipped_existing_keys=tuple(sorted(existing)),
                        skipped_pending_keys=tuple(sorted(pending)),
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
                        skipped_pending_keys=tuple(sorted(pending)),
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
            self._hold_active_keys_locked(new_key_texts)
            if self._coordinator is not None:
                for index in new_indexes:
                    self._coordinator.mark_ssd_pending(keys[index])
        enqueued_ns = time.monotonic_ns()
        calls = [
            (
                self._store_block,
                (
                    keys[index],
                    int(job_metadata.block_ids[index]),
                    enqueued_ns,
                ),
            )
            for index in new_indexes
        ]
        try:
            block_futures = self._executor.submit_batch(
                "store", calls, job_id=job_metadata.job_id
            )
        except RuntimeError:
            self._fault_injector.release_queue_saturation()
            block_futures = []
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=True,
                    attempted_blocks=len(keys),
                    failure_code="write_backpressure",
                    skipped_existing_keys=tuple(sorted(existing)),
                    skipped_pending_keys=tuple(sorted(pending)),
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
                    skipped_existing_keys=tuple(sorted(existing)),
                    skipped_pending_keys=tuple(sorted(pending)),
                    policy_skipped_keys=skipped_key_texts,
                    enqueued_ns=enqueued_ns,
                    evict_us=evict_us,
                ),
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=frozenset(new_key_texts),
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
                existing = key_text in self._catalog
            if existing:
                return _StoreBlockOutcome(
                    key_text=key_text,
                    skipped_existing=True,
                    timings_us=timings_us,
                )
            offset = block_id * self._block_size
            payload = self._primary_bytes[offset : offset + self._block_size]
            encode_started = time.perf_counter_ns()
            encoded = self._codec.encode(payload)
            checksum = self._checksum(encoded)
            header = _canonical_json(
                self._header(key, checksum, encoded_size=len(encoded))
            )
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
            self._fault_injector.before_store_write()
            if self._fault_injector.consume_partial_write():
                partial = prefix[: max(1, len(prefix) // 2)]
                self._write_all(tmp, partial, sync_data=False)
                raise OSError("injected partial short SSD write")
            write_us, sync_us = self._writev_all(
                tmp,
                (prefix, header, encoded),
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
            file_size = len(prefix) + len(header) + len(encoded)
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
        skipped_existing_keys: tuple[str, ...],
        skipped_pending_keys: tuple[str, ...],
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
        prepared_key_ids = tuple(outcome.key_text for outcome in prepared)
        rows = [outcome.row for outcome in prepared if outcome.row is not None]
        success = not any(outcome.failure_code for outcome in outcomes)
        failure = next((outcome for outcome in outcomes if outcome.failure_code), None)
        commit_failed = False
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
                    self._publish_catalog_rows_locked(rows)
                timings_us["index_commit_us"] = (
                    time.perf_counter_ns() - commit_started
                ) / 1_000.0
            except Exception as exc:
                success = False
                commit_failed = True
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
        resource_skipped_key_set = {
            outcome.key_text
            for outcome in outcomes
            if outcome.key_text and outcome.failure_code == "enospc"
        }
        if (
            commit_failed
            and failure is not None
            and failure.failure_code == "enospc"
        ):
            # The index transaction did not publish any prepared row, so every
            # successfully written member of this batch must fail open as a
            # resource skip. Worker-level ENOSPC remains key-local.
            resource_skipped_key_set.update(prepared_key_ids)
        resource_skipped_keys = tuple(sorted(resource_skipped_key_set))
        return _JobOutcome(
            success=success,
            attempted_blocks=attempted_blocks,
            completed_blocks=len(completed_keys),
            completed_bytes=completed_bytes,
            failure_code=failure.failure_code if failure is not None else "",
            failed_key=failure.key_text if failure is not None else "",
            completed_keys=tuple(completed_keys),
            skipped_existing_keys=tuple(
                sorted(
                    set(skipped_existing_keys)
                    | {
                        outcome.key_text
                        for outcome in outcomes
                        if outcome.skipped_existing
                    }
                )
            ),
            skipped_pending_keys=skipped_pending_keys,
            policy_skipped_keys=policy_skipped_keys,
            resource_skipped_keys=resource_skipped_keys,
            timings_us=timings_us,
        )

    def _run_load_stripe(
        self,
        items: tuple[tuple[int, OffloadKey, int, int], ...],
        staging: bytearray,
        enqueued_ns: int,
        cancel_event: threading.Event,
    ) -> _LoadBlockOutcome:
        if self._run_slab_fd is None:
            raise RuntimeError("run slab is not initialized")
        timings_us = {
            "queue_wait_us": max(
                0.0, (time.monotonic_ns() - enqueued_ns) / 1_000.0
            ),
            "index_lookup_us": 0.0,
            "read_us": 0.0,
            "decode_checksum_us": 0.0,
            "cpu_commit_us": 0.0,
        }
        failed_key = ""
        failure_code = ""
        try:
            # Staging remains in job order for the all-or-nothing CPU commit,
            # while physical reads are ordered by slab slot.  Consecutive
            # slots have no gaps between their header/payload records, so one
            # preadv fills alternating header and staging buffers for a run.
            # Bound each run by SC_IOV_MAX as well as physical adjacency.
            max_slots_per_read = len(items)
            if hasattr(os, "preadv"):
                try:
                    max_iov = max(2, int(os.sysconf("SC_IOV_MAX")))
                except (AttributeError, OSError, ValueError):
                    max_iov = 1024
                max_slots_per_read = max(1, max_iov // 2)
            # _submit_run_load globally orders these items by slot before
            # stripe partitioning, preserving physical order within each task.
            ordered_items = items
            staging_view = memoryview(staging)
            try:
                run_start = 0
                while run_start < len(ordered_items):
                    run_end = run_start + 1
                    while (
                        run_end < len(ordered_items)
                        and ordered_items[run_end][3]
                        == ordered_items[run_end - 1][3] + 1
                        and run_end - run_start < max_slots_per_read
                    ):
                        run_end += 1
                    run = ordered_items[run_start:run_end]
                    if cancel_event.is_set():
                        raise OSError(
                            errno.ECANCELED, "SSD load canceled before read"
                        )
                    headers = [bytearray(_RUN_SLAB_PREFIX.size) for _ in run]
                    vectors: list[memoryview] = []
                    vector_keys: list[str] = []
                    try:
                        for header, (
                            staging_index,
                            key,
                            _block_id,
                            _slot_index,
                        ) in zip(headers, run):
                            key_text = _key_text(key)
                            vectors.append(memoryview(header))
                            vectors.append(
                                staging_view[
                                    staging_index * self._block_size :
                                    (staging_index + 1) * self._block_size
                                ]
                            )
                            vector_keys.extend((key_text, key_text))
                        failed_key = vector_keys[0]
                        read_started = time.perf_counter_ns()
                        try:
                            self._preadv_exact(
                                self._run_slab_fd,
                                vectors,
                                run[0][3] * self._run_slot_size,
                            )
                        except _PreadvShortReadError as exc:
                            failed_key = vector_keys[exc.target_index]
                            raise
                        timings_us["read_us"] += (
                            time.perf_counter_ns() - read_started
                        ) / 1_000.0
                        if cancel_event.is_set():
                            raise OSError(
                                errno.ECANCELED, "SSD load canceled after read"
                            )
                        decode_started = time.perf_counter_ns()
                        for run_index, (
                            header,
                            (_staging_index, key, _block_id, _slot_index),
                        ) in enumerate(zip(headers, run)):
                            key_text = _key_text(key)
                            failed_key = key_text
                            (
                                magic,
                                version,
                                digest_padded,
                                digest_len,
                                group,
                                checksum,
                                payload_size,
                            ) = _RUN_SLAB_PREFIX.unpack(header)
                            digest = bytes(get_offload_block_hash(key))
                            if (
                                magic != _RUN_SLAB_MAGIC
                                or version != _SCHEMA_VERSION
                                or digest_len != len(digest)
                                or digest_padded[:digest_len] != digest
                                or group != int(get_offload_group_idx(key))
                                or payload_size != self._block_size
                            ):
                                raise ValueError("SSD block key mismatch")
                            if cancel_event.is_set():
                                raise OSError(
                                    errno.ECANCELED,
                                    "SSD load canceled after read",
                                )
                            target = vectors[2 * run_index + 1]
                            if zlib.crc32(target) & 0xFFFFFFFF != checksum:
                                raise ValueError("SSD block checksum mismatch")
                        timings_us["decode_checksum_us"] += (
                            time.perf_counter_ns() - decode_started
                        ) / 1_000.0
                    finally:
                        for vector in vectors:
                            vector.release()
                    run_start = run_end
            finally:
                staging_view.release()
        except Exception as exc:
            failure_code = self._failure_code(exc)
            if failed_key and failure_code not in {"canceled"}:
                with self._lock:
                    self._remove_catalog_key_locked(failed_key)
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent_by_id(failed_key)
                self._metrics.record(
                    "ssd_load_rejected",
                    success=False,
                    key_id=failed_key,
                    failure_code=failure_code,
                    quarantined=False,
                )
        timings_us["total_worker_us"] = (
            time.monotonic_ns() - enqueued_ns
        ) / 1_000.0
        if failure_code:
            return _LoadBlockOutcome(
                key_text=failed_key,
                success=False,
                failure_code=failure_code,
                timings_us=timings_us,
            )
        return _LoadBlockOutcome(
            key_text="",
            success=True,
            timings_us=timings_us,
        )

    def _finalize_run_load_stripes(
        self,
        results: list[Any],
        *,
        items: tuple[tuple[OffloadKey, int, int], ...],
        staging: bytearray,
        enqueued_ns: int,
        cancel_event: threading.Event,
    ) -> _JobOutcome:
        timings_us = {
            "queue_wait_us": 0.0,
            "index_lookup_us": 0.0,
            "read_us": 0.0,
            "decode_checksum_us": 0.0,
            "cpu_commit_us": 0.0,
        }
        outcomes: list[_LoadBlockOutcome] = []
        for result in results:
            outcome = (
                result
                if isinstance(result, _LoadBlockOutcome)
                else _LoadBlockOutcome(
                    key_text="",
                    success=False,
                    failure_code=self._failure_code(
                        result
                        if isinstance(result, BaseException)
                        else RuntimeError("missing run-slab load stripe result")
                    ),
                )
            )
            outcomes.append(outcome)
            for field, value in outcome.timings_us.items():
                if field == "queue_wait_us":
                    timings_us[field] = max(timings_us[field], value)
                else:
                    timings_us[field] = timings_us.get(field, 0.0) + value
        failure = next((outcome for outcome in outcomes if not outcome.success), None)
        validation_completed_monotonic_ns: int | None = None
        cpu_commit_started_monotonic_ns: int | None = None
        cpu_commit_completed_monotonic_ns: int | None = None
        capture_stages = self._promotion_execution_funnel_enabled
        if failure is None:
            try:
                if capture_stages:
                    validation_completed_monotonic_ns = time.monotonic_ns()
                if cancel_event.is_set():
                    raise OSError(errno.ECANCELED, "SSD load canceled before commit")
                self._fault_injector.trigger("cancel_before_load_commit")
                commit_started = time.perf_counter_ns()
                if capture_stages:
                    cpu_commit_started_monotonic_ns = time.monotonic_ns()
                staging_view = memoryview(staging)
                try:
                    for index, (_key, block_id, _slot_index) in enumerate(items):
                        source = staging_view[
                            index * self._block_size : (index + 1) * self._block_size
                        ]
                        try:
                            offset = block_id * self._block_size
                            self._primary_bytes[
                                offset : offset + self._block_size
                            ] = source
                        finally:
                            source.release()
                finally:
                    staging_view.release()
                timings_us["cpu_commit_us"] = (
                    time.perf_counter_ns() - commit_started
                ) / 1_000.0
                if capture_stages:
                    cpu_commit_completed_monotonic_ns = time.monotonic_ns()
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
                attempted_blocks=len(items),
                failure_code=failure.failure_code,
                failed_key=failure.key_text,
                timings_us=timings_us,
                stage_timestamps_ns={
                    "validation_completed_monotonic_ns": validation_completed_monotonic_ns,
                    "cpu_commit_started_monotonic_ns": cpu_commit_started_monotonic_ns,
                    "cpu_commit_completed_monotonic_ns": cpu_commit_completed_monotonic_ns,
                } if capture_stages else None,
            )
        return _JobOutcome(
            success=True,
            attempted_blocks=len(items),
            completed_blocks=len(items),
            completed_bytes=len(items) * self._block_size,
            completed_keys=tuple(_key_text(key) for key, _block, _slot in items),
            timings_us=timings_us,
            stage_timestamps_ns={
                "validation_completed_monotonic_ns": validation_completed_monotonic_ns,
                "cpu_commit_started_monotonic_ns": cpu_commit_started_monotonic_ns,
                "cpu_commit_completed_monotonic_ns": cpu_commit_completed_monotonic_ns,
            } if capture_stages else None,
        )

    @staticmethod
    def _allocate_load_staging(size: int) -> bytearray:
        return bytearray(size)

    def _submit_run_load(
        self,
        job_metadata: JobMetadata,
        diagnostic_receipt: DiagnosticResidentReceipt | None = None,
    ) -> _DiagnosticSubmitStatus:
        origin = self._job_origin(job_metadata, "load")
        key_map = {_key_text(key): key for key in job_metadata.keys}
        key_texts = set(key_map)
        read_reservation = len(job_metadata.keys) * self._block_size
        index_started_ns = time.perf_counter_ns()
        with self._lock:
            preclaimed = diagnostic_receipt is not None
            if diagnostic_receipt is not None:
                self._consume_diagnostic_receipt_locked(
                    job_metadata, diagnostic_receipt
                )
            if (
                self._pending_job_count_locked("load") >= self._max_pending_read_jobs
                or self._pending_read_bytes + read_reservation
                > self._max_pending_read_bytes
            ):
                if preclaimed:
                    self._release_active_keys_locked(key_texts)
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(job_metadata.keys),
                        failure_code="read_budget_exhausted",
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
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code="read_budget_exhausted",
                )
            missing = key_texts - self._catalog.keys()
            if missing:
                if preclaimed:
                    self._release_active_keys_locked(key_texts)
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
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code="index_miss",
                )
            items = tuple(
                (
                    key,
                    int(block_id),
                    int(self._catalog[_key_text(key)].slot_index),
                )
                for key, block_id in zip(
                    job_metadata.keys, job_metadata.block_ids
                )
            )
            if not preclaimed:
                self._hold_active_keys_locked(key_texts)
            self._pending_read_bytes += read_reservation
        enqueued_ns = time.monotonic_ns()
        cancel_event = threading.Event()
        try:
            staging = self._allocate_load_staging(len(items) * self._block_size)
        except (MemoryError, OverflowError) as exc:
            with self._lock:
                self._release_active_keys_locked(key_texts)
                self._pending_read_bytes = max(
                    0, self._pending_read_bytes - read_reservation
                )
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(items),
                        failure_code=self._failure_code(exc),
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
            return _DiagnosticSubmitStatus(
                lease_transferred=False,
                executor_enqueued=False,
                failure_code=self._failure_code(exc),
            )
        executor_enqueued = False
        submission_failure_code = ""
        job_active_keys = frozenset(key_texts)
        job_read_reservation = read_reservation
        try:
            read_items = tuple(
                sorted(
                    (
                        (index, key, block_id, slot_index)
                        for index, (key, block_id, slot_index) in enumerate(items)
                    ),
                    key=lambda item: item[3],
                )
            )
            stripes = self._stripe_assignments(read_items)
            calls = []
            for stripe in stripes:
                calls.append(
                    (
                        self._run_load_stripe,
                        (stripe, staging, enqueued_ns, cancel_event),
                    )
                )
            stripe_futures = self._executor.submit_batch(
                "load", calls, job_id=job_metadata.job_id
            )
            executor_enqueued = True
        except Exception as exc:
            submission_failure_code = (
                "queue_full"
                if isinstance(exc, RuntimeError)
                else self._failure_code(exc)
            )
            with self._lock:
                self._release_active_keys_locked(key_texts)
                self._pending_read_bytes = max(
                    0, self._pending_read_bytes - read_reservation
                )
            if preclaimed:
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code=submission_failure_code,
                )
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=False,
                    attempted_blocks=len(job_metadata.keys),
                    failure_code=submission_failure_code,
                )
            )
            job_active_keys = frozenset()
            job_read_reservation = 0
        else:
            future = self._combine_futures(
                stripe_futures,
                lambda results: self._finalize_run_load_stripes(
                    results,
                    items=items,
                    staging=staging,
                    enqueued_ns=enqueued_ns,
                    cancel_event=cancel_event,
                ),
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=job_active_keys,
                reservation=0,
                direction="load",
                start_ns=time.monotonic_ns(),
                read_reservation=job_read_reservation,
                origin=origin,
                cancel_event=cancel_event,
            )
        return _DiagnosticSubmitStatus(
            lease_transferred=bool(job_active_keys),
            executor_enqueued=executor_enqueued,
            failure_code=submission_failure_code,
        )

    def submit_load(self, job_metadata: JobMetadata) -> None:
        if self._run_slab_enabled:
            self._submit_run_load(job_metadata)
            return
        self._submit_restart_load(job_metadata)

    def _submit_restart_load(
        self,
        job_metadata: JobMetadata,
        diagnostic_receipt: DiagnosticResidentReceipt | None = None,
    ) -> _DiagnosticSubmitStatus:
        origin = self._job_origin(job_metadata, "load")
        key_map = {_key_text(key): key for key in job_metadata.keys}
        key_texts = set(key_map)
        read_reservation = len(job_metadata.keys) * self._block_size
        index_started_ns = time.perf_counter_ns()
        with self._lock:
            preclaimed = diagnostic_receipt is not None
            if diagnostic_receipt is not None:
                self._consume_diagnostic_receipt_locked(
                    job_metadata, diagnostic_receipt
                )
            if (
                self._pending_job_count_locked("load") >= self._max_pending_read_jobs
                or self._pending_read_bytes + read_reservation
                > self._max_pending_read_bytes
            ):
                if preclaimed:
                    self._release_active_keys_locked(key_texts)
                future: Future[_JobOutcome] = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(job_metadata.keys),
                        failure_code="read_budget_exhausted",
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
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code="read_budget_exhausted",
                )
            rows = {
                key_text: self._catalog[key_text].relpath
                for key_text in key_texts
                if key_text in self._catalog
            }
            missing = key_texts - rows.keys()
            if missing:
                if preclaimed:
                    self._release_active_keys_locked(key_texts)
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
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code="index_miss",
                )
            if not preclaimed:
                self._hold_active_keys_locked(key_texts)
            self._pending_read_bytes += read_reservation
        enqueued_ns = time.monotonic_ns()
        index_lookup_us = (time.perf_counter_ns() - index_started_ns) / 1_000.0
        # A promotion is visible only as a complete logical prefix. Read into
        # one job-scoped staging area in every durability mode, then commit to
        # the primary slots only after every block passes validation.
        executor_enqueued = False
        try:
            staging = self._allocate_load_staging(
                len(job_metadata.keys) * self._block_size
            )
        except (MemoryError, OverflowError) as exc:
            with self._lock:
                self._release_active_keys_locked(key_texts)
                self._pending_read_bytes = max(
                    0, self._pending_read_bytes - read_reservation
                )
                future = Future()
                future.set_result(
                    _JobOutcome(
                        success=False,
                        attempted_blocks=len(job_metadata.keys),
                        failure_code=self._failure_code(exc),
                        timings_us={"index_lookup_us": index_lookup_us},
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
            return _DiagnosticSubmitStatus(
                lease_transferred=False,
                executor_enqueued=False,
                failure_code=self._failure_code(exc),
            )
        cancel_event = threading.Event()
        submission_failure_code = ""
        job_active_keys = frozenset(key_texts)
        job_read_reservation = read_reservation
        try:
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
                            cancel_event,
                        ),
                    )
                )
            block_futures = self._executor.submit_batch(
                "load", calls, job_id=job_metadata.job_id
            )
            executor_enqueued = True
        except Exception as exc:
            submission_failure_code = (
                "queue_full"
                if isinstance(exc, RuntimeError)
                else self._failure_code(exc)
            )
            with self._lock:
                self._release_active_keys_locked(key_texts)
                self._pending_read_bytes = max(
                    0, self._pending_read_bytes - read_reservation
                )
            if preclaimed:
                return _DiagnosticSubmitStatus(
                    lease_transferred=False,
                    executor_enqueued=False,
                    failure_code=submission_failure_code,
                )
            future = Future()
            future.set_result(
                _JobOutcome(
                    success=False,
                    attempted_blocks=len(job_metadata.keys),
                    failure_code=submission_failure_code,
                    timings_us={"index_lookup_us": index_lookup_us},
                )
            )
            job_active_keys = frozenset()
            job_read_reservation = 0
        else:
            future = self._combine_futures(
                block_futures,
                lambda results: self._finalize_load_blocks(
                    results,
                    job=job_metadata,
                    staging=staging,
                    enqueued_ns=enqueued_ns,
                    index_lookup_us=index_lookup_us,
                    cancel_event=cancel_event,
                ),
            )
        with self._lock:
            self._jobs[job_metadata.job_id] = _PendingJob(
                future=future,
                keys=key_map,
                active_keys=job_active_keys,
                reservation=0,
                direction="load",
                start_ns=time.monotonic_ns(),
                read_reservation=job_read_reservation,
                origin=origin,
                cancel_event=cancel_event,
            )
            if self._coordinator is not None:
                self._coordinator.update_ssd_stats(self.stats())
        return _DiagnosticSubmitStatus(
            lease_transferred=bool(job_active_keys),
            executor_enqueued=executor_enqueued,
            failure_code=submission_failure_code,
        )

    def submit_load_with_diagnostic_receipt(
        self,
        job_metadata: JobMetadata,
        receipt: DiagnosticResidentReceipt,
    ) -> DiagnosticLoadSubmission:
        """Consume a receipt and transfer its existing lease into one load."""
        try:
            status = (
                self._submit_run_load(job_metadata, receipt)
                if self._run_slab_enabled
                else self._submit_restart_load(job_metadata, receipt)
            )
        except Exception as exc:
            self._metrics.record(
                "diagnostic_ssd_receipt_transferred",
                success=False,
                request_id=receipt.request_id,
                probe_nonce=receipt.probe_nonce,
                pair_nonce=receipt.pair_nonce,
                pair_index=receipt.pair_index,
                receipt_id=receipt.receipt_id,
                generation_digest=receipt.generation_digest,
                lease_transferred=False,
                executor_enqueued=False,
                failure_code=self._failure_code(exc),
                key_ids=[entry.key_id for entry in receipt.entries],
                job_id=job_metadata.job_id,
            )
            raise
        submission = DiagnosticLoadSubmission(
            receipt_id=receipt.receipt_id,
            generation_digest=receipt.generation_digest,
            lease_transferred=status.lease_transferred,
            executor_enqueued=status.executor_enqueued,
            failure_code=status.failure_code,
        )
        self._metrics.record(
            "diagnostic_ssd_receipt_transferred",
            success=(
                submission.lease_transferred
                and submission.executor_enqueued
            ),
            request_id=receipt.request_id,
            probe_nonce=receipt.probe_nonce,
            pair_nonce=receipt.pair_nonce,
            pair_index=receipt.pair_index,
            receipt_id=receipt.receipt_id,
            generation_digest=receipt.generation_digest,
            lease_transferred=submission.lease_transferred,
            executor_enqueued=submission.executor_enqueued,
            failure_code=submission.failure_code,
            key_ids=[entry.key_id for entry in receipt.entries],
            job_id=job_metadata.job_id,
        )
        return submission

    def cancel_load(self, job_id: int) -> CancelDisposition:
        """Cancel queued load blocks; running I/O remains terminally polled."""
        with self._lock:
            pending = self._jobs.get(int(job_id))
            if pending is not None and pending.cancel_event is not None:
                pending.cancel_event.set()
        return self._executor.cancel(int(job_id))

    def _load_block(
        self,
        key: OffloadKey,
        block_id: int,
        path: Path,
        enqueued_ns: int,
        staging: bytearray,
        staging_index: int,
        cancel_event: threading.Event,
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
            if cancel_event.is_set():
                raise OSError(errno.ECANCELED, "SSD load canceled before read")
            fd = os.open(path, os.O_RDONLY)
            try:
                decode_started = time.perf_counter_ns()
                header, payload_offset, encoded_size = self._read_header(
                    fd, expected_key=key_text
                )
                if not self._codec.fixed_size or encoded_size != self._block_size:
                    raise ValueError("SSD run object requires fixed-size identity codec")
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
            if cancel_event.is_set():
                raise OSError(errno.ECANCELED, "SSD load canceled after read")
            checksum = self._checksum(target)
            if checksum != header.get("checksum"):
                raise ValueError("SSD block checksum mismatch")
            decoded = self._codec.decode(target, logical_size=self._block_size)
            if decoded is not target:
                # Identity returns the same staging view.  Keep this guarded
                # branch for a future fixed-size codec, still before the
                # all-or-nothing commit into the CPU primary region.
                target[:] = decoded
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
            quarantined = failure_code != "canceled"
            if quarantined:
                with self._lock:
                    self._db.execute("DELETE FROM blocks WHERE key = ?", (key_text,))
                    self._db.commit()
                    self._remove_catalog_key_locked(key_text)
                    self._quarantine(path)
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent(key)
            self._metrics.record(
                "ssd_load_rejected",
                success=False,
                key_id=key_text,
                failure_code=failure_code,
                quarantined=quarantined,
            )
            return _LoadBlockOutcome(
                key_text=key_text,
                success=False,
                failure_code=failure_code,
                quarantined=quarantined,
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
        cancel_event: threading.Event,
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
        validation_completed_monotonic_ns: int | None = None
        cpu_commit_started_monotonic_ns: int | None = None
        cpu_commit_completed_monotonic_ns: int | None = None
        capture_stages = self._promotion_execution_funnel_enabled
        if failure is None:
            try:
                if capture_stages:
                    validation_completed_monotonic_ns = time.monotonic_ns()
                if cancel_event.is_set():
                    raise OSError(
                        errno.ECANCELED,
                        "SSD load canceled before commit",
                    )
                self._fault_injector.trigger("cancel_before_load_commit")
                commit_started = time.perf_counter_ns()
                if capture_stages:
                    cpu_commit_started_monotonic_ns = time.monotonic_ns()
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
                if capture_stages:
                    cpu_commit_completed_monotonic_ns = time.monotonic_ns()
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
                stage_timestamps_ns={
                    "validation_completed_monotonic_ns": validation_completed_monotonic_ns,
                    "cpu_commit_started_monotonic_ns": cpu_commit_started_monotonic_ns,
                    "cpu_commit_completed_monotonic_ns": cpu_commit_completed_monotonic_ns,
                } if capture_stages else None,
            )
        return _JobOutcome(
            success=True,
            attempted_blocks=len(job.keys),
            completed_blocks=len(job.keys),
            completed_bytes=len(job.keys) * self._block_size,
            completed_keys=tuple(_key_text(key) for key in job.keys),
            timings_us=timings_us,
            stage_timestamps_ns={
                "validation_completed_monotonic_ns": validation_completed_monotonic_ns,
                "cpu_commit_started_monotonic_ns": cpu_commit_started_monotonic_ns,
                "cpu_commit_completed_monotonic_ns": cpu_commit_completed_monotonic_ns,
            } if capture_stages else None,
        )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        capture_funnel = self._promotion_execution_funnel_enabled
        scan_cpu_ns = 0
        finished: list[JobResult] = []
        terminal: list[tuple[int, _PendingJob]] = []
        with self._lock:
            jobs_examined = len(self._jobs) if capture_funnel else 0
            if capture_funnel:
                list_started_ns = time.monotonic_ns()
                job_items = list(self._jobs.items())
                scan_cpu_ns += time.monotonic_ns() - list_started_ns
            else:
                job_items = list(self._jobs.items())
            for job_id, pending in job_items:
                if capture_funnel:
                    check_started_ns = time.monotonic_ns()
                    is_done = pending.future.done()
                    scan_cpu_ns += time.monotonic_ns() - check_started_ns
                else:
                    is_done = pending.future.done()
                if not is_done:
                    continue
                self._release_active_keys_locked(pending.active_keys)
                self._reserved_bytes = max(
                    0, self._reserved_bytes - pending.reservation
                )
                self._pending_read_bytes = max(
                    0, self._pending_read_bytes - pending.read_reservation
                )
                del self._jobs[job_id]
                terminal.append((job_id, pending))
        # Only snapshot creation and future.done checks are a possible
        # completion-queue saving. Lock wait, terminal resource release,
        # coordinator feedback and metrics writes are required work.
        for job_id, pending in terminal:
            try:
                outcome = pending.future.result()
            except Exception as exc:
                outcome = _JobOutcome(
                    success=False,
                    attempted_blocks=len(pending.keys),
                    failure_code=self._failure_code(exc),
                )
            finished.append(JobResult(job_id=job_id, success=outcome.success))
            latency_s = (
                time.monotonic_ns() - pending.start_ns
            ) / 1_000_000_000.0
            if self._coordinator is not None:
                completed = set(outcome.completed_keys) | set(
                    outcome.skipped_existing_keys
                )
                skipped = (
                    set(outcome.policy_skipped_keys)
                    | set(outcome.resource_skipped_keys)
                    | set(outcome.skipped_pending_keys)
                )
                resource_skipped = set(outcome.resource_skipped_keys)
                for key_id, key in pending.keys.items():
                    if pending.direction == "store" and key_id in resource_skipped:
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
                    worker_latency_us = outcome.timings_us.get("total_worker_us")
                    if (
                        not isinstance(worker_latency_us, (int, float))
                        or isinstance(worker_latency_us, bool)
                        or worker_latency_us < 0
                    ):
                        worker_latency_us = latency_s * 1_000_000.0
                    self._coordinator.record_ssd_latency(
                        pending.direction,
                        float(worker_latency_us),
                        blocks=outcome.completed_blocks,
                    )
                self._coordinator.update_ssd_stats(self.stats())
            self._metrics.record(
                f"ssd_{pending.direction}_complete",
                job_id=job_id,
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
                skipped_pending_key_ids=list(outcome.skipped_pending_keys),
                policy_skipped_key_ids=list(outcome.policy_skipped_keys),
                resource_skipped_key_ids=list(outcome.resource_skipped_keys),
                failure_code=outcome.failure_code,
                failed_key=outcome.failed_key,
                quarantined=outcome.quarantined,
                latency_s=latency_s,
                durability=self._persistence_mode,
                origin=pending.origin,
                **outcome.timings_us,
                **(
                    {
                        "validation_completed_monotonic_ns": (
                            outcome.stage_timestamps_ns or {}
                        ).get(
                            "validation_completed_monotonic_ns"
                        ),
                        "cpu_commit_started_monotonic_ns": (
                            outcome.stage_timestamps_ns or {}
                        ).get(
                            "cpu_commit_started_monotonic_ns"
                        ),
                        "cpu_commit_completed_monotonic_ns": (
                            outcome.stage_timestamps_ns or {}
                        ).get(
                            "cpu_commit_completed_monotonic_ns"
                        ),
                    }
                    if capture_funnel and pending.direction == "load"
                    else {}
                ),
            )
        if capture_funnel:
            with self._lock:
                self._completion_poll_calls += 1
                self._completion_poll_jobs_examined += jobs_examined
                self._completion_poll_completed_jobs += len(terminal)
                self._completion_poll_cpu_ns += scan_cpu_ns
            self._emit_completion_poll_snapshot_if_due(
                terminal_reclaimed=bool(terminal)
            )
        return finished

    def _completion_poll_snapshot_locked(
        self, *, snapshot_ns: int, final: bool
    ) -> dict[str, int | float | str | bool]:
        """Build one cumulative poll observation while holding ``_lock``."""
        observation_started_ns = self._completion_poll_observation_started_ns
        source_id = self._completion_poll_source_id
        if observation_started_ns is None or not source_id:
            raise RuntimeError("diagnostic poll observation is not initialized")
        self._completion_poll_snapshot_seq += 1
        self._completion_poll_last_snapshot_ns = snapshot_ns
        return {
            "source_id": source_id,
            "snapshot_seq": self._completion_poll_snapshot_seq,
            "observation_started_monotonic_ns": observation_started_ns,
            "snapshot_monotonic_ns": snapshot_ns,
            "calls": self._completion_poll_calls,
            "jobs_examined": self._completion_poll_jobs_examined,
            "completed_jobs": self._completion_poll_completed_jobs,
            "poll_cpu_us": self._completion_poll_cpu_ns / 1_000.0,
            "observation_elapsed_us": (
                snapshot_ns - observation_started_ns
            )
            / 1_000.0,
            "final": final,
        }

    def _emit_completion_poll_snapshot_if_due(
        self, *, terminal_reclaimed: bool
    ) -> None:
        """Persist a bounded diagnostic cumulative snapshot outside SSD lock."""
        if not self._promotion_execution_funnel_enabled:
            return
        # Sequence assignment and record order share this lock.  Do not write
        # telemetry while holding ``_lock``: metrics I/O must not extend the
        # SSD state-machine critical section.
        with self._completion_poll_emit_lock:
            snapshot: dict[str, int | float | str | bool] | None = None
            with self._lock:
                if self._completion_poll_summary_emitted:
                    return
                snapshot_ns = time.monotonic_ns()
                last_snapshot_ns = self._completion_poll_last_snapshot_ns
                if (
                    last_snapshot_ns is None
                    or snapshot_ns - last_snapshot_ns >= 250_000_000
                    or terminal_reclaimed
                ):
                    snapshot = self._completion_poll_snapshot_locked(
                        snapshot_ns=snapshot_ns,
                        final=False,
                    )
            if snapshot is not None:
                self._metrics.record(
                    "ssd_completion_poll_snapshot", success=True, **snapshot
                )

    def _emit_completion_poll_summary(self) -> None:
        """Emit one bounded aggregate after the final scheduler poll."""
        if not self._promotion_execution_funnel_enabled:
            return
        # Serialize final-summary emission with normal snapshots, but keep the
        # metrics write outside the main SSD lock for the same reason as above.
        with self._completion_poll_emit_lock:
            with self._lock:
                if self._completion_poll_summary_emitted:
                    return
                self._completion_poll_summary_emitted = True
                summary = self._completion_poll_snapshot_locked(
                    snapshot_ns=time.monotonic_ns(),
                    final=True,
                )
        self._metrics.record("ssd_completion_poll_summary", success=True, **summary)

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            count = len(self._catalog)
            pending_reads = self._pending_job_count_locked("load")
            pending_writes = self._pending_job_count_locked("store")
            active_read_refs = sum(
                len(pending.active_keys)
                for pending in self._jobs.values()
                if pending.direction == "load"
            )
            active_write_refs = sum(
                len(pending.active_keys)
                for pending in self._jobs.values()
                if pending.direction == "store"
            )
            active_read_keys = {
                key
                for pending in self._jobs.values()
                if pending.direction == "load"
                for key in pending.active_keys
            }
            active_write_keys = {
                key
                for pending in self._jobs.values()
                if pending.direction == "store"
                for key in pending.active_keys
            }
            queued_reads, queued_writes = self._executor.queue_sizes()
            return {
                "namespace": self._namespace_id,
                "blocks": count,
                "used_bytes": self._used_bytes(),
                "capacity_bytes": self._capacity_bytes,
                "capacity_blocks": self._capacity_blocks,
                "reserved_bytes": self._reserved_bytes,
                "pending_jobs": len(self._jobs),
                "pending_read_jobs": pending_reads,
                "max_pending_read_jobs": self._max_pending_read_jobs,
                "pending_read_bytes": self._pending_read_bytes,
                "max_pending_read_bytes": self._max_pending_read_bytes,
                "pending_write_jobs": pending_writes,
                "max_pending_write_jobs": self._max_pending_write_jobs,
                "pending_write_bytes": self._reserved_bytes,
                "max_pending_write_bytes": self._max_pending_write_bytes,
                "queued_read_blocks": queued_reads,
                "queued_write_blocks": queued_writes,
                "active_key_count": len(self._active_keys),
                "active_key_ref_count": sum(self._active_key_refs.values()),
                "active_read_key_count": len(active_read_keys),
                "active_read_ref_count": active_read_refs,
                "active_write_key_count": len(active_write_keys),
                "active_write_ref_count": active_write_refs,
                "diagnostic_receipt_count": len(self._diagnostic_receipts),
                "diagnostic_receipt_key_count": sum(
                    len(receipt.entries)
                    for receipt in self._diagnostic_receipts.values()
                ),
                "persistence_mode": self._persistence_mode,
                "backend": (
                    "run-slab-v1"
                    if self._run_slab_enabled
                    else "restart-object-v1"
                ),
                "run_slab_slots": (
                    self._run_slot_count if self._run_slab_enabled else 0
                ),
            }

    def shutdown(self) -> None:
        # A diagnostic queue barrier must never keep the executor alive during
        # normal runner cleanup or an interrupted gate.
        self._fault_injector.release_queue_saturation()
        with self._lock:
            diagnostic_receipts = tuple(self._diagnostic_receipts.values())
        for receipt in diagnostic_receipts:
            self.release_diagnostic_resident_receipt(
                receipt, reason="shutdown"
            )
        self._executor.shutdown(wait=True)
        list(self.get_finished_jobs())
        self._emit_completion_poll_summary()
        with self._lock:
            self._flush_accesses_locked()
            self._db.close()
            if self._run_slab_fd is not None:
                os.close(self._run_slab_fd)
                self._run_slab_fd = None
        self._metrics.flush()
