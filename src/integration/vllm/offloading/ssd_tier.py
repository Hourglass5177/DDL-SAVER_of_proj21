"""Run-scoped fixed-slot SSD staging tier for vLLM KV blocks."""

from __future__ import annotations

import os
import struct
import threading
import time
import zlib
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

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

from .codec import IdentityCodec
from .io_executor import CancelDisposition, DualPriorityBlockExecutor
from .metrics import OffloadMetrics

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

    from .policy import SAVERPolicyCoordinator


_SLOT_MAGIC = b"SVRSLAB1"
_SLOT_VERSION = 1
_MAX_KEY_BYTES = 32
_SLOT_HEADER = struct.Struct("<8sI32sIiII")
_IOV_MAX = int(os.sysconf("SC_IOV_MAX"))


def _key_parts(key: OffloadKey) -> tuple[bytes, int]:
    return bytes(get_offload_block_hash(key)), int(get_offload_group_idx(key))


def _key_text(key: OffloadKey) -> str:
    content_key, group = _key_parts(key)
    return f"{content_key.hex()}:g{group}"


@dataclass
class _CatalogEntry:
    slot: int


@dataclass(frozen=True)
class _SlotReservation:
    slots: list[int]
    evicted_key_ids: tuple[str, ...]
    leased_key_ids: tuple[str, ...] = ()
    leased_groups: tuple[
        tuple[tuple[str, ...], tuple[int, ...], int], ...
    ] = ()


@dataclass(frozen=True)
class _Outcome:
    success: bool
    attempted_blocks: int
    completed_keys: tuple[str, ...] = ()
    existing_keys: tuple[str, ...] = ()
    resource_skipped_keys: tuple[str, ...] = ()
    failure_code: str = ""
    failed_key: str = ""
    worker_us: float = 0.0

    @property
    def completed_blocks(self) -> int:
        return len(self.completed_keys)


@dataclass(frozen=True)
class _PendingJob:
    future: Future[_Outcome]
    keys: dict[str, OffloadKey]
    active_keys: frozenset[str]
    direction: str
    start_ns: int
    write_bytes: int = 0
    read_bytes: int = 0
    cancel_event: threading.Event | None = None
    origin: str = "unknown"
    reciprocal_pairs: tuple[
        tuple[tuple[str, ...], tuple[OffloadKey, ...], int], ...
    ] = ()


class SAVERSSDSecondaryTier(SecondaryTierManager):
    """Ephemeral SSD cache with complete-block publication and staged loads."""

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str = "saver_ssd",
        *,
        root_dir: str,
        capacity_bytes: int,
        n_read_threads: int = 0,
        n_write_threads: int = 0,
        max_pending_jobs: int | None = None,
        max_pending_read_jobs: int | None = None,
        max_pending_write_jobs: int | None = None,
        max_pending_write_bytes: int | None = None,
        coordinator: "SAVERPolicyCoordinator | None" = None,
    ) -> None:
        super().__init__(offloading_spec, primary_kv_view, tier_type)
        self._primary_bytes = primary_kv_view.cast("B")
        self._block_size = int(primary_kv_view.shape[1])
        self._slot_size = _SLOT_HEADER.size + self._block_size
        self._capacity_bytes = int(capacity_bytes)
        self._slot_count = self._capacity_bytes // self._slot_size
        if self._slot_count < 1:
            raise ValueError("SSD capacity cannot hold one KV block")

        extra = getattr(offloading_spec, "extra_config", {})
        cpu_count = os.cpu_count() or 1
        read_threads = int(n_read_threads) or max(2, min(8, cpu_count // 3))
        write_threads = int(n_write_threads) or max(1, min(4, cpu_count // 6))
        shared_limit = int(max_pending_jobs) if max_pending_jobs is not None else None
        self._max_pending_read_jobs = max(
            1,
            int(max_pending_read_jobs or shared_limit or 2 * read_threads),
        )
        self._max_pending_write_jobs = max(
            1,
            int(max_pending_write_jobs or shared_limit or 2 * write_threads),
        )
        self._max_pending_read_bytes = max(
            self._block_size,
            int(
                extra.get(
                    "ssd_max_pending_read_bytes",
                    max(self._block_size, len(self._primary_bytes)),
                )
            ),
        )
        self._max_pending_write_bytes = max(
            self._slot_size,
            int(
                max_pending_write_bytes
                if max_pending_write_bytes is not None
                else self._slot_size * len(primary_kv_view)
            ),
        )
        self._io_stripe_bytes = max(
            self._slot_size,
            int(extra.get("ssd_io_stripe_bytes", 8 * 1024 * 1024)),
        )
        self._coordinator = coordinator
        self._codec = IdentityCodec()
        self._metrics = OffloadMetrics(
            str(extra.get("metrics_dir", Path(root_dir) / "metrics")),
            str(extra.get("metrics_run_id", "unscoped")),
            "scheduler",
        )

        root = Path(root_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self._slab_path = root / f"run-slab-{os.getpid()}-{id(self):x}.bin"
        self._slab_fd = os.open(
            self._slab_path,
            os.O_CREAT | os.O_EXCL | os.O_RDWR,
            0o600,
        )
        os.ftruncate(self._slab_fd, self._slot_count * self._slot_size)

        self._lock = threading.RLock()
        self._catalog: OrderedDict[str, _CatalogEntry] = OrderedDict()
        self._free_slots: deque[int] = deque(range(self._slot_count))
        self._promotion_ssd_leases: OrderedDict[bytes, tuple[str, ...]] = (
            OrderedDict()
        )
        self._promotion_ssd_lease_by_key: dict[str, bytes] = {}
        self._retired_slots: dict[str, int] = {}
        self._active_key_refs: dict[str, int] = {}
        self._jobs: dict[int, _PendingJob] = {}
        self._pending_write_bytes = 0
        self._pending_read_bytes = 0
        self._executor = DualPriorityBlockExecutor(
            read_workers=read_threads,
            write_workers=write_threads,
            max_queued_tasks=max(
                8,
                self._max_pending_read_jobs + self._max_pending_write_jobs,
                (len(self._primary_bytes) + self._io_stripe_bytes - 1)
                // self._io_stripe_bytes,
            ),
        )
        self._closed = False
        if self._coordinator is not None:
            self._coordinator.update_ssd_stats(self.stats())

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        del req_context
        return RequestOffloadingContext()

    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext | None = None,
    ) -> bool | None:
        del req_context
        key_id = _key_text(key)
        with self._lock:
            resident = key_id in self._catalog
            if resident:
                self._discard_promotion_ssd_lease_locked(key_id)
                self._catalog.move_to_end(key_id)
        if self._coordinator is not None:
            if resident:
                self._coordinator.observe_ssd_resident(key)
            else:
                self._coordinator.mark_ssd_absent(key)
        return resident

    def lookup_for_plan(
        self,
        key: OffloadKey,
        req_context: ReqContext | None = None,
    ) -> bool | None:
        return self.lookup(key, req_context)

    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        del req_context
        with self._lock:
            for key in keys:
                key_id = _key_text(key)
                if key_id in self._catalog:
                    self._discard_promotion_ssd_lease_locked(key_id)
                    self._catalog.move_to_end(key_id)

    def mark_promoted_groups_reclaimable(
        self,
        groups: Iterable[Iterable[OffloadKey]],
    ) -> tuple[OffloadKey, ...]:
        if self._coordinator is None:
            return ()
        marked: list[OffloadKey] = []
        expected_groups = self._coordinator.expected_kv_groups
        with self._lock:
            for group in groups:
                keys = tuple(group)
                key_ids = tuple(_key_text(key) for key in keys)
                key_parts = tuple(_key_parts(key) for key in keys)
                content_key = key_parts[0][0] if key_parts else b""
                if (
                    len(keys) != expected_groups
                    or {part[1] for part in key_parts}
                    != set(range(expected_groups))
                    or any(part[0] != content_key for part in key_parts)
                    or content_key in self._promotion_ssd_leases
                    or any(key_id not in self._catalog for key_id in key_ids)
                    or any(
                        not self._coordinator.cpu_is_ready_by_id(key_id)
                        for key_id in key_ids
                    )
                ):
                    continue
                self._promotion_ssd_leases[content_key] = key_ids
                for key_id in key_ids:
                    self._promotion_ssd_lease_by_key[key_id] = content_key
                marked.extend(keys)
        return tuple(marked)

    def _discard_promotion_ssd_lease_locked(self, key_id: str) -> None:
        content_key = self._promotion_ssd_lease_by_key.pop(key_id, None)
        if content_key is None:
            return
        lease = self._promotion_ssd_leases.pop(content_key)
        for lease_key_id in lease:
            self._promotion_ssd_lease_by_key.pop(lease_key_id, None)

    def _hold_keys_locked(self, keys: Iterable[str]) -> None:
        for key in keys:
            self._active_key_refs[key] = self._active_key_refs.get(key, 0) + 1

    def _release_keys_locked(self, keys: Iterable[str]) -> None:
        for key in keys:
            remaining = self._active_key_refs[key] - 1
            if remaining:
                self._active_key_refs[key] = remaining
                continue
            del self._active_key_refs[key]
            retired = self._retired_slots.pop(key, None)
            if retired is not None:
                self._free_slots.append(retired)

    def _reserve_slots_locked(
        self,
        count: int,
        protected: set[str],
    ) -> _SlotReservation | None:
        needed = count - len(self._free_slots)
        native_victims: list[tuple[str, int]] = []
        if needed > 0:
            for key_id, entry in self._catalog.items():
                if key_id in protected or key_id in self._active_key_refs:
                    continue
                native_victims.append((key_id, entry.slot))
                if len(native_victims) == needed:
                    break
            if len(native_victims) != needed:
                return None

            leased_key_ids: list[str] = []
            leased_groups: list[tuple[tuple[str, ...], int]] = []
            alternate_leased_key_ids: list[str] = []
            avoided_native: list[tuple[str, int]] = []
            if self._coordinator is not None and self._promotion_ssd_leases:
                native_key_ids = {key_id for key_id, _slot in native_victims}
                intersecting_leases: list[tuple[bytes, tuple[str, ...]]] = []
                for content_key, lease in self._promotion_ssd_leases.items():
                    overlap = sum(key_id in native_key_ids for key_id in lease)
                    if not overlap:
                        continue
                    if overlap != len(lease):
                        return None
                    intersecting_leases.append((content_key, lease))
                    if all(
                        self._coordinator.cpu_is_ready_by_id(key_id)
                        for key_id in lease
                    ):
                        leased_key_ids.extend(lease)
                        leased_groups.append((lease, 0))
                for content_key, lease in intersecting_leases:
                    self._promotion_ssd_leases.pop(content_key)
                    for key_id in lease:
                        self._promotion_ssd_lease_by_key.pop(key_id, None)

                ssd_only_native = [
                    victim
                    for victim in native_victims
                    if not self._coordinator.cpu_is_ready_by_id(victim[0])
                ]
                selected_content_keys: list[bytes] = []
                for content_key, lease in self._promotion_ssd_leases.items():
                    if len(avoided_native) == len(ssd_only_native):
                        break
                    if (
                        len(lease) > len(ssd_only_native) - len(avoided_native)
                        or any(key_id in protected for key_id in lease)
                        or any(key_id in self._active_key_refs for key_id in lease)
                        or any(key_id in native_key_ids for key_id in lease)
                        or any(
                            not self._coordinator.cpu_is_ready_by_id(key_id)
                            for key_id in lease
                        )
                    ):
                        continue
                    begin = len(avoided_native)
                    avoided_native.extend(
                        ssd_only_native[begin : begin + len(lease)]
                    )
                    selected_content_keys.append(content_key)
                    alternate_leased_key_ids.extend(lease)
                    leased_groups.append((lease, len(lease)))
                for content_key in selected_content_keys:
                    lease = self._promotion_ssd_leases.pop(content_key)
                    for key_id in lease:
                        self._promotion_ssd_lease_by_key.pop(key_id, None)
                leased_key_ids.extend(alternate_leased_key_ids)
            else:
                avoided_native = []
                leased_key_ids = []
                alternate_leased_key_ids = []
                leased_groups = []

            avoided_ids = {key_id for key_id, _slot in avoided_native}
            victims = [
                victim
                for victim in native_victims
                if victim[0] not in avoided_ids
            ]
            victims.extend(
                (key_id, self._catalog[key_id].slot)
                for key_id in alternate_leased_key_ids
            )
            leased_group_slots = tuple(
                (
                    lease,
                    tuple(self._catalog[key_id].slot for key_id in lease),
                    union_gain,
                )
                for lease, union_gain in leased_groups
            )
            for key_id, slot in victims:
                self._discard_promotion_ssd_lease_locked(key_id)
                del self._catalog[key_id]
                self._free_slots.append(slot)
        else:
            victims = []
            leased_key_ids = []
            leased_group_slots = ()
        slots = [self._free_slots.popleft() for _ in range(count)]
        return _SlotReservation(
            slots,
            tuple(key_id for key_id, _slot in victims),
            tuple(leased_key_ids),
            leased_group_slots,
        )

    @staticmethod
    def _advance_iov(views: list[memoryview], count: int) -> None:
        while count >= len(views[0]):
            count -= len(views[0])
            views.pop(0).release()
            if not views:
                return
        if count:
            first = views[0]
            views[0] = first[count:]
            first.release()

    @classmethod
    def _pwritev_all(
        cls,
        fd: int,
        buffers: list[bytes | bytearray | memoryview],
        offset: int,
    ) -> None:
        views = [memoryview(buffer) for buffer in buffers]
        try:
            while views:
                count = os.pwritev(fd, views, offset)
                if count == 0:
                    raise OSError("short SSD write")
                offset += count
                cls._advance_iov(views, count)
        finally:
            for view in views:
                view.release()

    @classmethod
    def _preadv_exact(
        cls,
        fd: int,
        buffers: list[bytearray | memoryview],
        offset: int,
    ) -> None:
        views = [memoryview(buffer) for buffer in buffers]
        try:
            while views:
                count = os.preadv(fd, views, offset)
                if count == 0:
                    raise OSError("short SSD read")
                offset += count
                cls._advance_iov(views, count)
        finally:
            for view in views:
                view.release()

    @staticmethod
    def _slot_runs(
        items: tuple[Any, ...],
        *,
        slot_index: int,
    ) -> list[tuple[Any, ...]]:
        max_blocks = max(1, _IOV_MAX // 2)
        ordered = sorted(items, key=lambda item: item[slot_index])
        runs: list[tuple[Any, ...]] = []
        start = 0
        for index in range(1, len(ordered)):
            contiguous = (
                ordered[index][slot_index] == ordered[index - 1][slot_index] + 1
            )
            if contiguous and index - start < max_blocks:
                continue
            runs.append(tuple(ordered[start:index]))
            start = index
        if ordered:
            runs.append(tuple(ordered[start:]))
        return runs

    def _header(self, key: OffloadKey, payload: bytes | memoryview) -> bytes:
        content_key, group = _key_parts(key)
        if len(content_key) > _MAX_KEY_BYTES:
            raise ValueError("vLLM content key exceeds SSD slot header")
        return _SLOT_HEADER.pack(
            _SLOT_MAGIC,
            _SLOT_VERSION,
            content_key.ljust(_MAX_KEY_BYTES, b"\0"),
            len(content_key),
            group,
            zlib.crc32(payload) & 0xFFFFFFFF,
            len(payload),
        )

    def _stripe_assignments(self, items: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        blocks_per_stripe = max(1, self._io_stripe_bytes // self._slot_size)
        return [
            items[index : index + blocks_per_stripe]
            for index in range(0, len(items), blocks_per_stripe)
        ]

    @staticmethod
    def _combine_futures(
        futures: list[Future[Any]],
        finalize: Callable[[list[Any]], _Outcome],
    ) -> Future[_Outcome]:
        combined: Future[_Outcome] = Future()
        results: list[Any] = [None] * len(futures)
        remaining = len(futures)
        lock = threading.Lock()

        def done(index: int, future: Future[Any]) -> None:
            nonlocal remaining
            try:
                result: Any = future.result()
            except BaseException as exc:
                result = exc
            with lock:
                results[index] = result
                remaining -= 1
                finished = remaining == 0
            if finished:
                try:
                    combined.set_result(finalize(results))
                except BaseException as exc:
                    combined.set_exception(exc)

        for index, future in enumerate(futures):
            future.add_done_callback(lambda item, index=index: done(index, item))
        return combined

    def _store_stripe(
        self,
        assignments: tuple[tuple[OffloadKey, int, int], ...],
    ) -> _Outcome:
        started = time.perf_counter_ns()
        try:
            for run in self._slot_runs(assignments, slot_index=2):
                buffers: list[bytes | bytearray | memoryview] = []
                payload_views: list[memoryview] = []
                try:
                    for key, block_id, _slot in run:
                        offset = block_id * self._block_size
                        payload = memoryview(
                            self._codec.encode(
                                self._primary_bytes[
                                    offset : offset + self._block_size
                                ]
                            )
                        )
                        payload_views.append(payload)
                        buffers.extend((self._header(key, payload), payload))
                    self._pwritev_all(
                        self._slab_fd,
                        buffers,
                        run[0][2] * self._slot_size,
                    )
                finally:
                    for payload in payload_views:
                        payload.release()
        except Exception as exc:
            return _Outcome(
                False,
                len(assignments),
                failure_code=type(exc).__name__.lower(),
                worker_us=(time.perf_counter_ns() - started) / 1_000.0,
            )
        return _Outcome(
            True,
            len(assignments),
            completed_keys=tuple(
                _key_text(key) for key, _block, _slot in assignments
            ),
            worker_us=(time.perf_counter_ns() - started) / 1_000.0,
        )

    def _finish_store_stripes(
        self,
        results: list[Any],
        assignments: tuple[tuple[OffloadKey, int, int], ...],
        existing: tuple[str, ...],
    ) -> _Outcome:
        failure = next(
            (
                result
                for result in results
                if not isinstance(result, _Outcome) or not result.success
            ),
            None,
        )
        worker_us = max(
            (result.worker_us for result in results if isinstance(result, _Outcome)),
            default=0.0,
        )
        if failure is not None:
            with self._lock:
                self._free_slots.extend(slot for _key, _block, slot in assignments)
            return _Outcome(
                False,
                len(assignments),
                existing_keys=existing,
                failure_code=(
                    failure.failure_code
                    if isinstance(failure, _Outcome)
                    else type(failure).__name__.lower()
                ),
                failed_key=(failure.failed_key if isinstance(failure, _Outcome) else ""),
                worker_us=worker_us,
            )
        completed = tuple(_key_text(key) for key, _block, _slot in assignments)
        with self._lock:
            for key_id, (_key, _block, slot) in zip(completed, assignments):
                self._catalog[key_id] = _CatalogEntry(slot)
                self._catalog.move_to_end(key_id)
        return _Outcome(
            True,
            len(assignments),
            completed_keys=completed,
            existing_keys=existing,
            worker_us=worker_us,
        )

    @staticmethod
    def _terminal_future(outcome: _Outcome) -> Future[_Outcome]:
        future: Future[_Outcome] = Future()
        future.set_result(outcome)
        return future

    @staticmethod
    def _job_origin(job: JobMetadata, direction: str) -> str:
        if direction == "load":
            return "promotion_load" if job.is_promotion else "secondary_load"
        if job.req_context.req_id == "__saver_deferred_backing__":
            return "deferred_backing"
        return "foreground_store"

    def submit_store(self, job_metadata: JobMetadata) -> None:
        keys = list(job_metadata.keys)
        key_map = {_key_text(key): key for key in keys}
        now_ns = time.monotonic_ns()
        with self._lock:
            existing = tuple(key_id for key_id in key_map if key_id in self._catalog)
            new = [
                (index, key)
                for index, key in enumerate(keys)
                if _key_text(key) not in self._catalog
                and _key_text(key) not in self._active_key_refs
            ]
            required_bytes = len(new) * self._slot_size
            over_budget = (
                sum(job.direction == "store" for job in self._jobs.values())
                >= self._max_pending_write_jobs
                or self._pending_write_bytes + required_bytes
                > self._max_pending_write_bytes
                or not self._executor.can_submit(
                    len(self._stripe_assignments(tuple(new)))
                )
            )
            reservation = None if over_budget else self._reserve_slots_locked(
                len(new), set(key_map)
            )
            reciprocal_pairs: tuple[
                tuple[tuple[str, ...], tuple[OffloadKey, ...], int], ...
            ] = ()
            if not new:
                future = self._terminal_future(
                    _Outcome(True, len(keys), existing_keys=existing)
                )
                active = frozenset()
                required_bytes = 0
            elif reservation is None:
                skipped = tuple(_key_text(key) for _index, key in new)
                future = self._terminal_future(
                    _Outcome(
                        True,
                        len(keys),
                        existing_keys=existing,
                        resource_skipped_keys=skipped,
                        failure_code="write_backpressure",
                    )
                )
                active = frozenset()
                required_bytes = 0
            else:
                slots = reservation.slots
                assignments = tuple(
                    (key, int(job_metadata.block_ids[index]), slot)
                    for (index, key), slot in zip(new, slots)
                )
                assignment_by_slot = {
                    slot: key for key, _block_id, slot in assignments
                }
                paired: list[
                    tuple[tuple[str, ...], tuple[OffloadKey, ...], int]
                ] = []
                expected_groups = (
                    self._coordinator.expected_kv_groups
                    if self._coordinator is not None
                    else 0
                )
                for lease, lease_slots, union_gain in reservation.leased_groups:
                    victims = tuple(
                        sorted(
                            (assignment_by_slot[slot] for slot in lease_slots),
                            key=get_offload_group_idx,
                        )
                    )
                    if (
                        len(victims) == expected_groups
                        and len({_key_parts(key)[0] for key in victims}) == 1
                        and {_key_parts(key)[1] for key in victims}
                        == set(range(expected_groups))
                    ):
                        paired.append((lease, victims, union_gain))
                reciprocal_pairs = tuple(paired)
                active = frozenset(_key_text(key) for _index, key in new)
                self._hold_keys_locked(active)
                self._pending_write_bytes += required_bytes
                if self._coordinator is not None:
                    for _index, key in new:
                        self._coordinator.mark_ssd_pending(key)
                    leased = set(reservation.leased_key_ids)
                    for key_id in reservation.evicted_key_ids:
                        if key_id in leased:
                            self._coordinator.mark_ssd_lease_consumed_by_id(key_id)
                        else:
                            self._coordinator.mark_ssd_absent_by_id(key_id)
                    paired_lease_ids = {
                        key_id
                        for lease, _victims, _gain in reciprocal_pairs
                        for key_id in lease
                    }
                    self._coordinator.discard_pending_reciprocal_by_id(
                        key_id
                        for key_id in reservation.leased_key_ids
                        if key_id not in paired_lease_ids
                    )
                    for _lease, victims, _gain in reciprocal_pairs:
                        self._coordinator.register_pending_reciprocal(victims)
                if reservation.leased_key_ids:
                    self._metrics.record(
                        "promotion_reciprocal_lease_selected",
                        success=True,
                        job_id=job_metadata.job_id,
                        leased_blocks=len(reservation.leased_key_ids),
                        key_ids=list(reservation.leased_key_ids),
                    )
                try:
                    stripe_futures = self._executor.submit_batch(
                        "store",
                        [
                            (self._store_stripe, (stripe,))
                            for stripe in self._stripe_assignments(assignments)
                        ],
                        job_id=job_metadata.job_id,
                    )
                    future = self._combine_futures(
                        stripe_futures,
                        lambda results: self._finish_store_stripes(
                            results, assignments, existing
                        ),
                    )
                except Exception:
                    self._release_keys_locked(active)
                    self._pending_write_bytes -= required_bytes
                    self._free_slots.extend(slots)
                    active = frozenset()
                    required_bytes = 0
                    future = self._terminal_future(
                        _Outcome(
                            True,
                            len(keys),
                            existing_keys=existing,
                            resource_skipped_keys=tuple(
                                _key_text(key) for _index, key in new
                            ),
                            failure_code="write_backpressure",
                        )
                    )
            self._jobs[job_metadata.job_id] = _PendingJob(
                future,
                key_map,
                active,
                "store",
                now_ns,
                write_bytes=required_bytes,
                origin=self._job_origin(job_metadata, "store"),
                reciprocal_pairs=reciprocal_pairs,
            )

    def _retire_corrupt_key(self, key_id: str) -> None:
        with self._lock:
            entry = self._catalog.pop(key_id, None)
            if entry is None:
                return
            self._discard_promotion_ssd_lease_locked(key_id)
            if key_id in self._active_key_refs:
                self._retired_slots[key_id] = entry.slot
            else:
                self._free_slots.append(entry.slot)
            if self._coordinator is not None:
                self._coordinator.mark_ssd_absent_by_id(key_id)

    def _load_stripe(
        self,
        items: tuple[tuple[int, OffloadKey, int, int], ...],
        staging: bytearray,
        cancel_event: threading.Event,
    ) -> _Outcome:
        started = time.perf_counter_ns()
        failed_key = ""
        try:
            if cancel_event.is_set():
                raise CancelledError()
            staging_view = memoryview(staging)
            try:
                for run in self._slot_runs(items, slot_index=3):
                    headers = [bytearray(_SLOT_HEADER.size) for _item in run]
                    payload_views = [
                        staging_view[
                            index * self._block_size : (index + 1) * self._block_size
                        ]
                        for index, _key, _block_id, _slot in run
                    ]
                    buffers: list[bytearray | memoryview] = []
                    for header, payload in zip(headers, payload_views):
                        buffers.extend((header, payload))
                    try:
                        self._preadv_exact(
                            self._slab_fd,
                            buffers,
                            run[0][3] * self._slot_size,
                        )
                        for (
                            _index,
                            key,
                            _block_id,
                            _slot,
                        ), header, payload in zip(run, headers, payload_views):
                            failed_key = _key_text(key)
                            (
                                magic,
                                version,
                                stored_key,
                                key_len,
                                group,
                                checksum,
                                size,
                            ) = _SLOT_HEADER.unpack(header)
                            content_key, expected_group = _key_parts(key)
                            if (
                                magic != _SLOT_MAGIC
                                or version != _SLOT_VERSION
                                or stored_key[:key_len] != content_key
                                or group != expected_group
                                or size != self._block_size
                                or zlib.crc32(payload) & 0xFFFFFFFF != checksum
                            ):
                                raise ValueError("SSD slot validation failed")
                            decoded = self._codec.decode(
                                payload,
                                logical_size=self._block_size,
                            )
                            if decoded is not payload:
                                payload[:] = decoded
                    finally:
                        for payload in payload_views:
                            payload.release()
            finally:
                staging_view.release()
        except CancelledError:
            return _Outcome(
                False,
                len(items),
                failure_code="canceled",
                worker_us=(time.perf_counter_ns() - started) / 1_000.0,
            )
        except Exception as exc:
            if failed_key:
                self._retire_corrupt_key(failed_key)
            return _Outcome(
                False,
                len(items),
                failure_code=type(exc).__name__.lower(),
                failed_key=failed_key,
                worker_us=(time.perf_counter_ns() - started) / 1_000.0,
            )
        return _Outcome(
            True,
            len(items),
            completed_keys=tuple(
                _key_text(key) for _index, key, _block, _slot in items
            ),
            worker_us=(time.perf_counter_ns() - started) / 1_000.0,
        )

    def _finish_load_stripes(
        self,
        results: list[Any],
        items: tuple[tuple[int, OffloadKey, int, int], ...],
        staging: bytearray,
        cancel_event: threading.Event,
    ) -> _Outcome:
        failure = next(
            (
                result
                for result in results
                if not isinstance(result, _Outcome) or not result.success
            ),
            None,
        )
        worker_us = max(
            (result.worker_us for result in results if isinstance(result, _Outcome)),
            default=0.0,
        )
        if cancel_event.is_set() and failure is None:
            failure = CancelledError()
        if failure is not None:
            return _Outcome(
                False,
                len(items),
                failure_code=(
                    failure.failure_code
                    if isinstance(failure, _Outcome)
                    else "canceled"
                    if isinstance(failure, CancelledError)
                    else type(failure).__name__.lower()
                ),
                failed_key=(failure.failed_key if isinstance(failure, _Outcome) else ""),
                worker_us=worker_us,
            )
        staging_view = memoryview(staging)
        try:
            for index, _key, block_id, _slot in items:
                begin = index * self._block_size
                destination = block_id * self._block_size
                self._primary_bytes[
                    destination : destination + self._block_size
                ] = staging_view[begin : begin + self._block_size]
        finally:
            staging_view.release()
        return _Outcome(
            True,
            len(items),
            completed_keys=tuple(
                _key_text(key) for _index, key, _block, _slot in items
            ),
            worker_us=worker_us,
        )

    def submit_load(self, job_metadata: JobMetadata) -> None:
        keys = list(job_metadata.keys)
        key_map = {_key_text(key): key for key in keys}
        key_ids = frozenset(key_map)
        read_bytes = len(keys) * self._block_size
        now_ns = time.monotonic_ns()
        with self._lock:
            missing = tuple(key_id for key_id in key_ids if key_id not in self._catalog)
            over_budget = (
                sum(job.direction == "load" for job in self._jobs.values())
                >= self._max_pending_read_jobs
                or self._pending_read_bytes + read_bytes > self._max_pending_read_bytes
                or not self._executor.can_submit(
                    len(self._stripe_assignments(tuple(keys)))
                )
            )
            if missing or over_budget:
                future = self._terminal_future(
                    _Outcome(
                        False,
                        len(keys),
                        failure_code="index_miss" if missing else "read_backpressure",
                        failed_key=missing[0] if missing else "",
                    )
                )
                active = frozenset()
                read_bytes = 0
                cancel_event = None
            else:
                items = tuple(
                    (
                        index,
                        key,
                        int(block_id),
                        self._catalog[_key_text(key)].slot,
                    )
                    for index, (key, block_id) in enumerate(
                        zip(keys, job_metadata.block_ids)
                    )
                )
                for key_id in key_ids:
                    self._catalog.move_to_end(key_id)
                active = key_ids
                self._hold_keys_locked(active)
                self._pending_read_bytes += read_bytes
                cancel_event = threading.Event()
                staging = bytearray(read_bytes)
                try:
                    stripe_futures = self._executor.submit_batch(
                        "load",
                        [
                            (self._load_stripe, (stripe, staging, cancel_event))
                            for stripe in self._stripe_assignments(items)
                        ],
                        job_id=job_metadata.job_id,
                    )
                    future = self._combine_futures(
                        stripe_futures,
                        lambda results: self._finish_load_stripes(
                            results, items, staging, cancel_event
                        ),
                    )
                except Exception:
                    self._release_keys_locked(active)
                    self._pending_read_bytes -= read_bytes
                    active = frozenset()
                    read_bytes = 0
                    cancel_event = None
                    future = self._terminal_future(
                        _Outcome(False, len(keys), failure_code="read_backpressure")
                    )
            self._jobs[job_metadata.job_id] = _PendingJob(
                future,
                key_map,
                active,
                "load",
                now_ns,
                read_bytes=read_bytes,
                cancel_event=cancel_event,
                origin=self._job_origin(job_metadata, "load"),
            )

    def cancel_load(self, job_id: int) -> CancelDisposition:
        with self._lock:
            pending = self._jobs.get(job_id)
            if pending is None or pending.direction != "load":
                return CancelDisposition.NOT_FOUND
            if pending.cancel_event is not None:
                pending.cancel_event.set()
        return self._executor.cancel(job_id)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        terminal: list[tuple[int, _PendingJob]] = []
        with self._lock:
            for job_id, pending in tuple(self._jobs.items()):
                if not pending.future.done():
                    continue
                del self._jobs[job_id]
                self._release_keys_locked(pending.active_keys)
                self._pending_write_bytes -= pending.write_bytes
                self._pending_read_bytes -= pending.read_bytes
                terminal.append((job_id, pending))

        finished: list[JobResult] = []
        for job_id, pending in terminal:
            try:
                outcome = pending.future.result()
            except (CancelledError, Exception) as exc:
                outcome = _Outcome(
                    False,
                    len(pending.keys),
                    failure_code=(
                        "canceled"
                        if isinstance(exc, CancelledError)
                        else type(exc).__name__.lower()
                    ),
                )
            finished.append(JobResult(job_id=job_id, success=outcome.success))
            if self._coordinator is not None:
                if pending.direction == "store":
                    completed = set(outcome.completed_keys) | set(outcome.existing_keys)
                    skipped = set(outcome.resource_skipped_keys)
                    for key_id, key in pending.keys.items():
                        if key_id in skipped:
                            self._coordinator.mark_ssd_skipped(
                                key, reason=outcome.failure_code
                            )
                        else:
                            self._coordinator.mark_ssd_result(
                                key, success=key_id in completed
                            )
                    reciprocal_ready = bool(
                        outcome.success
                        and not skipped
                        and all(
                            _key_text(key) in completed
                            for _lease, victims, _gain in pending.reciprocal_pairs
                            for key in victims
                        )
                    )
                    for lease, victims, union_gain in pending.reciprocal_pairs:
                        pending_fresh = (
                            self._coordinator.consume_pending_reciprocal(victims)
                        )
                        if reciprocal_ready and pending_fresh:
                            self._coordinator.publish_reciprocal_pair_by_id(
                                lease,
                                victims,
                                union_gain,
                            )
                else:
                    self._coordinator.mark_load_result(
                        pending.keys.values(), success=outcome.success
                    )
                if outcome.success and outcome.completed_blocks:
                    self._coordinator.record_ssd_latency(
                        pending.direction,
                        outcome.worker_us,
                        blocks=outcome.completed_blocks,
                    )
                self._coordinator.update_ssd_stats(self.stats())
            completed_bytes = outcome.completed_blocks * self._block_size
            self._metrics.record(
                f"ssd_{pending.direction}_complete",
                job_id=job_id,
                success=outcome.success,
                attempted_blocks=outcome.attempted_blocks,
                completed_blocks=outcome.completed_blocks,
                blocks=outcome.completed_blocks,
                bytes=completed_bytes,
                completed_bytes=completed_bytes,
                key_ids=sorted(pending.keys),
                attempted_key_ids=sorted(pending.keys),
                completed_key_ids=list(outcome.completed_keys),
                skipped_existing_key_ids=list(outcome.existing_keys),
                resource_skipped_key_ids=list(outcome.resource_skipped_keys),
                failure_code=outcome.failure_code,
                failed_key=outcome.failed_key,
                latency_s=(time.monotonic_ns() - pending.start_ns) / 1e9,
                total_worker_us=outcome.worker_us,
                durability="run",
                origin=pending.origin,
            )
        return finished

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            pending_reads = [
                job for job in self._jobs.values() if job.direction == "load"
            ]
            pending_writes = [
                job for job in self._jobs.values() if job.direction == "store"
            ]
            queued_reads, queued_writes = self._executor.queue_sizes()
            return {
                "blocks": len(self._catalog),
                "used_bytes": len(self._catalog) * self._slot_size,
                "capacity_bytes": self._capacity_bytes,
                "capacity_blocks": self._slot_count,
                "pending_jobs": len(self._jobs),
                "pending_read_jobs": len(pending_reads),
                "max_pending_read_jobs": self._max_pending_read_jobs,
                "pending_read_bytes": self._pending_read_bytes,
                "max_pending_read_bytes": self._max_pending_read_bytes,
                "pending_write_jobs": len(pending_writes),
                "max_pending_write_jobs": self._max_pending_write_jobs,
                "pending_write_bytes": self._pending_write_bytes,
                "max_pending_write_bytes": self._max_pending_write_bytes,
                "queued_read_blocks": queued_reads,
                "queued_write_blocks": queued_writes,
                "active_key_count": len(self._active_key_refs),
                "active_key_ref_count": sum(self._active_key_refs.values()),
                "active_read_key_count": len(
                    {key for job in pending_reads for key in job.active_keys}
                ),
                "active_read_ref_count": sum(
                    len(job.active_keys) for job in pending_reads
                ),
                "active_write_key_count": len(
                    {key for job in pending_writes for key in job.active_keys}
                ),
                "active_write_ref_count": sum(
                    len(job.active_keys) for job in pending_writes
                ),
                "persistence_mode": "run",
                "backend": "run-slab-v1",
                "run_slab_slots": self._slot_count,
            }

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            for pending in self._jobs.values():
                if pending.cancel_event is not None:
                    pending.cancel_event.set()
        self._executor.shutdown(wait=True)
        list(self.get_finished_jobs())
        os.close(self._slab_fd)
        self._slab_path.unlink(missing_ok=True)
        self._metrics.flush()
