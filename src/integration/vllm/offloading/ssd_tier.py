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
class _ResidentGroup:
    key_ids: tuple[str, ...]
    parent_id: bytes | None


@dataclass(frozen=True)
class _StoreGroup:
    content_id: bytes
    parent_id: bytes | None
    key_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Outcome:
    success: bool
    attempted_blocks: int
    completed_keys: tuple[str, ...] = ()
    existing_keys: tuple[str, ...] = ()
    resource_skipped_keys: tuple[str, ...] = ()
    frontier_deferred_keys: tuple[str, ...] = ()
    failure_code: str = ""
    failed_key: str = ""
    worker_us: float = 0.0
    closed_appended_blocks: int = 0
    closed_appended_groups: int = 0
    parent_missing_skipped_blocks: int = 0
    parent_missing_skipped_groups: int = 0
    leaf_victim_blocks: int = 0
    leaf_victim_groups: int = 0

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
        self._resident_groups: dict[bytes, _ResidentGroup] = {}
        self._resident_child_counts: dict[bytes, int] = {}
        self._leaf_groups: OrderedDict[bytes, None] = OrderedDict()
        self._free_slots: deque[int] = deque(range(self._slot_count))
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
                    self._catalog.move_to_end(key_id)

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
    ) -> tuple[list[int], tuple[str, ...], int] | None:
        needed = count - len(self._free_slots)
        victims: list[tuple[str, int]] = []
        victim_groups = 0
        if needed > 0:
            if self._frontier_enabled():
                selected_groups = self._select_leaf_victims_locked(
                    needed,
                    protected,
                )
                if selected_groups is None:
                    return None
                victim_groups = len(selected_groups)
                for content_id in selected_groups:
                    victims.extend(self._remove_leaf_group_locked(content_id))
            else:
                for key_id, entry in self._catalog.items():
                    if key_id in protected or key_id in self._active_key_refs:
                        continue
                    victims.append((key_id, entry.slot))
                    if len(victims) == needed:
                        break
            if len(victims) < needed:
                return None
            if not self._frontier_enabled():
                for key_id, slot in victims:
                    del self._catalog[key_id]
                    self._free_slots.append(slot)
        slots = [self._free_slots.popleft() for _ in range(count)]
        return slots, tuple(key_id for key_id, _slot in victims), victim_groups

    def _frontier_enabled(self) -> bool:
        return bool(
            self._coordinator is not None
            and self._coordinator.policy_mode == "chain"
            and self._coordinator.backing_mode == "deferred"
        )

    def _select_leaf_victims_locked(
        self,
        needed: int,
        protected: set[str],
    ) -> tuple[bytes, ...] | None:
        assert self._coordinator is not None
        selected: list[bytes] = []
        released = 0
        leaf_iterator = iter(self._leaf_groups)
        exposed: deque[bytes] = deque()
        child_counts: dict[bytes, int] = {}
        while True:
            try:
                content_id = next(leaf_iterator)
            except StopIteration:
                if not exposed:
                    return None
                content_id = exposed.popleft()
            group = self._resident_groups[content_id]
            if (
                any(key_id not in self._catalog for key_id in group.key_ids)
                or any(
                    key_id in protected or key_id in self._active_key_refs
                    for key_id in group.key_ids
                )
            ):
                continue
            selected.append(content_id)
            released += len(group.key_ids)
            if released >= needed:
                return tuple(selected)
            parent_id = group.parent_id
            if parent_id is not None and parent_id in self._resident_groups:
                remaining = child_counts.get(
                    parent_id,
                    self._resident_child_counts[parent_id],
                ) - 1
                child_counts[parent_id] = remaining
                if remaining == 0:
                    exposed.append(parent_id)

    def _remove_leaf_group_locked(
        self,
        content_id: bytes,
    ) -> list[tuple[str, int]]:
        group = self._resident_groups.pop(content_id)
        self._leaf_groups.pop(content_id, None)
        self._resident_child_counts.pop(content_id, None)
        victims = [
            (key_id, self._catalog.pop(key_id).slot)
            for key_id in group.key_ids
        ]
        self._free_slots.extend(slot for _key_id, slot in victims)
        parent_id = group.parent_id
        if parent_id is not None and parent_id in self._resident_groups:
            remaining = self._resident_child_counts[parent_id] - 1
            self._resident_child_counts[parent_id] = remaining
            if remaining == 0:
                self._leaf_groups[parent_id] = None
        return victims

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

    def _admit_closed_store_groups_locked(
        self,
        keys: list[OffloadKey],
    ) -> tuple[
        list[tuple[int, OffloadKey]],
        tuple[str, ...],
        tuple[_StoreGroup, ...],
        int,
        int,
    ]:
        assert self._coordinator is not None
        expected = self._coordinator.expected_kv_groups
        grouped: OrderedDict[bytes, list[tuple[int, OffloadKey]]] = OrderedDict()
        for index, key in enumerate(keys):
            grouped.setdefault(self._coordinator.content_id(key), []).append(
                (index, key)
            )

        admitted: list[tuple[int, OffloadKey]] = []
        skipped: list[str] = []
        store_groups: list[_StoreGroup] = []
        pending: OrderedDict[
            bytes,
            tuple[
                list[tuple[int, OffloadKey]],
                tuple[str, ...],
                bytes | None,
            ],
        ] = OrderedDict()
        children: dict[bytes, list[bytes]] = {}
        ready: deque[bytes] = deque()
        parent_missing_blocks = 0
        parent_missing_groups = 0
        for content_id, entries in grouped.items():
            key_ids = tuple(_key_text(key) for _index, key in entries)
            new_entries = [
                (index, key)
                for index, key in entries
                if _key_text(key) not in self._catalog
                and _key_text(key) not in self._active_key_refs
            ]
            complete = (
                len(entries) == expected
                and {int(get_offload_group_idx(key)) for _index, key in entries}
                == set(range(expected))
            )
            committed, parent_id = self._coordinator.committed_parent(content_id)
            blocked = any(
                _key_text(key) in self._active_key_refs
                and _key_text(key) not in self._catalog
                for _index, key in entries
            )
            if not complete or not committed or blocked:
                skipped.extend(_key_text(key) for _index, key in new_entries)
                if complete and not committed:
                    parent_missing_blocks += len(new_entries)
                    parent_missing_groups += int(bool(new_entries))
                continue
            if not new_entries:
                continue
            pending[content_id] = (new_entries, key_ids, parent_id)
            if parent_id is None or parent_id in self._resident_groups:
                ready.append(content_id)
            else:
                children.setdefault(parent_id, []).append(content_id)

        accepted_contents: set[bytes] = set()
        while ready:
            content_id = ready.popleft()
            if content_id in accepted_contents:
                continue
            new_entries, key_ids, parent_id = pending[content_id]
            admitted.extend(new_entries)
            store_groups.append(_StoreGroup(content_id, parent_id, key_ids))
            accepted_contents.add(content_id)
            ready.extend(children.get(content_id, ()))

        for content_id, (new_entries, _key_ids, _parent_id) in pending.items():
            if content_id in accepted_contents:
                continue
            skipped.extend(_key_text(key) for _index, key in new_entries)
            parent_missing_blocks += len(new_entries)
            parent_missing_groups += 1
        return (
            admitted,
            tuple(skipped),
            tuple(store_groups),
            parent_missing_blocks,
            parent_missing_groups,
        )

    def _publish_store_group_locked(self, group: _StoreGroup) -> bool:
        if group.content_id in self._resident_groups or any(
            key_id not in self._catalog for key_id in group.key_ids
        ):
            return False
        self._resident_groups[group.content_id] = _ResidentGroup(
            group.key_ids,
            group.parent_id,
        )
        self._resident_child_counts[group.content_id] = 0
        parent_id = group.parent_id
        if parent_id is not None and parent_id in self._resident_groups:
            self._resident_child_counts[parent_id] += 1
            self._leaf_groups.pop(parent_id, None)
        self._leaf_groups[group.content_id] = None
        return True

    def _finish_store_stripes(
        self,
        results: list[Any],
        assignments: tuple[tuple[OffloadKey, int, int], ...],
        existing: tuple[str, ...],
        skipped: tuple[str, ...],
        store_groups: tuple[_StoreGroup, ...],
        parent_missing_blocks: int,
        parent_missing_groups: int,
        leaf_victim_blocks: int,
        leaf_victim_groups: int,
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
                resource_skipped_keys=skipped,
                frontier_deferred_keys=skipped,
                parent_missing_skipped_blocks=parent_missing_blocks,
                parent_missing_skipped_groups=parent_missing_groups,
                leaf_victim_blocks=leaf_victim_blocks,
                leaf_victim_groups=leaf_victim_groups,
            )
        completed = tuple(_key_text(key) for key, _block, _slot in assignments)
        closed_appended_blocks = 0
        closed_appended_groups = 0
        with self._lock:
            published: set[bytes] = set()
            closure_valid = True
            for group in store_groups:
                if (
                    group.parent_id is not None
                    and group.parent_id not in self._resident_groups
                    and group.parent_id not in published
                ):
                    closure_valid = False
                    break
                published.add(group.content_id)
            if not closure_valid:
                self._free_slots.extend(
                    slot for _key, _block, slot in assignments
                )
                return _Outcome(
                    False,
                    len(assignments),
                    existing_keys=existing,
                    resource_skipped_keys=skipped + completed,
                    frontier_deferred_keys=skipped + completed,
                    failure_code="prefix_frontier",
                    worker_us=worker_us,
                    parent_missing_skipped_blocks=parent_missing_blocks,
                    parent_missing_skipped_groups=parent_missing_groups,
                    leaf_victim_blocks=leaf_victim_blocks,
                    leaf_victim_groups=leaf_victim_groups,
                )
            for key_id, (_key, _block, slot) in zip(completed, assignments):
                self._catalog[key_id] = _CatalogEntry(slot)
                self._catalog.move_to_end(key_id)
            for group in store_groups:
                published_group = self._publish_store_group_locked(group)
                if published_group and group.parent_id is not None:
                    closed_appended_blocks += len(group.key_ids)
                    closed_appended_groups += 1
        return _Outcome(
            True,
            len(assignments),
            completed_keys=completed,
            existing_keys=existing,
            resource_skipped_keys=skipped,
            frontier_deferred_keys=skipped,
            worker_us=worker_us,
            closed_appended_blocks=closed_appended_blocks,
            closed_appended_groups=closed_appended_groups,
            parent_missing_skipped_blocks=parent_missing_blocks,
            parent_missing_skipped_groups=parent_missing_groups,
            leaf_victim_blocks=leaf_victim_blocks,
            leaf_victim_groups=leaf_victim_groups,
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
            admission_skipped: tuple[str, ...] = ()
            store_groups: tuple[_StoreGroup, ...] = ()
            parent_missing_blocks = 0
            parent_missing_groups = 0
            if self._frontier_enabled():
                (
                    new,
                    admission_skipped,
                    store_groups,
                    parent_missing_blocks,
                    parent_missing_groups,
                ) = self._admit_closed_store_groups_locked(keys)
            else:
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
            protected = set(key_map)
            dependency_keys: set[str] = set()
            for group in store_groups:
                if group.parent_id in self._resident_groups:
                    parent_keys = self._resident_groups[group.parent_id].key_ids
                    protected.update(parent_keys)
                    dependency_keys.update(parent_keys)
            reservation = (
                None
                if over_budget
                else self._reserve_slots_locked(len(new), protected)
            )
            if not new:
                future = self._terminal_future(
                    _Outcome(
                        True,
                        len(keys),
                        existing_keys=existing,
                        resource_skipped_keys=admission_skipped,
                        frontier_deferred_keys=admission_skipped,
                        failure_code=(
                            "prefix_frontier" if admission_skipped else ""
                        ),
                        parent_missing_skipped_blocks=parent_missing_blocks,
                        parent_missing_skipped_groups=parent_missing_groups,
                    )
                )
                active = frozenset()
                required_bytes = 0
            elif reservation is None:
                skipped = admission_skipped + tuple(
                    _key_text(key) for _index, key in new
                )
                future = self._terminal_future(
                    _Outcome(
                        True,
                        len(keys),
                        existing_keys=existing,
                        resource_skipped_keys=skipped,
                        frontier_deferred_keys=admission_skipped,
                        failure_code="write_backpressure",
                        parent_missing_skipped_blocks=parent_missing_blocks,
                        parent_missing_skipped_groups=parent_missing_groups,
                    )
                )
                active = frozenset()
                required_bytes = 0
            else:
                slots, evicted, leaf_victim_groups = reservation
                assignments = tuple(
                    (key, int(job_metadata.block_ids[index]), slot)
                    for (index, key), slot in zip(new, slots)
                )
                active = frozenset(
                    {_key_text(key) for _index, key in new} | dependency_keys
                )
                self._hold_keys_locked(active)
                self._pending_write_bytes += required_bytes
                if self._coordinator is not None:
                    for _index, key in new:
                        self._coordinator.mark_ssd_pending(key)
                    for key_id in evicted:
                        self._coordinator.mark_ssd_absent_by_id(key_id)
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
                            results,
                            assignments,
                            existing,
                            admission_skipped,
                            store_groups,
                            parent_missing_blocks,
                            parent_missing_groups,
                            len(evicted),
                            leaf_victim_groups,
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
                            resource_skipped_keys=admission_skipped + tuple(
                                _key_text(key) for _index, key in new
                            ),
                            frontier_deferred_keys=admission_skipped,
                            failure_code="write_backpressure",
                            parent_missing_skipped_blocks=parent_missing_blocks,
                            parent_missing_skipped_groups=parent_missing_groups,
                            leaf_victim_blocks=len(evicted),
                            leaf_victim_groups=leaf_victim_groups,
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
            )

    def _retire_corrupt_key(self, key_id: str) -> None:
        with self._lock:
            if self._frontier_enabled():
                content_id = next(
                    (
                        content
                        for content, group in self._resident_groups.items()
                        if key_id in group.key_ids
                    ),
                    None,
                )
                if content_id is not None:
                    doomed = {content_id}
                    while True:
                        descendants = {
                            content
                            for content, group in self._resident_groups.items()
                            if group.parent_id in doomed
                        }
                        if descendants.issubset(doomed):
                            break
                        doomed.update(descendants)
                    exposed_parents: set[bytes] = set()
                    for content in doomed:
                        group = self._resident_groups[content]
                        parent_id = group.parent_id
                        if (
                            parent_id is not None
                            and parent_id not in doomed
                            and parent_id in self._resident_groups
                        ):
                            self._resident_child_counts[parent_id] -= 1
                            exposed_parents.add(parent_id)
                        self._leaf_groups.pop(content, None)
                        for sibling_id in group.key_ids:
                            entry = self._catalog.pop(sibling_id, None)
                            if entry is not None:
                                if sibling_id in self._active_key_refs:
                                    self._retired_slots[sibling_id] = entry.slot
                                else:
                                    self._free_slots.append(entry.slot)
                            if self._coordinator is not None:
                                self._coordinator.mark_ssd_absent_by_id(sibling_id)
                    for content in doomed:
                        self._resident_groups.pop(content)
                        self._resident_child_counts.pop(content)
                    for parent_id in exposed_parents:
                        if self._resident_child_counts[parent_id] == 0:
                            self._leaf_groups[parent_id] = None
                    return
            entry = self._catalog.pop(key_id, None)
            if entry is None:
                return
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
                            self._codec.decode(
                                payload,
                                logical_size=self._block_size,
                            )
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
                    deferred = set(outcome.frontier_deferred_keys)
                    for key_id, key in pending.keys.items():
                        if key_id in deferred:
                            self._coordinator.mark_ssd_absent(key)
                        elif key_id in skipped:
                            self._coordinator.mark_ssd_skipped(
                                key, reason=outcome.failure_code
                            )
                        else:
                            self._coordinator.mark_ssd_result(
                                key, success=key_id in completed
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
                closed_appended_blocks=outcome.closed_appended_blocks,
                closed_appended_groups=outcome.closed_appended_groups,
                parent_missing_skipped_blocks=(
                    outcome.parent_missing_skipped_blocks
                ),
                parent_missing_skipped_groups=(
                    outcome.parent_missing_skipped_groups
                ),
                leaf_victim_blocks=outcome.leaf_victim_blocks,
                leaf_victim_groups=outcome.leaf_victim_groups,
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
