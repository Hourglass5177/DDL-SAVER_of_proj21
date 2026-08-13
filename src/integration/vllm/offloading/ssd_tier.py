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
class _Outcome:
    success: bool
    attempted_blocks: int
    completed_keys: tuple[str, ...] = ()
    existing_keys: tuple[str, ...] = ()
    resource_skipped_keys: tuple[str, ...] = ()
    intentional_skipped_keys: tuple[str, ...] = ()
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
    request_id: str = ""
    source_slot_exchange: _SourceSlotExchange | None = None


@dataclass(frozen=True)
class _SourceSlotExchange:
    incoming_items: tuple[tuple[int, OffloadKey, int, int], ...]
    source_items: tuple[tuple[int, OffloadKey, int, int], ...]
    victim_assignments: tuple[tuple[OffloadKey, int, int], ...]
    staging: bytearray
    victim_key_ids: frozenset[str]


@dataclass(frozen=True)
class _SourceExchangeWorkResult:
    """Result of one source-group read followed by its slot rewrite."""

    outcome: _Outcome
    source_items: tuple[tuple[int, OffloadKey, int, int], ...] = ()
    read_completed: bool = False


@dataclass(frozen=True)
class _SourceSlotExchangeResult:
    exchange: _SourceSlotExchange | None
    outcome: _Outcome
    read_bytes: int
    write_bytes: int
    request_id: str


@dataclass(frozen=True)
class _StoreReservationPlan:
    rows: tuple[tuple[int, OffloadKey], ...]
    free_count: int
    victims: tuple[tuple[str, int], ...]
    intentional_skip_positions: frozenset[int]
    regret2_token: int | None = None
    regret2_selected_keys: tuple[OffloadKey, ...] = ()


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
        last_copy_admission_enabled: bool = False,
        source_exchange_pipeline: bool = False,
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
        self._last_copy_admission_enabled = bool(last_copy_admission_enabled)
        self._source_exchange_pipeline = bool(source_exchange_pipeline)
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
        self._retired_slots: dict[str, int] = {}
        self._active_key_refs: dict[str, int] = {}
        self._jobs: dict[int, _PendingJob] = {}
        self._source_slot_exchange_results: dict[
            int, _SourceSlotExchangeResult
        ] = {}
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

    def touch(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> int:
        del req_context
        applied = 0
        applied_keys: list[OffloadKey] = []
        with self._lock:
            for key in keys:
                key_id = _key_text(key)
                if key_id in self._catalog:
                    self._catalog.move_to_end(key_id)
                    applied += 1
                    applied_keys.append(key)
        if self._coordinator is not None and applied_keys:
            self._coordinator.touch_resident("ssd", applied_keys)
        return applied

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
    ) -> tuple[list[int], tuple[str, ...]] | None:
        needed = count - len(self._free_slots)
        victims: list[tuple[str, int]] = []
        if needed > 0:
            for key_id, entry in self._catalog.items():
                if key_id in protected or key_id in self._active_key_refs:
                    continue
                victims.append((key_id, entry.slot))
                if len(victims) == needed:
                    break
            if len(victims) != needed:
                return None
            for key_id, slot in victims:
                del self._catalog[key_id]
                self._free_slots.append(slot)
        slots = [self._free_slots.popleft() for _ in range(count)]
        return slots, tuple(key_id for key_id, _slot in victims)

    def _complete_store_groups(
        self,
        rows: tuple[tuple[int, OffloadKey], ...],
    ) -> tuple[tuple[tuple[int, OffloadKey], ...], ...]:
        expected_groups = int(
            getattr(self._coordinator, "expected_kv_groups", 1)
        )
        grouped: OrderedDict[bytes, list[tuple[int, OffloadKey]]] = OrderedDict()
        for position, key in rows:
            grouped.setdefault(_key_parts(key)[0], []).append((position, key))
        expected = set(range(expected_groups))
        return tuple(
            tuple(sorted(group, key=lambda row: get_offload_group_idx(row[1])))
            for group in grouped.values()
            if len(group) == expected_groups
            and {
                int(get_offload_group_idx(key))
                for _position, key in group
            }
            == expected
        )

    def _plan_last_copy_store_locked(
        self,
        rows: tuple[tuple[int, OffloadKey], ...],
        protected: set[str],
        request_id: str,
    ) -> _StoreReservationPlan | None:
        count = len(rows)
        free_count = min(count, len(self._free_slots))
        needed = count - free_count
        if needed == 0:
            return _StoreReservationPlan(
                rows,
                free_count,
                (),
                frozenset(),
            )
        regret2_active = bool(
            self._coordinator is not None
            and self._coordinator.regret2_engine is not None
        )
        if regret2_active:

            def resident_legal(candidate: Any) -> bool:
                return all(
                    (key_id := _key_text(key)) in self._catalog
                    and key_id not in protected
                    and key_id not in self._active_key_refs
                    for key in candidate.physical_keys
                )

            lru_plan = self._coordinator.resident_candidates.plan(
                "ssd",
                "lru",
                needed,
                resident_legal,
            )
            if lru_plan is None:
                return None
            victims: list[tuple[str, int]] = [
                (_key_text(key), self._catalog[_key_text(key)].slot)
                for key in lru_plan.physical_keys
            ]
        else:
            victims = []
            for key_id, entry in self._catalog.items():
                if key_id in protected or key_id in self._active_key_refs:
                    continue
                victims.append((key_id, entry.slot))
                if len(victims) == needed:
                    break
            if len(victims) != needed:
                return None

        intentional_skip_positions: set[int] = set()
        incoming_duplicate_present = False
        if needed and self._coordinator is not None:
            incoming_rows = tuple(
                (position, key)
                for position, (_index, key) in enumerate(rows)
                if position >= free_count
            )
            victim_rows: list[tuple[int, OffloadKey]] = []
            for position, (key_id, _slot) in enumerate(
                victims, start=free_count
            ):
                key = self._coordinator.key_by_text(key_id)
                if key is None:
                    victim_rows = []
                    break
                victim_rows.append((position, key))
            incoming_groups = self._complete_store_groups(incoming_rows)
            victim_groups = self._complete_store_groups(tuple(victim_rows))
            victims_by_positions = {
                frozenset(position for position, _key in group): group
                for group in victim_groups
            }
            incoming_duplicate_present = any(
                all(
                    self._coordinator.cpu_is_ready(key)
                    or self._coordinator.gpu_is_ready(key)
                    for _position, key in incoming_group
                )
                for incoming_group in incoming_groups
            )
            for incoming_group in incoming_groups:
                positions = frozenset(
                    position for position, _key in incoming_group
                )
                victim_group = victims_by_positions.get(positions)
                if victim_group is None:
                    continue
                incoming_duplicate = all(
                    self._coordinator.cpu_is_ready(key)
                    or self._coordinator.gpu_is_ready(key)
                    for _position, key in incoming_group
                )
                victim_ssd_only = all(
                    not self._coordinator.cpu_is_ready(key)
                    and not self._coordinator.gpu_is_ready(key)
                    for _position, key in victim_group
                )
                if incoming_duplicate and victim_ssd_only:
                    intentional_skip_positions.update(positions)
        regret2_token = None
        regret2_selected_keys: tuple[OffloadKey, ...] = ()
        if (
            needed
            and not intentional_skip_positions
            and regret2_active
        ):

            def legal(candidate: Any) -> bool:
                for key in candidate.physical_keys:
                    key_id = _key_text(key)
                    if (
                        key_id not in self._catalog
                        or key_id in protected
                        or key_id in self._active_key_refs
                    ):
                        return False
                return not (
                    incoming_duplicate_present
                    and all(
                        not self._coordinator.cpu_is_ready(key)
                        and not self._coordinator.gpu_is_ready(key)
                        for key in candidate.physical_keys
                    )
                )

            selected = self._coordinator.select_indexed_regret2_eviction(
                needed,
                tier="ssd",
                request_id=request_id,
                legal=legal,
            )
            if selected is None:
                return None
            selected_keys, regret2_token, _reason = selected
            victims = tuple(
                (_key_text(key), self._catalog[_key_text(key)].slot)
                for key in selected_keys
            )
            regret2_selected_keys = tuple(selected_keys)
        return _StoreReservationPlan(
            rows,
            free_count,
            tuple(victims),
            frozenset(intentional_skip_positions),
            regret2_token,
            regret2_selected_keys,
        )

    def _commit_store_reservation_locked(
        self,
        plan: _StoreReservationPlan,
    ) -> tuple[
        tuple[tuple[int, OffloadKey], ...],
        list[int],
        tuple[str, ...],
        tuple[str, ...],
    ]:
        free_slots = [
            self._free_slots.popleft() for _ in range(plan.free_count)
        ]
        admitted: list[tuple[int, OffloadKey]] = []
        slots: list[int] = []
        evicted: list[str] = []
        intentional_skipped: list[str] = []
        for position, row in enumerate(plan.rows):
            _index, key = row
            if position in plan.intentional_skip_positions:
                intentional_skipped.append(_key_text(key))
                continue
            admitted.append(row)
            if position < plan.free_count:
                slots.append(free_slots[position])
                continue
            victim_id, slot = plan.victims[position - plan.free_count]
            del self._catalog[victim_id]
            slots.append(slot)
            evicted.append(victim_id)
        return admitted, slots, tuple(evicted), tuple(intentional_skipped)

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
        finalize: Callable[[list[Any]], _Outcome | Future[_Outcome]],
    ) -> Future[_Outcome]:
        combined: Future[_Outcome] = Future()
        results: list[Any] = [None] * len(futures)
        remaining = len(futures)
        lock = threading.Lock()

        def complete(future: Future[_Outcome]) -> None:
            try:
                combined.set_result(future.result())
            except BaseException as exc:
                combined.set_exception(exc)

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
                    finalized = finalize(results)
                    if isinstance(finalized, Future):
                        finalized.add_done_callback(complete)
                    else:
                        combined.set_result(finalized)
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
        intentional_skipped: tuple[str, ...] = (),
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
                intentional_skipped_keys=intentional_skipped,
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
            intentional_skipped_keys=intentional_skipped,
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
        regret2_request_id = job_metadata.req_context.req_id
        if (
            regret2_request_id == "__saver_deferred_backing__"
            and self._coordinator is not None
        ):
            regret2_request_id = (
                self._coordinator.latest_request_id(keys)
                or regret2_request_id
            )
        now_ns = time.monotonic_ns()
        with self._lock:
            existing = tuple(key_id for key_id in key_map if key_id in self._catalog)
            new = [
                (index, key)
                for index, key in enumerate(keys)
                if _key_text(key) not in self._catalog
                and _key_text(key) not in self._active_key_refs
            ]
            plan = None
            candidate_new = tuple(new)
            if (
                new
                and (
                    self._last_copy_admission_enabled
                    or (
                        self._coordinator is not None
                        and self._coordinator.regret2_engine is not None
                    )
                )
            ):
                plan = self._plan_last_copy_store_locked(
                    tuple(new),
                    set(key_map),
                    regret2_request_id,
                )
                if plan is not None:
                    candidate_new = tuple(
                        row
                        for position, row in enumerate(plan.rows)
                        if position not in plan.intentional_skip_positions
                    )
            required_bytes = len(candidate_new) * self._slot_size
            over_budget = (
                bool(candidate_new)
                and (
                    sum(job.write_bytes > 0 for job in self._jobs.values())
                    + sum(
                        result.write_bytes > 0
                        for result in self._source_slot_exchange_results.values()
                    )
                    >= self._max_pending_write_jobs
                    or self._pending_write_bytes + required_bytes
                    > self._max_pending_write_bytes
                    or not self._executor.can_submit(
                        len(self._stripe_assignments(candidate_new))
                    )
                )
            )
            if over_budget:
                reservation = None
                intentional_skipped: tuple[str, ...] = ()
                if plan is not None:
                    intentional_skipped = tuple(
                        _key_text(key)
                        for position, (_index, key) in enumerate(plan.rows)
                        if position in plan.intentional_skip_positions
                    )
            elif plan is not None:
                reservation = self._commit_store_reservation_locked(plan)
                candidate_new, slots, evicted, intentional_skipped = reservation
                reservation = (slots, evicted)
                if plan.regret2_token is not None:
                    selected_by_id = {
                        _key_text(key): key
                        for key in plan.regret2_selected_keys
                    }
                    self._coordinator.close_regret2_eviction(
                        plan.regret2_token,
                        plan.regret2_selected_keys,
                        tuple(selected_by_id[key_id] for key_id in evicted),
                    )
            elif (
                self._coordinator is not None
                and self._coordinator.regret2_engine is not None
            ):
                reservation = None
                intentional_skipped = ()
            else:
                reservation = self._reserve_slots_locked(
                    len(new), set(key_map)
                )
                intentional_skipped = ()
            if (
                reservation is not None
                and reservation[1]
                and self._coordinator is not None
                and self._coordinator.expected_recovery_shadow
            ):
                evicted_keys = tuple(
                    key
                    for key_id in reservation[1]
                    if (key := self._coordinator.key_by_text(key_id))
                    is not None
                )
                self._coordinator.close_expected_recovery_action(
                    regret2_request_id,
                    "ssd",
                    (
                        plan.regret2_selected_keys
                        if plan is not None and plan.regret2_selected_keys
                        else evicted_keys
                    ),
                    evicted_keys,
                    "ssd_reservation",
                )
            if (
                plan is not None
                and plan.regret2_selected_keys
                and reservation is None
                and self._coordinator is not None
                and self._coordinator.expected_recovery_shadow
            ):
                self._coordinator.close_expected_recovery_action(
                    regret2_request_id,
                    "ssd",
                    plan.regret2_selected_keys,
                    (),
                    "ssd_reservation",
                )
            if (
                plan is not None
                and plan.regret2_token is not None
                and reservation is None
                and self._coordinator is not None
            ):
                self._coordinator.discard_regret2_selection(
                    plan.regret2_token
                )
            if not new:
                future = self._terminal_future(
                    _Outcome(True, len(keys), existing_keys=existing)
                )
                active = frozenset()
                required_bytes = 0
            elif plan is not None and not candidate_new:
                future = self._terminal_future(
                    _Outcome(
                        True,
                        len(keys) - len(intentional_skipped),
                        existing_keys=existing,
                        intentional_skipped_keys=intentional_skipped,
                    )
                )
                active = frozenset()
                required_bytes = 0
            elif reservation is None:
                skipped = tuple(
                    _key_text(key) for _index, key in candidate_new
                )
                future = self._terminal_future(
                    _Outcome(
                        True,
                        len(keys) - len(intentional_skipped),
                        existing_keys=existing,
                        resource_skipped_keys=skipped,
                        intentional_skipped_keys=intentional_skipped,
                        failure_code="write_backpressure",
                    )
                )
                active = frozenset()
                required_bytes = 0
            else:
                slots, evicted = reservation
                assignments = tuple(
                    (key, int(job_metadata.block_ids[index]), slot)
                    for (index, key), slot in zip(candidate_new, slots)
                )
                active = frozenset(
                    _key_text(key) for _index, key in candidate_new
                )
                self._hold_keys_locked(active)
                self._pending_write_bytes += required_bytes
                if self._coordinator is not None:
                    for _index, key in candidate_new:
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
                            intentional_skipped,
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
                            len(keys) - len(intentional_skipped),
                            existing_keys=existing,
                            resource_skipped_keys=tuple(
                                _key_text(key) for _index, key in candidate_new
                            ),
                            intentional_skipped_keys=intentional_skipped,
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
                request_id=job_metadata.req_context.req_id,
            )

    def _retire_corrupt_key(self, key_id: str) -> None:
        with self._lock:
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
        staging: bytearray | None,
        cancel_event: threading.Event,
        retire_corrupt: bool = True,
    ) -> _Outcome:
        started = time.perf_counter_ns()
        failed_key = ""
        try:
            if cancel_event.is_set():
                raise CancelledError()
            staging_view = memoryview(staging) if staging is not None else None
            try:
                for run in self._slot_runs(items, slot_index=3):
                    headers = [bytearray(_SLOT_HEADER.size) for _item in run]
                    if staging_view is not None:
                        payload_views = [
                            staging_view[
                                index
                                * self._block_size : (index + 1)
                                * self._block_size
                            ]
                            for index, _key, _block_id, _slot in run
                        ]
                    else:
                        payload_views = [
                            self._primary_bytes[
                                block_id
                                * self._block_size : (block_id + 1)
                                * self._block_size
                            ]
                            for _index, _key, block_id, _slot in run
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
                if staging_view is not None:
                    staging_view.release()
        except CancelledError:
            return _Outcome(
                False,
                len(items),
                failure_code="canceled",
                worker_us=(time.perf_counter_ns() - started) / 1_000.0,
            )
        except Exception as exc:
            if failed_key and retire_corrupt:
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
        staging: bytearray | None,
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
        if staging is not None:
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

    def _store_staging_stripe(
        self,
        assignments: tuple[tuple[int, OffloadKey, int, int], ...],
        staging: bytearray,
    ) -> _Outcome:
        started = time.perf_counter_ns()
        staging_view = memoryview(staging)
        try:
            for run in self._slot_runs(assignments, slot_index=3):
                buffers: list[bytes | memoryview] = []
                payloads: list[memoryview] = []
                try:
                    for index, key, _block_id, _slot in run:
                        payload = staging_view[
                            index * self._block_size : (index + 1) * self._block_size
                        ]
                        payloads.append(payload)
                        buffers.extend((self._header(key, payload), payload))
                    self._pwritev_all(
                        self._slab_fd,
                        buffers,
                        run[0][3] * self._slot_size,
                    )
                finally:
                    for payload in payloads:
                        payload.release()
        except Exception as exc:
            return _Outcome(
                False,
                len(assignments),
                failure_code=type(exc).__name__.lower(),
                worker_us=(time.perf_counter_ns() - started) / 1_000.0,
            )
        finally:
            staging_view.release()
        return _Outcome(
            True,
            len(assignments),
            completed_keys=tuple(
                _key_text(key) for _index, key, _block_id, _slot in assignments
            ),
            worker_us=(time.perf_counter_ns() - started) / 1_000.0,
        )

    def _restore_source_items(
        self,
        exchange: _SourceSlotExchange,
        source_items: tuple[tuple[int, OffloadKey, int, int], ...] | None = None,
    ) -> set[str]:
        restored: set[str] = set()
        items = exchange.source_items if source_items is None else source_items
        for stripe in self._stripe_assignments(items):
            outcome = self._store_staging_stripe(stripe, exchange.staging)
            restored.update(outcome.completed_keys)
        return restored

    def _run_source_exchange_work_item(
        self,
        source_items: tuple[tuple[int, OffloadKey, int, int], ...],
        victim_assignments: tuple[tuple[OffloadKey, int, int], ...],
        staging: bytearray,
        cancel_event: threading.Event,
    ) -> _SourceExchangeWorkResult:
        """Read one complete source group, then rewrite its same slots.

        This deliberately runs both operations inside one already-submitted
        executor task.  It keeps the per-slot read-before-write ordering while
        allowing independent groups to occupy different workers, without
        submitting a second task from a completion callback.
        """
        read_outcome = self._load_stripe(source_items, staging, cancel_event)
        if not read_outcome.success:
            return _SourceExchangeWorkResult(read_outcome, source_items)
        if cancel_event.is_set():
            return _SourceExchangeWorkResult(
                _Outcome(
                    False,
                    len(source_items),
                    failure_code="canceled",
                    worker_us=read_outcome.worker_us,
                ),
                source_items,
                True,
            )
        try:
            rewrite_outcome = self._store_stripe(victim_assignments)
        except Exception as exc:
            rewrite_outcome = _Outcome(
                False,
                len(victim_assignments),
                failure_code=(
                    "canceled"
                    if isinstance(exc, CancelledError)
                    else type(exc).__name__.lower()
                ),
            )
        if rewrite_outcome.worker_us < read_outcome.worker_us:
            rewrite_outcome = _Outcome(
                rewrite_outcome.success,
                rewrite_outcome.attempted_blocks,
                completed_keys=rewrite_outcome.completed_keys,
                existing_keys=rewrite_outcome.existing_keys,
                resource_skipped_keys=rewrite_outcome.resource_skipped_keys,
                intentional_skipped_keys=rewrite_outcome.intentional_skipped_keys,
                failure_code=rewrite_outcome.failure_code,
                failed_key=rewrite_outcome.failed_key,
                worker_us=read_outcome.worker_us,
            )
        return _SourceExchangeWorkResult(rewrite_outcome, source_items, True)

    def _finish_source_exchange_pipeline(
        self,
        results: list[Any],
        exchange: _SourceSlotExchange,
        cancel_event: threading.Event,
    ) -> _Outcome:
        """Finalize all pipeline work only after every work item terminates."""
        failure: Any | None = None
        worker_us = 0.0
        read_items: list[tuple[int, OffloadKey, int, int]] = []
        for result in results:
            if isinstance(result, _SourceExchangeWorkResult):
                outcome = result.outcome
                if result.read_completed:
                    read_items.extend(result.source_items)
            else:
                outcome = result
            if isinstance(outcome, _Outcome):
                worker_us = max(worker_us, outcome.worker_us)
            if failure is None and (
                not isinstance(outcome, _Outcome) or not outcome.success
            ):
                failure = result
        if cancel_event.is_set() and failure is None:
            failure = CancelledError()
        if failure is not None:
            restored = self._restore_source_items(
                exchange,
                tuple(read_items),
            ) if read_items else set()
            restored_ids = set(restored)
            with self._lock:
                for _index, incoming, _block_id, slot in read_items:
                    incoming_id = _key_text(incoming)
                    if incoming_id in restored_ids:
                        continue
                    entry = self._catalog.pop(incoming_id, None)
                    if entry is not None:
                        self._retired_slots[incoming_id] = slot
                    if self._coordinator is not None:
                        self._coordinator.mark_ssd_absent(incoming)
            failed_outcome = (
                failure.outcome
                if isinstance(failure, _SourceExchangeWorkResult)
                else failure
            )
            if isinstance(failed_outcome, _Outcome):
                base_code = failed_outcome.failure_code or "failed"
                if (
                    isinstance(failure, _SourceExchangeWorkResult)
                    and failure.read_completed
                    and base_code != "canceled"
                ):
                    base_code = f"rewrite_{base_code}"
            elif isinstance(failed_outcome, CancelledError):
                base_code = "canceled"
            else:
                base_code = type(failed_outcome).__name__.lower()
            if read_items and len(restored_ids) != len(
                {_key_text(key) for _index, key, _block, _slot in read_items}
            ):
                base_code = "restore_failed"
            return _Outcome(
                False,
                len(exchange.incoming_items),
                failure_code=base_code,
                failed_key=(
                    failed_outcome.failed_key
                    if isinstance(failed_outcome, _Outcome)
                    else ""
                ),
                worker_us=worker_us,
            )

        return self._finish_source_slot_rewrites(
            [],
            exchange,
            worker_us,
        )

    def _continue_source_slot_exchange(
        self,
        results: list[Any],
        exchange: _SourceSlotExchange,
        cancel_event: threading.Event,
    ) -> _Outcome | Future[_Outcome]:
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
                len(exchange.incoming_items),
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

        rewrite_stripes = self._stripe_assignments(exchange.victim_assignments)
        if len(rewrite_stripes) > 1 and self._executor.can_submit(
            len(rewrite_stripes)
        ):
            try:
                rewrite_futures = self._executor.submit_batch(
                    "store",
                    [
                        (self._store_stripe, (stripe,))
                        for stripe in rewrite_stripes
                    ],
                )
            except RuntimeError:
                pass
            else:
                return self._combine_futures(
                    rewrite_futures,
                    lambda rewrite_results: self._finish_source_slot_rewrites(
                        rewrite_results,
                        exchange,
                        worker_us,
                    ),
                )

        rewrite_results = []
        for stripe in rewrite_stripes:
            result = self._store_stripe(stripe)
            rewrite_results.append(result)
            if not result.success:
                break
        return self._finish_source_slot_rewrites(
            rewrite_results,
            exchange,
            worker_us,
        )

    def _finish_source_slot_rewrites(
        self,
        rewrite_results: list[Any],
        exchange: _SourceSlotExchange,
        worker_us: float,
    ) -> _Outcome:
        rewrite_failure = next(
            (
                result
                for result in rewrite_results
                if not isinstance(result, _Outcome) or not result.success
            ),
            None,
        )

        worker_us = max(
            worker_us,
            max(
                (
                    result.worker_us
                    for result in rewrite_results
                    if isinstance(result, _Outcome)
                ),
                default=0.0,
            ),
        )
        if rewrite_failure is not None:
            restored = self._restore_source_items(exchange)
            with self._lock:
                for _index, incoming, _block_id, slot in exchange.source_items:
                    incoming_id = _key_text(incoming)
                    if incoming_id in restored:
                        continue
                    entry = self._catalog.pop(incoming_id, None)
                    if entry is not None:
                        self._retired_slots[incoming_id] = slot
                    if self._coordinator is not None:
                        self._coordinator.mark_ssd_absent(incoming)
            return _Outcome(
                False,
                len(exchange.incoming_items),
                failure_code=(
                    f"rewrite_{rewrite_failure.failure_code}"
                    if isinstance(rewrite_failure, _Outcome)
                    and len(restored) == len(exchange.source_items)
                    else f"rewrite_{type(rewrite_failure).__name__.lower()}"
                    if len(restored) == len(exchange.source_items)
                    else "restore_failed"
                ),
                worker_us=worker_us,
            )

        with self._lock:
            for (
                (_index, incoming, _block_id, slot),
                (victim, _victim_block, _victim_slot),
            ) in zip(exchange.source_items, exchange.victim_assignments):
                self._catalog.pop(_key_text(incoming), None)
                victim_id = _key_text(victim)
                self._catalog[victim_id] = _CatalogEntry(slot)
                self._catalog.move_to_end(victim_id)
                if self._coordinator is not None:
                    self._coordinator.mark_ssd_absent(incoming)
                    self._coordinator.mark_ssd_result(victim, success=True)
        return _Outcome(
            True,
            len(exchange.incoming_items),
            completed_keys=tuple(
                _key_text(key)
                for _index, key, _block_id, _slot in exchange.incoming_items
            ),
            worker_us=worker_us,
        )

    def submit_source_slot_exchange(
        self,
        job_metadata: JobMetadata,
        victim_keys: Iterable[OffloadKey],
        victim_block_ids: Iterable[int],
    ) -> int:
        keys = list(job_metadata.keys)
        victims = list(zip(victim_keys, victim_block_ids))
        key_map = {_key_text(key): key for key in keys}
        read_bytes = len(keys) * self._block_size
        now_ns = time.monotonic_ns()
        with self._lock:
            missing = tuple(key_id for key_id in key_map if key_id not in self._catalog)
            victim_key_ids = frozenset(_key_text(key) for key, _block in victims)
            victim_active = any(
                key_id in self._active_key_refs for key_id in victim_key_ids
            )
            exchange_victims = [
                (key, int(block_id))
                for key, block_id in victims
                if _key_text(key) not in self._catalog
            ]
            group_size = int(
                getattr(self._coordinator, "expected_kv_groups", 1)
            )

            def complete_groups(rows):
                groups: OrderedDict[bytes, list[Any]] = OrderedDict()
                for row in rows:
                    groups.setdefault(_key_parts(row[0])[0], []).append(row)
                expected = set(range(group_size))
                if any(
                    len(group) != group_size
                    or {int(get_offload_group_idx(row[0])) for row in group}
                    != expected
                    for group in groups.values()
                ):
                    return None
                return tuple(
                    tuple(sorted(group, key=lambda row: get_offload_group_idx(row[0])))
                    for group in groups.values()
                )

            incoming_groups = complete_groups(tuple((key,) for key in keys))
            victim_groups = complete_groups(tuple(victims))
            exchange_groups = complete_groups(tuple(exchange_victims))
            invalid_geometry = (
                incoming_groups is None
                or victim_groups is None
                or exchange_groups is None
                or len(exchange_groups) > len(incoming_groups)
            )
            incoming_items = (
                tuple(
                    (
                        index,
                        key,
                        0,
                        self._catalog[_key_text(key)].slot,
                    )
                    for index, key in enumerate(keys)
                )
                if not missing and not invalid_geometry
                else ()
            )
            source_groups = (
                incoming_groups[-len(exchange_groups) :]
                if not invalid_geometry and exchange_groups
                else ()
            )
            source_key_ids = frozenset(
                _key_text(row[0])
                for group in source_groups
                for row in group
            )
            non_source_items = tuple(
                item
                for item in incoming_items
                if _key_text(item[1]) not in source_key_ids
            )
            pipeline_enabled = bool(
                self._source_exchange_pipeline
                and len(source_groups) >= 2
                and len(source_groups) == len(exchange_groups or ())
            )
            pipeline_task_count = (
                len(source_groups)
                + len(self._stripe_assignments(non_source_items))
                if pipeline_enabled
                else len(self._stripe_assignments(tuple(keys)))
            )
            rewrite_bytes = len(exchange_victims) * self._slot_size
            over_budget = (
                sum(job.direction == "load" for job in self._jobs.values())
                + len(self._source_slot_exchange_results)
                >= self._max_pending_read_jobs
                or sum(job.write_bytes > 0 for job in self._jobs.values())
                + sum(
                    result.write_bytes > 0
                    for result in self._source_slot_exchange_results.values()
                )
                >= self._max_pending_write_jobs
                or self._pending_read_bytes + read_bytes
                > self._max_pending_read_bytes
                or self._pending_write_bytes + rewrite_bytes
                > self._max_pending_write_bytes
                or not self._executor.can_submit(
                    pipeline_task_count
                )
            )
            exchange: _SourceSlotExchange | None = None
            if (
                missing
                or over_budget
                or victim_active
                or invalid_geometry
            ):
                future = self._terminal_future(
                    _Outcome(
                        False,
                        len(keys),
                        failure_code=(
                            "index_miss"
                            if missing
                            else "exchange_geometry"
                            if invalid_geometry
                            else "victim_active"
                            if victim_active
                            else "read_backpressure"
                        ),
                        failed_key=missing[0] if missing else "",
                    )
                )
                active = frozenset()
                read_bytes = 0
                rewrite_bytes = 0
                cancel_event = None
            else:
                item_by_key = {item[1]: item for item in incoming_items}
                source_items = tuple(
                    item_by_key[row[0]]
                    for group in source_groups
                    for row in group
                )
                victim_assignments = tuple(
                    (victim, block_id, source[3])
                    for (victim, block_id), source in zip(
                        exchange_victims,
                        source_items,
                    )
                )
                staging = bytearray(read_bytes)
                exchange = _SourceSlotExchange(
                    incoming_items,
                    source_items,
                    victim_assignments,
                    staging,
                    victim_key_ids,
                )
                active = frozenset(key_map) | victim_key_ids
                self._hold_keys_locked(active)
                self._pending_read_bytes += read_bytes
                self._pending_write_bytes += rewrite_bytes
                cancel_event = threading.Event()
                try:
                    if pipeline_enabled:
                        source_work_items = tuple(
                            (
                                tuple(
                                    item_by_key[row[0]]
                                    for row in source_group
                                ),
                                tuple(
                                    (
                                        victim,
                                        int(block_id),
                                        item_by_key[source[0]][3],
                                    )
                                    for (victim, block_id), source in zip(
                                        victim_group,
                                        source_group,
                                    )
                                ),
                            )
                            for source_group, victim_group in zip(
                                source_groups,
                                exchange_groups,
                            )
                        )
                        source_items = tuple(
                            item
                            for source_group, _victim_group in source_work_items
                            for item in source_group
                        )
                        victim_assignments = tuple(
                            assignment
                            for _source_group, victim_group in source_work_items
                            for assignment in victim_group
                        )
                        exchange = _SourceSlotExchange(
                            incoming_items,
                            source_items,
                            victim_assignments,
                            staging,
                            victim_key_ids,
                        )
                        calls = [
                            (
                                self._run_source_exchange_work_item,
                                (
                                    source_group,
                                    victim_group,
                                    staging,
                                    cancel_event,
                                ),
                            )
                            for source_group, victim_group in source_work_items
                        ]
                        calls.extend(
                            (
                                self._load_stripe,
                                (stripe, staging, cancel_event),
                            )
                            for stripe in self._stripe_assignments(non_source_items)
                        )
                        work_futures = self._executor.submit_batch(
                            "load",
                            calls,
                            job_id=job_metadata.job_id,
                        )
                        future = self._combine_futures(
                            work_futures,
                            lambda results: self._finish_source_exchange_pipeline(
                                results,
                                exchange,
                                cancel_event,
                            ),
                        )
                    else:
                        stripe_futures = self._executor.submit_batch(
                            "load",
                            [
                                (
                                    self._load_stripe,
                                    (stripe, staging, cancel_event),
                                )
                                for stripe in self._stripe_assignments(incoming_items)
                            ],
                            job_id=job_metadata.job_id,
                        )
                        future = self._combine_futures(
                            stripe_futures,
                            lambda results: self._continue_source_slot_exchange(
                                results,
                                exchange,
                                cancel_event,
                            ),
                        )
                except Exception:
                    self._release_keys_locked(active)
                    self._pending_read_bytes -= read_bytes
                    self._pending_write_bytes -= rewrite_bytes
                    active = frozenset()
                    read_bytes = 0
                    rewrite_bytes = 0
                    cancel_event = None
                    exchange = None
                    future = self._terminal_future(
                        _Outcome(False, len(keys), failure_code="read_backpressure")
                    )
            self._jobs[job_metadata.job_id] = _PendingJob(
                future,
                key_map,
                active,
                "load",
                now_ns,
                write_bytes=rewrite_bytes,
                read_bytes=read_bytes,
                cancel_event=cancel_event,
                origin="promotion_source_slot_exchange",
                request_id=job_metadata.req_context.req_id,
                source_slot_exchange=exchange,
            )
        return len(exchange_victims)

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
                + len(self._source_slot_exchange_results)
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
                active = key_ids
                self._hold_keys_locked(active)
                self._pending_read_bytes += read_bytes
                cancel_event = threading.Event()
                staging = None if job_metadata.is_promotion else bytearray(read_bytes)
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
                request_id=job_metadata.req_context.req_id,
            )

    def cancel_load(self, job_id: int) -> CancelDisposition:
        with self._lock:
            pending = self._jobs.get(job_id)
            if pending is None or pending.direction != "load":
                return CancelDisposition.NOT_FOUND
            if pending.cancel_event is not None:
                pending.cancel_event.set()
        return self._executor.cancel(job_id)

    def source_slot_exchange_status(self, job_id: int) -> dict[str, int | str | bool]:
        with self._lock:
            result = self._source_slot_exchange_results[job_id]
        return {
            "success": result.outcome.success,
            "failure_code": result.outcome.failure_code,
            "exchange_blocks": (
                len(result.exchange.victim_assignments)
                if result.exchange is not None
                else 0
            ),
        }

    def _release_source_slot_result_locked(
        self,
        result: _SourceSlotExchangeResult,
    ) -> None:
        self._pending_read_bytes -= result.read_bytes
        self._pending_write_bytes -= result.write_bytes
        if result.exchange is not None:
            self._release_keys_locked(result.exchange.victim_key_ids)

    def complete_source_slot_exchange(
        self,
        job_id: int,
        block_ids: Iterable[int],
    ) -> None:
        with self._lock:
            result = self._source_slot_exchange_results.pop(job_id)
        exchange = result.exchange
        if exchange is None or not result.outcome.success:
            with self._lock:
                self._release_source_slot_result_locked(result)
            return
        staging_view = memoryview(exchange.staging)
        try:
            for item, block_id in zip(exchange.incoming_items, block_ids):
                index = item[0]
                begin = index * self._block_size
                destination = int(block_id) * self._block_size
                self._primary_bytes[
                    destination : destination + self._block_size
                ] = staging_view[begin : begin + self._block_size]
        finally:
            staging_view.release()
        with self._lock:
            self._release_source_slot_result_locked(result)
        if (
            self._coordinator is not None
            and self._coordinator.expected_recovery_shadow
            and exchange.source_items
        ):
            evicted_keys = tuple(
                key for _index, key, _block_id, _slot in exchange.source_items
            )
            self._coordinator.close_expected_recovery_action(
                result.request_id,
                "ssd",
                evicted_keys,
                evicted_keys,
                "ssd_promotion_source_slot",
            )

    def rollback_source_slot_exchange(self, job_id: int) -> None:
        with self._lock:
            result = self._source_slot_exchange_results.pop(job_id, None)
        if result is None:
            return
        exchange = result.exchange
        restored = (
            self._restore_source_items(exchange)
            if exchange is not None and result.outcome.success
            else set()
        )
        with self._lock:
            if exchange is not None and result.outcome.success:
                for (
                    (_index, incoming, _block_id, slot),
                    (victim, _victim_block, _victim_slot),
                ) in zip(exchange.source_items, exchange.victim_assignments):
                    victim_id = _key_text(victim)
                    entry = self._catalog.pop(victim_id, None)
                    incoming_id = _key_text(incoming)
                    if incoming_id in restored:
                        self._catalog[incoming_id] = _CatalogEntry(slot)
                        self._catalog.move_to_end(incoming_id)
                        if self._coordinator is not None:
                            self._coordinator.observe_ssd_resident(incoming)
                    elif entry is not None:
                        self._retired_slots[victim_id] = slot
                        if self._coordinator is not None:
                            self._coordinator.mark_ssd_absent(incoming)
                    if self._coordinator is not None:
                        self._coordinator.mark_ssd_absent(victim)
            self._release_source_slot_result_locked(result)

    def get_finished_jobs(self) -> Iterable[JobResult]:
        terminal: list[tuple[int, _PendingJob]] = []
        with self._lock:
            for job_id, pending in tuple(self._jobs.items()):
                if not pending.future.done():
                    continue
                del self._jobs[job_id]
                if pending.origin != "promotion_source_slot_exchange":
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
            exchange = pending.source_slot_exchange
            intentional_owner_counts: dict[str, int] = {}
            if self._coordinator is not None and outcome.intentional_skipped_keys:
                intentional_owner_counts = self._coordinator.request_owner_counts(
                    pending.keys[key_id]
                    for key_id in outcome.intentional_skipped_keys
                )
            with self._lock:
                retained = (
                    exchange.victim_key_ids
                    if exchange is not None
                    else frozenset()
                )
                self._release_keys_locked(pending.active_keys - retained)
                if pending.origin == "promotion_source_slot_exchange":
                    self._source_slot_exchange_results[job_id] = (
                        _SourceSlotExchangeResult(
                            exchange,
                            outcome,
                            pending.read_bytes,
                            pending.write_bytes,
                            pending.request_id,
                        )
                    )
            finished.append(JobResult(job_id=job_id, success=outcome.success))
            if self._coordinator is not None:
                if pending.direction == "store":
                    completed = set(outcome.completed_keys) | set(outcome.existing_keys)
                    skipped = set(outcome.resource_skipped_keys)
                    intentional_skipped = set(outcome.intentional_skipped_keys)
                    for key_id, key in pending.keys.items():
                        if key_id in intentional_skipped:
                            continue
                        if key_id in skipped:
                            self._coordinator.mark_ssd_skipped(
                                key, reason=outcome.failure_code
                            )
                        else:
                            self._coordinator.mark_ssd_result(
                                key, success=key_id in completed
                            )
                elif exchange is None:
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
                request_id=pending.request_id,
                success=outcome.success,
                attempted_blocks=outcome.attempted_blocks,
                completed_blocks=outcome.completed_blocks,
                blocks=outcome.completed_blocks,
                bytes=completed_bytes,
                completed_bytes=completed_bytes,
                key_ids=sorted(pending.keys),
                attempted_key_ids=sorted(
                    key_id
                    for key_id in pending.keys
                    if key_id not in outcome.intentional_skipped_keys
                ),
                completed_key_ids=list(outcome.completed_keys),
                skipped_existing_key_ids=list(outcome.existing_keys),
                resource_skipped_key_ids=list(outcome.resource_skipped_keys),
                intentional_skipped_blocks=len(
                    outcome.intentional_skipped_keys
                ),
                intentional_skipped_owner_counts=intentional_owner_counts,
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
                job for job in self._jobs.values() if job.write_bytes > 0
            ]
            result_reads = len(self._source_slot_exchange_results)
            result_writes = sum(
                result.write_bytes > 0
                for result in self._source_slot_exchange_results.values()
            )
            queued_reads, queued_writes = self._executor.queue_sizes()
            return {
                "blocks": len(self._catalog),
                "used_bytes": len(self._catalog) * self._slot_size,
                "capacity_bytes": self._capacity_bytes,
                "capacity_blocks": self._slot_count,
                "pending_jobs": len(self._jobs) + result_reads,
                "pending_read_jobs": len(pending_reads) + result_reads,
                "max_pending_read_jobs": self._max_pending_read_jobs,
                "pending_read_bytes": self._pending_read_bytes,
                "max_pending_read_bytes": self._max_pending_read_bytes,
                "pending_write_jobs": len(pending_writes) + result_writes,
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
        for job_id in tuple(self._source_slot_exchange_results):
            self.rollback_source_slot_exchange(job_id)
        os.close(self._slab_fd)
        self._slab_path.unlink(missing_ok=True)
        self._metrics.flush()
