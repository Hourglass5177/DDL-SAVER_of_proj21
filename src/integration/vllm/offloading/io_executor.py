"""Bounded read/write priority executor for SSD block I/O."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal


Direction = Literal["load", "store"]


class CancelDisposition(str, Enum):
    NOT_FOUND = "not_found"
    QUEUED_CANCELED = "queued_canceled"
    RUNNING_MARKED = "running_marked"
    ALREADY_TERMINAL = "already_terminal"


@dataclass(frozen=True)
class _Task:
    future: Future[Any]
    function: Callable[..., Any]
    args: tuple[Any, ...]
    job_id: int | None = None


class DualPriorityBlockExecutor:
    """Bounded dual queue with global foreground-load priority.

    Read workers are reserved for foreground loads.  Write workers help drain
    loads, while read workers may help stores only after an idle grace period
    and never consume every read slot.  This leaves at least one read worker
    available when a load arrives behind running background stores.  A finite
    global load burst lets queued stores make progress under sustained load.

    Already running stores are never interrupted.
    """

    def __init__(
        self,
        *,
        read_workers: int,
        write_workers: int,
        max_queued_tasks: int,
        max_load_burst: int = 16,
        read_idle_grace_s: float = 0.01,
        name: str = "saver-ssd",
    ) -> None:
        if read_workers < 1 or write_workers < 1:
            raise ValueError("read_workers and write_workers must be positive")
        if max_queued_tasks < 1:
            raise ValueError("max_queued_tasks must be positive")
        if max_load_burst < 1:
            raise ValueError("max_load_burst must be positive")
        if not math.isfinite(read_idle_grace_s) or read_idle_grace_s < 0:
            raise ValueError("read_idle_grace_s must be a finite non-negative value")
        self._condition = threading.Condition()
        self._load_queue: deque[_Task] = deque()
        self._store_queue: deque[_Task] = deque()
        self._max_queued_tasks = int(max_queued_tasks)
        self._max_load_burst = int(max_load_burst)
        self._read_idle_grace_s = float(read_idle_grace_s)
        self._max_read_store_workers = max(read_workers - 1, 0)
        self._read_store_workers = 0
        self._load_dispatch_streak = 0
        self._job_futures: dict[int, set[Future[Any]]] = {}
        self._closing = False
        self._threads: list[threading.Thread] = []
        for index in range(read_workers):
            self._start_worker(name, "read", index, prefer_load=True)
        for index in range(write_workers):
            self._start_worker(name, "write", index, prefer_load=False)

    def _start_worker(
        self,
        name: str,
        role: str,
        index: int,
        *,
        prefer_load: bool,
    ) -> None:
        thread = threading.Thread(
            target=self._worker,
            args=(role, prefer_load),
            name=f"{name}-{role}-{index}",
            daemon=True,
        )
        thread.start()
        self._threads.append(thread)

    def submit(
        self,
        direction: Direction,
        function: Callable[..., Any],
        *args: Any,
        job_id: int | None = None,
    ) -> Future[Any]:
        return self.submit_batch(
            direction,
            [(function, args)],
            job_id=job_id,
        )[0]

    def submit_batch(
        self,
        direction: Direction,
        calls: list[tuple[Callable[..., Any], tuple[Any, ...]]],
        *,
        job_id: int | None = None,
    ) -> list[Future[Any]]:
        tasks = [
            _Task(
                future=Future(),
                function=function,
                args=args,
                job_id=job_id,
            )
            for function, args in calls
        ]
        with self._condition:
            if self._closing:
                raise RuntimeError("cannot submit to a shutting down SSD executor")
            if self.queued_tasks + len(tasks) > self._max_queued_tasks:
                raise RuntimeError("SSD block task queue is full")
            queue = self._load_queue if direction == "load" else self._store_queue
            queue.extend(tasks)
            if job_id is not None:
                futures = self._job_futures.setdefault(job_id, set())
                futures.update(task.future for task in tasks)
                for task in tasks:
                    task.future.add_done_callback(
                        lambda done, current=job_id: self._forget_future(
                            current, done
                        )
                    )
            self._condition.notify_all()
        return [task.future for task in tasks]

    def _forget_future(self, job_id: int, future: Future[Any]) -> None:
        with self._condition:
            futures = self._job_futures.get(job_id)
            if futures is None:
                return
            futures.discard(future)
            if not futures:
                self._job_futures.pop(job_id, None)

    def cancel(self, job_id: int) -> CancelDisposition:
        """Cancel queued work and mark running work for terminal polling."""
        with self._condition:
            futures = tuple(self._job_futures.get(job_id, ()))
            if not futures:
                return CancelDisposition.NOT_FOUND
            queued = [future for future in futures if not future.running()]
            running = [future for future in futures if future.running()]
            terminal = [future for future in futures if future.done()]
            canceled = False
            for future in queued:
                canceled = future.cancel() or canceled
            if canceled:
                self._load_queue = deque(
                    task for task in self._load_queue if not task.future.cancelled()
                )
                self._store_queue = deque(
                    task for task in self._store_queue if not task.future.cancelled()
                )
                self._condition.notify_all()
                return CancelDisposition.QUEUED_CANCELED
            if running:
                return CancelDisposition.RUNNING_MARKED
            if terminal:
                return CancelDisposition.ALREADY_TERMINAL
            return CancelDisposition.NOT_FOUND

    @property
    def queued_tasks(self) -> int:
        return len(self._load_queue) + len(self._store_queue)

    def queue_sizes(self) -> tuple[int, int]:
        with self._condition:
            return len(self._load_queue), len(self._store_queue)

    def can_submit(self, task_count: int = 1) -> bool:
        with self._condition:
            return bool(
                task_count >= 0
                and not self._closing
                and self.queued_tasks + task_count <= self._max_queued_tasks
            )

    def _worker(self, role: str, prefer_load: bool) -> None:
        del prefer_load  # Kept for worker creation compatibility and naming.
        read_idle_since: float | None = None
        while True:
            is_read_store = False
            with self._condition:
                while True:
                    if self._load_queue:
                        read_idle_since = None
                        if (
                            role == "read"
                            or not self._store_queue
                            or self._load_dispatch_streak < self._max_load_burst
                        ):
                            task = self._load_queue.popleft()
                            self._load_dispatch_streak += 1
                            break

                    if role == "write" and self._store_queue:
                        task = self._store_queue.popleft()
                        self._load_dispatch_streak = 0
                        break

                    if role == "read" and self._store_queue:
                        if read_idle_since is None:
                            read_idle_since = time.monotonic()
                        grace_remaining = self._read_idle_grace_s - (
                            time.monotonic() - read_idle_since
                        )
                        if self._read_store_workers >= self._max_read_store_workers:
                            self._condition.wait()
                            continue
                        if grace_remaining > 0:
                            self._condition.wait(grace_remaining)
                            continue
                        task = self._store_queue.popleft()
                        self._read_store_workers += 1
                        self._load_dispatch_streak = 0
                        is_read_store = True
                        break

                    if self._closing:
                        return
                    if role == "read" and read_idle_since is None:
                        read_idle_since = time.monotonic()
                    self._condition.wait()
            if not task.future.set_running_or_notify_cancel():
                self._finish_worker_task(read_store=is_read_store)
                continue
            try:
                result = task.function(*task.args)
            except BaseException as exc:
                task.future.set_exception(exc)
            else:
                task.future.set_result(result)
            finally:
                self._finish_worker_task(read_store=is_read_store)

    def _finish_worker_task(self, *, read_store: bool) -> None:
        with self._condition:
            if read_store:
                self._read_store_workers -= 1
            self._condition.notify_all()

    def shutdown(self, *, wait: bool = True) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if wait:
            for thread in self._threads:
                thread.join()
