"""Small bounded executor with foreground SSD reads ahead of writes."""

from __future__ import annotations

import threading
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
    job_id: int | None


class DualPriorityBlockExecutor:
    """Use one bounded pool, prioritizing reads without starving writes."""

    def __init__(
        self,
        *,
        read_workers: int,
        write_workers: int,
        max_queued_tasks: int,
        max_load_burst: int = 16,
        name: str = "saver-ssd",
    ) -> None:
        if (
            read_workers < 1
            or write_workers < 1
            or max_queued_tasks < 1
            or max_load_burst < 1
        ):
            raise ValueError("SSD executor sizes must be positive")
        self._condition = threading.Condition()
        self._loads: deque[_Task] = deque()
        self._stores: deque[_Task] = deque()
        self._max_queued_tasks = int(max_queued_tasks)
        self._max_load_burst = int(max_load_burst)
        self._load_dispatch_streak = 0
        self._job_futures: dict[int, set[Future[Any]]] = {}
        self._closing = False
        self._threads = [
            threading.Thread(
                target=self._worker,
                name=f"{name}-{index}",
                daemon=True,
            )
            for index in range(read_workers + write_workers)
        ]
        for thread in self._threads:
            thread.start()

    @property
    def queued_tasks(self) -> int:
        return len(self._loads) + len(self._stores)

    def queue_sizes(self) -> tuple[int, int]:
        with self._condition:
            return len(self._loads), len(self._stores)

    def can_submit(self, task_count: int = 1) -> bool:
        with self._condition:
            return (
                not self._closing
                and task_count >= 0
                and self.queued_tasks + task_count <= self._max_queued_tasks
            )

    def submit(
        self,
        direction: Direction,
        function: Callable[..., Any],
        *args: Any,
        job_id: int | None = None,
    ) -> Future[Any]:
        with self._condition:
            if self._closing:
                raise RuntimeError("SSD executor is shutting down")
            if self.queued_tasks >= self._max_queued_tasks:
                raise RuntimeError("SSD task queue is full")
            future: Future[Any] = Future()
            task = _Task(future, function, args, job_id)
            (self._loads if direction == "load" else self._stores).append(task)
            if job_id is not None:
                self._job_futures.setdefault(job_id, set()).add(future)
                future.add_done_callback(
                    lambda done, current=job_id: self._forget(current, done)
                )
            self._condition.notify()
            return future

    def submit_batch(
        self,
        direction: Direction,
        calls: list[tuple[Callable[..., Any], tuple[Any, ...]]],
        *,
        job_id: int | None = None,
    ) -> list[Future[Any]]:
        with self._condition:
            if self._closing:
                raise RuntimeError("SSD executor is shutting down")
            if self.queued_tasks + len(calls) > self._max_queued_tasks:
                raise RuntimeError("SSD task queue is full")
            futures: list[Future[Any]] = []
            queue = self._loads if direction == "load" else self._stores
            for function, args in calls:
                future: Future[Any] = Future()
                queue.append(_Task(future, function, args, job_id))
                futures.append(future)
                if job_id is not None:
                    self._job_futures.setdefault(job_id, set()).add(future)
                    future.add_done_callback(
                        lambda done, current=job_id: self._forget(current, done)
                    )
            self._condition.notify_all()
            return futures

    def _forget(self, job_id: int, future: Future[Any]) -> None:
        with self._condition:
            futures = self._job_futures.get(job_id)
            if futures is None:
                return
            futures.discard(future)
            if not futures:
                self._job_futures.pop(job_id, None)

    def cancel(self, job_id: int) -> CancelDisposition:
        with self._condition:
            futures = tuple(self._job_futures.get(job_id, ()))
            if not futures:
                return CancelDisposition.NOT_FOUND
            canceled = any(future.cancel() for future in futures if not future.running())
            if canceled:
                self._loads = deque(
                    task for task in self._loads if not task.future.cancelled()
                )
                self._stores = deque(
                    task for task in self._stores if not task.future.cancelled()
                )
                return CancelDisposition.QUEUED_CANCELED
            if any(future.running() for future in futures):
                return CancelDisposition.RUNNING_MARKED
            return CancelDisposition.ALREADY_TERMINAL

    def _worker(self) -> None:
        while True:
            with self._condition:
                while not self._loads and not self._stores and not self._closing:
                    self._condition.wait()
                if not self._loads and not self._stores and self._closing:
                    return
                if self._loads and (
                    not self._stores
                    or self._load_dispatch_streak < self._max_load_burst
                ):
                    task = self._loads.popleft()
                    self._load_dispatch_streak += 1
                else:
                    task = self._stores.popleft()
                    self._load_dispatch_streak = 0
            if not task.future.set_running_or_notify_cancel():
                continue
            try:
                task.future.set_result(task.function(*task.args))
            except BaseException as exc:
                task.future.set_exception(exc)

    def shutdown(self, *, wait: bool = True) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if wait:
            for thread in self._threads:
                thread.join()
