"""Bounded read/write priority executor for SSD block I/O."""

from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Literal


Direction = Literal["load", "store"]


@dataclass(frozen=True)
class _Task:
    future: Future[Any]
    function: Callable[..., Any]
    args: tuple[Any, ...]


class DualPriorityBlockExecutor:
    """Two queues whose workers prefer one direction and steal from the other."""

    def __init__(
        self,
        *,
        read_workers: int,
        write_workers: int,
        max_queued_tasks: int,
        name: str = "saver-ssd",
    ) -> None:
        if read_workers < 1 or write_workers < 1:
            raise ValueError("read_workers and write_workers must be positive")
        if max_queued_tasks < 1:
            raise ValueError("max_queued_tasks must be positive")
        self._condition = threading.Condition()
        self._load_queue: deque[_Task] = deque()
        self._store_queue: deque[_Task] = deque()
        self._max_queued_tasks = int(max_queued_tasks)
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
            args=(prefer_load,),
            name=f"{name}-{role}-{index}",
            daemon=True,
        )
        thread.start()
        self._threads.append(thread)

    def submit(
        self, direction: Direction, function: Callable[..., Any], *args: Any
    ) -> Future[Any]:
        return self.submit_batch(direction, [(function, args)])[0]

    def submit_batch(
        self,
        direction: Direction,
        calls: list[tuple[Callable[..., Any], tuple[Any, ...]]],
    ) -> list[Future[Any]]:
        tasks = [
            _Task(future=Future(), function=function, args=args)
            for function, args in calls
        ]
        with self._condition:
            if self._closing:
                raise RuntimeError("cannot submit to a shutting down SSD executor")
            if self.queued_tasks + len(tasks) > self._max_queued_tasks:
                raise RuntimeError("SSD block task queue is full")
            queue = self._load_queue if direction == "load" else self._store_queue
            queue.extend(tasks)
            self._condition.notify_all()
        return [task.future for task in tasks]

    @property
    def queued_tasks(self) -> int:
        return len(self._load_queue) + len(self._store_queue)

    def queue_sizes(self) -> tuple[int, int]:
        with self._condition:
            return len(self._load_queue), len(self._store_queue)

    def _worker(self, prefer_load: bool) -> None:
        primary = self._load_queue if prefer_load else self._store_queue
        secondary = self._store_queue if prefer_load else self._load_queue
        while True:
            with self._condition:
                while not primary and not secondary and not self._closing:
                    self._condition.wait()
                if not primary and not secondary and self._closing:
                    return
                task = primary.popleft() if primary else secondary.popleft()
            if not task.future.set_running_or_notify_cancel():
                continue
            try:
                result = task.function(*task.args)
            except BaseException as exc:
                task.future.set_exception(exc)
            else:
                task.future.set_result(result)

    def shutdown(self, *, wait: bool = True) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if wait:
            for thread in self._threads:
                thread.join()
