import threading
import time
from concurrent.futures import CancelledError

import pytest

from src.integration.vllm.offloading.io_executor import (
    CancelDisposition,
    DualPriorityBlockExecutor,
)


def test_executor_prioritizes_loads_and_read_workers_steal_stores():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=8,
        name="test-ssd",
    )
    read_started = threading.Event()
    write_started = threading.Event()
    release_read = threading.Event()
    release_write = threading.Event()
    order = []

    def block_read():
        read_started.set()
        assert release_read.wait(2.0)

    def block_write():
        write_started.set()
        assert release_write.wait(2.0)

    executor.submit("load", block_read)
    executor.submit("store", block_write)
    assert read_started.wait(1.0)
    assert write_started.wait(1.0)
    store = executor.submit("store", lambda: order.append("store"))
    load = executor.submit("load", lambda: order.append("load"))

    release_read.set()
    load.result(timeout=1.0)
    assert order[0] == "load"
    store.result(timeout=1.0)
    assert order == ["load", "store"]
    release_write.set()
    executor.shutdown()


def test_write_worker_yields_to_queued_foreground_load():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=8,
        name="test-ssd-global-read-priority",
    )
    read_blocked = threading.Event()
    write_blocked = threading.Event()
    release_read = threading.Event()
    release_write = threading.Event()
    order = []

    def block_read():
        read_blocked.set()
        assert release_read.wait(2.0)

    def block_write():
        write_blocked.set()
        assert release_write.wait(2.0)

    running_read = executor.submit("load", block_read)
    running_write = executor.submit("store", block_write)
    assert read_blocked.wait(1.0)
    assert write_blocked.wait(1.0)

    queued_store = executor.submit("store", lambda: order.append("store"))
    queued_load = executor.submit("load", lambda: order.append("load"))
    release_write.set()

    queued_load.result(timeout=1.0)
    assert order[0] == "load"
    queued_store.result(timeout=1.0)
    assert order == ["load", "store"]

    release_read.set()
    running_read.result(timeout=1.0)
    running_write.result(timeout=1.0)
    executor.shutdown()


def test_global_load_priority_has_a_bounded_write_starvation_limit():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=8,
        max_load_burst=2,
        name="test-ssd-bounded-read-burst",
    )
    read_blocked = threading.Event()
    write_blocked = threading.Event()
    release_read = threading.Event()
    release_write = threading.Event()
    order = []

    def block_read():
        read_blocked.set()
        assert release_read.wait(2.0)

    def block_write():
        write_blocked.set()
        assert release_write.wait(2.0)

    running_read = executor.submit("load", block_read)
    running_write = executor.submit("store", block_write)
    assert read_blocked.wait(1.0)
    assert write_blocked.wait(1.0)

    loads = [
        executor.submit("load", lambda index=index: order.append(f"load-{index}"))
        for index in range(3)
    ]
    queued_store = executor.submit("store", lambda: order.append("store"))
    release_write.set()

    for future in loads:
        future.result(timeout=1.0)
    queued_store.result(timeout=1.0)
    assert order[:3] == ["load-0", "load-1", "store"]

    release_read.set()
    running_read.result(timeout=1.0)
    running_write.result(timeout=1.0)
    executor.shutdown()


def test_executor_rejects_oversized_batch_atomically():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=1,
        name="test-ssd-bounded",
    )
    blocker = threading.Event()
    started = [threading.Event(), threading.Event()]

    def wait(index):
        started[index].set()
        assert blocker.wait(2.0)

    running = [executor.submit("load", wait, 0)]
    assert started[0].wait(1.0)
    running.append(executor.submit("store", wait, 1))
    assert started[1].wait(1.0)
    executor.submit("store", lambda: None)
    with pytest.raises(RuntimeError, match="queue is full"):
        executor.submit_batch(
            "store",
            [(lambda: None, ()), (lambda: None, ())],
        )
    blocker.set()
    for future in running:
        future.result(timeout=1.0)
    deadline = time.monotonic() + 1.0
    while executor.queue_sizes() != (0, 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    executor.shutdown()


def test_executor_cancels_every_queued_future_for_the_same_job():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=8,
        name="test-ssd-cancel-queued",
    )
    release = threading.Event()
    started = [threading.Event(), threading.Event()]
    executed = []

    def block(index):
        started[index].set()
        assert release.wait(2.0)

    blockers = [
        executor.submit("load", block, 0),
        executor.submit("store", block, 1),
    ]
    try:
        assert all(event.wait(1.0) for event in started)
        futures = executor.submit_batch(
            "load",
            [
                (lambda: executed.append("first"), ()),
                (lambda: executed.append("second"), ()),
            ],
            job_id=17,
        )

        assert executor.cancel(17) is CancelDisposition.QUEUED_CANCELED
        assert all(future.cancelled() for future in futures)
        for future in futures:
            with pytest.raises(CancelledError):
                future.result()
        assert executed == []
        assert executor.cancel(17) is CancelDisposition.NOT_FOUND
    finally:
        release.set()
        for future in blockers:
            future.result(timeout=1.0)
        executor.shutdown()


def test_executor_marks_running_job_and_completes_its_future_once():
    executor = DualPriorityBlockExecutor(
        read_workers=1,
        write_workers=1,
        max_queued_tasks=4,
        name="test-ssd-cancel-running",
    )
    started = threading.Event()
    release = threading.Event()
    callbacks = []

    def running_work():
        started.set()
        assert release.wait(2.0)
        return "completed"

    future = executor.submit("load", running_work, job_id=23)
    future.add_done_callback(lambda done: callbacks.append(done.result()))
    try:
        assert started.wait(1.0)
        assert executor.cancel(23) is CancelDisposition.RUNNING_MARKED
        assert not future.done()
        release.set()
        assert future.result(timeout=1.0) == "completed"
        assert callbacks == ["completed"]
        assert executor.cancel(23) is CancelDisposition.NOT_FOUND
    finally:
        release.set()
        executor.shutdown()
