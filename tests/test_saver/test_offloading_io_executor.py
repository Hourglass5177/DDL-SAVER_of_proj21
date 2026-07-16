import threading
import time

import pytest

from src.integration.vllm.offloading.io_executor import DualPriorityBlockExecutor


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
