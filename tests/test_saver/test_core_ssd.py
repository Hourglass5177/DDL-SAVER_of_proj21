"""Focused data-plane tests for the run-scoped SSD slab."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.base import JobMetadata

from src.integration.vllm.offloading import ssd_tier as ssd_module
from src.integration.vllm.offloading.io_executor import CancelDisposition
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.integration.vllm.offloading.ssd_tier import SAVERSSDSecondaryTier


def _key(seed: int, group: int = 0) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


def _job(
    job_id: int,
    keys: list[bytes],
    rows: list[int],
    *,
    load: bool = False,
) -> JobMetadata:
    return JobMetadata(
        job_id,
        keys,
        np.asarray(rows),
        load,
        ReqContext(f"request-{job_id}"),
    )


def _tier(tmp_path, rows: np.ndarray, **kwargs) -> SAVERSSDSecondaryTier:
    extra = {
        "metrics_dir": str(tmp_path / "metrics"),
    }
    if "io_stripe_bytes" in kwargs:
        extra["ssd_io_stripe_bytes"] = kwargs.pop("io_stripe_bytes")
    return SAVERSSDSecondaryTier(
        SimpleNamespace(extra_config=extra),
        memoryview(rows),
        root_dir=str(tmp_path / "ssd"),
        capacity_bytes=kwargs.pop("capacity_bytes", 16 * 1024),
        **kwargs,
    )


def _finished(tier: SAVERSSDSecondaryTier, job_id: int):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        for result in tier.get_finished_jobs():
            if result.job_id == job_id:
                return result
        time.sleep(0.005)
    raise AssertionError(f"job {job_id} did not finish")


def _frontier_coordinator(*, expected_kv_groups: int = 1):
    return SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        ssd_enabled=True,
        backing_mode="deferred",
        expected_kv_groups=expected_kv_groups,
    )


def _commit_chain(
    coordinator: SAVERPolicyCoordinator,
    request_id: str,
    keys: list[bytes],
    *,
    commit_allowed: bool = True,
) -> None:
    coordinator.observe_request(keys, request_id)
    coordinator.touch(keys, request_id)
    coordinator.finish_request(request_id, commit_allowed=commit_allowed)


def _slot_capacity(rows: np.ndarray, slots: int) -> int:
    return slots * (ssd_module._SLOT_HEADER.size + rows.shape[1])


def test_chain_parent_edges_commit_clean_request_order_only():
    coordinator = _frontier_coordinator()
    root, child, grandchild = _key(70), _key(71), _key(72)
    _commit_chain(coordinator, "clean", [root, child, grandchild])

    assert coordinator.committed_parent(coordinator.content_id(root)) == (
        True,
        None,
    )
    assert coordinator.committed_parent(coordinator.content_id(child)) == (
        True,
        coordinator.content_id(root),
    )
    assert coordinator.committed_parent(coordinator.content_id(grandchild)) == (
        True,
        coordinator.content_id(child),
    )

    aborted_root, aborted_child = _key(73), _key(74)
    _commit_chain(
        coordinator,
        "aborted",
        [aborted_root, aborted_child],
        commit_allowed=False,
    )
    assert coordinator.committed_parent(
        coordinator.content_id(aborted_root)
    ) == (False, None)
    assert coordinator.committed_parent(
        coordinator.content_id(aborted_child)
    ) == (False, None)

    gap_root, gap_middle, gap_tail = _key(75), _key(76), _key(77)
    coordinator.observe_request(
        [gap_root, gap_middle, gap_tail],
        "partial",
    )
    coordinator.touch([gap_root, gap_tail], "partial")
    coordinator.finish_request("partial")
    assert coordinator.committed_parent(
        coordinator.content_id(gap_middle)
    ) == (False, None)
    assert coordinator.committed_parent(coordinator.content_id(gap_tail)) == (
        True,
        coordinator.content_id(gap_middle),
    )


def test_complete_batch_round_trip_and_run_cleanup(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    expected = rows[:2].copy()
    keys = [_key(1), _key(2)]
    tier = _tier(tmp_path, rows, io_stripe_bytes=1)
    slab_path = tier._slab_path
    try:
        tier.submit_store(_job(1, keys, [0, 1]))
        assert _finished(tier, 1).success
        rows[4:6].fill(0)
        tier.submit_load(_job(2, keys, [4, 5], load=True))
        assert _finished(tier, 2).success
        np.testing.assert_array_equal(rows[4:6], expected)
        assert tier.stats()["blocks"] == 2
    finally:
        tier.shutdown()
    assert not slab_path.exists()

    fresh = _tier(tmp_path, rows)
    try:
        assert not fresh.lookup(keys[0], ReqContext("fresh-run"))
    finally:
        fresh.shutdown()


def test_failed_batch_store_publishes_nothing(tmp_path, monkeypatch):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    keys = [_key(3), _key(4)]
    coordinator = _frontier_coordinator()
    _commit_chain(coordinator, "failed-store", keys)
    tier = _tier(
        tmp_path,
        rows,
        io_stripe_bytes=1,
        coordinator=coordinator,
    )
    real_pwritev = ssd_module.os.pwritev
    calls = 0

    def fail_one_stripe(fd, buffers, offset):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected write failure")
        return real_pwritev(fd, buffers, offset)

    monkeypatch.setattr(ssd_module.os, "pwritev", fail_one_stripe)
    try:
        tier.submit_store(_job(1, keys, [0, 1]))
        assert not _finished(tier, 1).success
        assert tier.stats()["blocks"] == 0
        assert tier._resident_groups == {}
        assert tuple(tier._leaf_groups) == ()
        assert not tier.lookup(keys[0], ReqContext("failed"))
        assert not tier.lookup(keys[1], ReqContext("failed"))
    finally:
        tier.shutdown()


def test_contiguous_multiblock_io_uses_one_vector_call_per_direction(
    tmp_path, monkeypatch
):
    rows = np.arange(16 * 96, dtype=np.uint8).reshape(16, 96)
    keys = [_key(60 + index) for index in range(8)]
    expected = rows[:8].copy()
    tier = _tier(tmp_path, rows, io_stripe_bytes=16 * 1024)
    real_pwritev = ssd_module.os.pwritev
    real_preadv = ssd_module.os.preadv
    write_calls = 0
    read_calls = 0

    def count_pwritev(fd, buffers, offset):
        nonlocal write_calls
        write_calls += 1
        return real_pwritev(fd, buffers, offset)

    def count_preadv(fd, buffers, offset):
        nonlocal read_calls
        read_calls += 1
        return real_preadv(fd, buffers, offset)

    monkeypatch.setattr(ssd_module.os, "pwritev", count_pwritev)
    monkeypatch.setattr(ssd_module.os, "preadv", count_preadv)
    try:
        tier.submit_store(_job(1, keys, list(range(8))))
        assert _finished(tier, 1).success
        rows[8:16].fill(0)
        tier.submit_load(_job(2, keys, list(range(8, 16)), load=True))
        assert _finished(tier, 2).success
        np.testing.assert_array_equal(rows[8:16], expected)
        assert write_calls == 1
        assert read_calls == 1
        assert write_calls + read_calls < 2 * len(keys)
    finally:
        tier.shutdown()


def test_crc_failure_keeps_multiblock_destination_unmodified(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    keys = [_key(5), _key(6)]
    tier = _tier(tmp_path, rows, io_stripe_bytes=1)
    try:
        tier.submit_store(_job(1, keys, [0, 1]))
        assert _finished(tier, 1).success
        second = tier._catalog[ssd_module._key_text(keys[1])]
        payload_offset = second.slot * tier._slot_size + ssd_module._SLOT_HEADER.size
        byte = ssd_module.os.pread(tier._slab_fd, 1, payload_offset)
        assert ssd_module.os.pwrite(
            tier._slab_fd, bytes([byte[0] ^ 1]), payload_offset
        ) == 1

        rows[4:6].fill(0)
        before = rows[4:6].copy()
        tier.submit_load(_job(2, keys, [4, 5], load=True))
        assert not _finished(tier, 2).success
        np.testing.assert_array_equal(rows[4:6], before)
        assert not tier.lookup(keys[1], ReqContext("corrupt"))
    finally:
        tier.shutdown()


def test_cancel_after_read_never_commits_staging(tmp_path, monkeypatch):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(7)
    tier = _tier(tmp_path, rows)
    entered = threading.Event()
    release = threading.Event()
    real_decode = ssd_module.IdentityCodec.decode

    def paused_decode(codec, payload, *, logical_size):
        result = real_decode(codec, payload, logical_size=logical_size)
        entered.set()
        release.wait(2)
        return result

    monkeypatch.setattr(ssd_module.IdentityCodec, "decode", paused_decode)
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        rows[3].fill(0)
        before = rows[3].copy()
        tier.submit_load(_job(2, [key], [3], load=True))
        assert entered.wait(1)
        assert tier.cancel_load(2) == CancelDisposition.RUNNING_MARKED
        release.set()
        assert not _finished(tier, 2).success
        np.testing.assert_array_equal(rows[3], before)
        assert tier.stats()["active_key_ref_count"] == 0
    finally:
        release.set()
        tier.shutdown()


def test_active_load_slot_cannot_be_reused_by_store(tmp_path, monkeypatch):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    first, second = _key(8), _key(9)
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(tmp_path, rows, capacity_bytes=slot_size)
    entered = threading.Event()
    release = threading.Event()
    real_decode = ssd_module.IdentityCodec.decode

    def paused_decode(codec, payload, *, logical_size):
        result = real_decode(codec, payload, logical_size=logical_size)
        entered.set()
        release.wait(2)
        return result

    monkeypatch.setattr(ssd_module.IdentityCodec, "decode", paused_decode)
    try:
        tier.submit_store(_job(1, [first], [0]))
        assert _finished(tier, 1).success
        tier.submit_load(_job(2, [first], [3], load=True))
        assert entered.wait(1)

        tier.submit_store(_job(3, [second], [1]))
        assert _finished(tier, 3).success
        assert tier.lookup(first, ReqContext("still-active"))
        assert not tier.lookup(second, ReqContext("not-published"))
        assert tier.stats()["blocks"] == 1

        release.set()
        assert _finished(tier, 2).success
    finally:
        release.set()
        tier.shutdown()


def test_summary_completion_records_only_real_load(tmp_path):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(10)
    tier = _tier(tmp_path, rows)
    metrics_path = tier._metrics.path
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        rows[2].fill(0)
        tier.submit_load(_job(2, [key], [2], load=True))
        assert _finished(tier, 2).success
    finally:
        tier.shutdown()
    events = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    completion = next(
        event
        for event in events
        if event.get("event") == "ssd_load_complete" and event.get("job_id") == 2
    )
    assert completion["success"] is True
    assert completion["completed_blocks"] == 1
    assert completion["completed_bytes"] == rows.shape[1]
    assert completion["completed_key_ids"] == [ssd_module._key_text(key)]


def test_read_backpressure_recovers_after_active_job(tmp_path, monkeypatch):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    first, second = _key(11), _key(12)
    tier = _tier(tmp_path, rows, max_pending_read_jobs=1)
    entered = threading.Event()
    release = threading.Event()
    real_decode = ssd_module.IdentityCodec.decode

    def paused_decode(codec, payload, *, logical_size):
        result = real_decode(codec, payload, logical_size=logical_size)
        entered.set()
        release.wait(2)
        return result

    monkeypatch.setattr(ssd_module.IdentityCodec, "decode", paused_decode)
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success
        tier.submit_load(_job(2, [first], [3], load=True))
        assert entered.wait(1)
        tier.submit_load(_job(3, [second], [4], load=True))
        assert not _finished(tier, 3).success
        release.set()
        assert _finished(tier, 2).success
        assert tier.stats()["pending_read_jobs"] == 0
        tier.submit_load(_job(4, [second], [4], load=True))
        assert _finished(tier, 4).success
    finally:
        release.set()
        tier.shutdown()


def test_load_submission_error_releases_read_budget(tmp_path, monkeypatch):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(14)
    tier = _tier(tmp_path, rows)
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        monkeypatch.setattr(
            tier._executor,
            "submit_batch",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("submit")),
        )
        tier.submit_load(_job(2, [key], [2], load=True))
        assert not _finished(tier, 2).success
        stats = tier.stats()
        assert stats["pending_read_bytes"] == 0
        assert stats["active_key_ref_count"] == 0
        assert stats["active_key_count"] == 0
    finally:
        tier.shutdown()


def test_large_store_batch_uses_multiple_stripes_and_publishes_once(
    tmp_path, monkeypatch
):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    keys = [_key(20 + index) for index in range(8)]
    tier = _tier(
        tmp_path,
        rows,
        io_stripe_bytes=1,
        n_read_threads=4,
        n_write_threads=4,
    )
    real_store = tier._store_stripe
    barrier = threading.Barrier(4)
    names: set[str] = set()
    lock = threading.Lock()
    calls = 0

    def observed_store(assignments):
        nonlocal calls
        with lock:
            calls += 1
            current = calls
            names.add(threading.current_thread().name)
        if current <= 4:
            barrier.wait(2)
        return real_store(assignments)

    monkeypatch.setattr(tier, "_store_stripe", observed_store)
    try:
        tier.submit_store(_job(1, keys, list(range(8))))
        assert _finished(tier, 1).success
        assert len(names) >= 4
        assert tier.stats()["blocks"] == 8
    finally:
        tier.shutdown()


def test_large_load_batch_uses_multiple_stripes_and_commits_once(
    tmp_path, monkeypatch
):
    rows = np.arange(16 * 96, dtype=np.uint8).reshape(16, 96)
    keys = [_key(40 + index) for index in range(8)]
    expected = rows[:8].copy()
    tier = _tier(
        tmp_path,
        rows,
        io_stripe_bytes=1,
        n_read_threads=4,
        n_write_threads=4,
    )
    try:
        tier.submit_store(_job(1, keys, list(range(8))))
        assert _finished(tier, 1).success
        rows[8:16].fill(0)
        real_load = tier._load_stripe
        barrier = threading.Barrier(4)
        names: set[str] = set()
        lock = threading.Lock()
        calls = 0

        def observed_load(items, staging, cancel_event):
            nonlocal calls
            with lock:
                calls += 1
                current = calls
                names.add(threading.current_thread().name)
            if current <= 4:
                barrier.wait(2)
            return real_load(items, staging, cancel_event)

        monkeypatch.setattr(tier, "_load_stripe", observed_load)
        tier.submit_load(_job(2, keys, list(range(8, 16)), load=True))
        assert _finished(tier, 2).success
        assert len(names) >= 4
        np.testing.assert_array_equal(rows[8:16], expected)
    finally:
        tier.shutdown()


def test_corrupt_slot_clears_policy_backing_state(tmp_path):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(13)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        assert coordinator.snapshot(key).ssd_resident is True
        entry = tier._catalog[ssd_module._key_text(key)]
        offset = entry.slot * tier._slot_size + ssd_module._SLOT_HEADER.size
        byte = ssd_module.os.pread(tier._slab_fd, 1, offset)
        ssd_module.os.pwrite(tier._slab_fd, bytes([byte[0] ^ 1]), offset)
        tier.submit_load(_job(2, [key], [2], load=True))
        assert not _finished(tier, 2).success
        assert coordinator.snapshot(key).ssd_resident is False
    finally:
        tier.shutdown()


def test_frontier_appends_linear_batch_and_skips_missing_parent(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    coordinator = _frontier_coordinator()
    root, child = _key(80), _key(81)
    missing_parent, orphan = _key(82), _key(83)
    _commit_chain(coordinator, "linear", [root, child])
    _commit_chain(coordinator, "orphan", [missing_parent, orphan])
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    metrics_path = tier._metrics.path
    try:
        tier.submit_store(_job(1, [child, root], [1, 0]))
        assert _finished(tier, 1).success
        assert set(tier._resident_groups) == {
            coordinator.content_id(root),
            coordinator.content_id(child),
        }
        assert tuple(tier._leaf_groups) == (coordinator.content_id(child),)

        tier.submit_store(_job(2, [orphan], [2]))
        assert _finished(tier, 2).success
        assert ssd_module._key_text(orphan) not in tier._catalog
        assert coordinator.content_id(orphan) not in tier._resident_groups
        assert coordinator._states[orphan].ssd_backing_attempts == 0

        tier.submit_store(_job(3, [missing_parent], [3]))
        assert _finished(tier, 3).success
        tier.submit_store(_job(4, [orphan], [2]))
        assert _finished(tier, 4).success
        assert ssd_module._key_text(orphan) in tier._catalog
    finally:
        tier.shutdown()

    events = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    stored = next(event for event in events if event.get("job_id") == 1)
    skipped = next(event for event in events if event.get("job_id") == 2)
    assert stored["closed_appended_blocks"] == 1
    assert stored["closed_appended_groups"] == 1
    assert skipped["parent_missing_skipped_blocks"] == 1
    assert skipped["parent_missing_skipped_groups"] == 1


def test_frontier_wave_reclaim_rotates_across_exposed_chains(tmp_path):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    coordinator = _frontier_coordinator()
    a_root, a_child = _key(84), _key(85)
    b_root, b_child = _key(86), _key(87)
    c_root, c_child, c_grandchild = _key(88), _key(89), _key(90)
    _commit_chain(coordinator, "chain-a", [a_root, a_child])
    _commit_chain(coordinator, "chain-b", [b_root, b_child])
    _commit_chain(
        coordinator,
        "chain-c",
        [c_root, c_child, c_grandchild],
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity_bytes=_slot_capacity(rows, 4),
    )
    try:
        tier.submit_store(
            _job(1, [a_root, a_child, b_root, b_child], [0, 1, 2, 3])
        )
        assert _finished(tier, 1).success
        original_leaves = (
            coordinator.content_id(a_child),
            coordinator.content_id(b_child),
        )
        assert tuple(tier._leaf_groups) == original_leaves
        assert tier.lookup(a_child, ReqContext("lookup"))
        tier.touch((b_child,), ReqContext("touch"))
        assert tuple(tier._leaf_groups) == original_leaves

        tier.submit_store(
            _job(2, [c_root, c_child, c_grandchild], [4, 5, 6])
        )
        assert _finished(tier, 2).success
        assert coordinator.content_id(b_root) in tier._resident_groups
        assert coordinator.content_id(a_root) not in tier._resident_groups
        assert coordinator.content_id(a_child) not in tier._resident_groups
        assert coordinator.content_id(b_child) not in tier._resident_groups
        assert tuple(tier._leaf_groups) == (
            coordinator.content_id(b_root),
            coordinator.content_id(c_grandchild),
        )
    finally:
        tier.shutdown()


def test_frontier_complete_multikv_reclaim_respects_group_holds(tmp_path):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    for mode in ("protected", "active"):
        coordinator = _frontier_coordinator(expected_kv_groups=2)
        a = [_key(91, 0), _key(91, 1)]
        b = [_key(92, 0), _key(92, 1)]
        c = [_key(93, 0), _key(93, 1)]
        _commit_chain(coordinator, f"{mode}-a", a)
        _commit_chain(coordinator, f"{mode}-b", b)
        _commit_chain(coordinator, f"{mode}-c", c)
        tier = _tier(
            tmp_path / mode,
            rows,
            coordinator=coordinator,
            capacity_bytes=_slot_capacity(rows, 4),
        )
        held_key = ssd_module._key_text(a[0])
        try:
            tier.submit_store(_job(1, a + b, [0, 1, 2, 3]))
            assert _finished(tier, 1).success
            if mode == "active":
                with tier._lock:
                    tier._hold_keys_locked((held_key,))
                incoming = c
                incoming_rows = [4, 5]
            else:
                incoming = a + c
                incoming_rows = [0, 1, 4, 5]
            tier.submit_store(_job(2, incoming, incoming_rows))
            assert _finished(tier, 2).success
            assert all(ssd_module._key_text(key) in tier._catalog for key in a)
            assert all(ssd_module._key_text(key) not in tier._catalog for key in b)
            assert all(ssd_module._key_text(key) in tier._catalog for key in c)
        finally:
            if mode == "active":
                with tier._lock:
                    tier._release_keys_locked((held_key,))
            tier.shutdown()


def test_frontier_overreleases_one_complete_group(tmp_path):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    coordinator = _frontier_coordinator(expected_kv_groups=2)
    resident = [_key(99, 0), _key(99, 1)]
    incoming = [_key(100, 0), _key(100, 1)]
    _commit_chain(coordinator, "resident", resident)
    _commit_chain(coordinator, "incoming", incoming)
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity_bytes=_slot_capacity(rows, 3),
    )
    try:
        tier.submit_store(_job(1, resident, [0, 1]))
        assert _finished(tier, 1).success
        tier.submit_store(_job(2, incoming, [2, 3]))
        assert _finished(tier, 2).success
        assert all(
            ssd_module._key_text(key) not in tier._catalog for key in resident
        )
        assert all(
            ssd_module._key_text(key) in tier._catalog for key in incoming
        )
        assert len(tier._free_slots) == 1
        assert tuple(tier._leaf_groups) == (
            coordinator.content_id(incoming[0]),
        )
    finally:
        tier.shutdown()


def test_frontier_corrupt_parent_retires_group_descendant_closure(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    coordinator = _frontier_coordinator(expected_kv_groups=2)
    root = [_key(97, 0), _key(97, 1)]
    child = [_key(98, 0), _key(98, 1)]
    _commit_chain(coordinator, "corrupt-chain", root + child)
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    try:
        tier.submit_store(_job(1, root + child, [0, 1, 2, 3]))
        assert _finished(tier, 1).success
        entry = tier._catalog[ssd_module._key_text(root[0])]
        offset = entry.slot * tier._slot_size + ssd_module._SLOT_HEADER.size
        byte = ssd_module.os.pread(tier._slab_fd, 1, offset)
        ssd_module.os.pwrite(tier._slab_fd, bytes([byte[0] ^ 1]), offset)

        tier.submit_load(_job(2, [root[0]], [4], load=True))
        assert not _finished(tier, 2).success
        assert tier.stats()["blocks"] == 0
        assert tier._resident_groups == {}
        assert tuple(tier._leaf_groups) == ()
    finally:
        tier.shutdown()


def test_lru_mode_keeps_physical_touch_eviction_order(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    first, second, third = _key(94), _key(95), _key(96)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        backing_mode="deferred",
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity_bytes=_slot_capacity(rows, 2),
    )
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success
        assert tier.lookup(first, ReqContext("touch-first"))
        tier.submit_store(_job(2, [third], [2]))
        assert _finished(tier, 2).success
        assert tier.lookup(first, ReqContext("first-resident"))
        assert not tier.lookup(second, ReqContext("second-evicted"))
        assert tier.lookup(third, ReqContext("third-resident"))
    finally:
        tier.shutdown()
