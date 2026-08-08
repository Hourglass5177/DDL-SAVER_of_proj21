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


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))

    def flush(self) -> None:
        return


def _capture_metrics(tier: SAVERSSDSecondaryTier) -> _Metrics:
    metrics = _Metrics()
    tier._metrics = metrics
    return metrics


def _store_completion(
    metrics: _Metrics, job_id: int
) -> dict[str, object]:
    return next(
        fields
        for event, fields in metrics.events
        if event == "ssd_store_complete" and fields["job_id"] == job_id
    )


def _commit_chain(
    coordinator: SAVERPolicyCoordinator,
    keys: list[bytes],
    req_id: str,
) -> None:
    coordinator.observe_request(keys, req_id)
    coordinator.touch(keys, req_id)
    coordinator.finish_request(req_id)


def _slot_capacity(rows: np.ndarray, slots: int) -> int:
    return (ssd_module._SLOT_HEADER.size + rows.shape[1]) * slots


def _chain_tier(
    tmp_path,
    rows: np.ndarray,
    slots: int,
    *,
    expected_kv_groups: int = 1,
) -> tuple[SAVERPolicyCoordinator, SAVERSSDSecondaryTier]:
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="chain",
        expected_kv_groups=expected_kv_groups,
    )
    return coordinator, _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity_bytes=_slot_capacity(rows, slots),
    )


def _store(
    tier: SAVERSSDSecondaryTier,
    job_id: int,
    keys: list[bytes],
    rows: list[int],
) -> None:
    tier.submit_store(_job(job_id, keys, rows))
    assert _finished(tier, job_id).success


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
    tier = _tier(tmp_path, rows, io_stripe_bytes=1)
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
        assert not tier.lookup(keys[0], ReqContext("failed"))
        assert not tier.lookup(keys[1], ReqContext("failed"))
    finally:
        tier.shutdown()


def test_chain_ssd_replacement_prefers_deeper_position_and_reports_victim(
    tmp_path,
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    shallow, deep, incoming = _key(70), _key(71), _key(72)
    coordinator, tier = _chain_tier(tmp_path, rows, 2)
    _commit_chain(coordinator, [shallow, deep], "positions")
    metrics = _capture_metrics(tier)
    try:
        _store(tier, 1, [shallow, deep], [0, 1])
        _store(tier, 2, [incoming], [2])

        assert tier.lookup(shallow, ReqContext("shallow"))
        assert not tier.lookup(deep, ReqContext("deep"))
        assert tier.lookup(incoming, ReqContext("incoming"))
        assert _store_completion(metrics, 2)["evicted_key_ids"] == [
            ssd_module._key_text(deep)
        ]
    finally:
        tier.shutdown()


def test_chain_ssd_same_position_uses_lower_heat_then_catalog_lru(tmp_path):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    hot, cold_oldest, cold_newer, incoming = (
        _key(73),
        _key(74),
        _key(75),
        _key(76),
    )
    coordinator, tier = _chain_tier(tmp_path, rows, 3)
    _commit_chain(coordinator, [hot], "hot-first")
    _commit_chain(coordinator, [hot], "hot-reuse")
    _commit_chain(coordinator, [cold_oldest], "cold-oldest")
    _commit_chain(coordinator, [cold_newer], "cold-newer")
    try:
        _store(tier, 1, [hot, cold_oldest, cold_newer], [0, 1, 2])
        _store(tier, 2, [incoming], [3])

        assert tier.lookup(hot, ReqContext("hot"))
        assert not tier.lookup(cold_oldest, ReqContext("cold-oldest"))
        assert tier.lookup(cold_newer, ReqContext("cold-newer"))
    finally:
        tier.shutdown()


def test_chain_ssd_replacement_evicts_complete_group_and_excludes_protected(
    tmp_path,
):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    victim = [_key(80, 0), _key(80, 1)]
    protected = [_key(81, 0), _key(81, 1)]
    incoming = [_key(82, 0), _key(82, 1)]
    coordinator, tier = _chain_tier(
        tmp_path, rows, 4, expected_kv_groups=2
    )
    _commit_chain(coordinator, [*victim, *protected], "multi-kv")
    metrics = _capture_metrics(tier)
    try:
        _store(tier, 1, [*protected, *victim], [0, 1, 2, 3])
        _store(tier, 2, [*protected, *incoming], [0, 1, 4, 5])

        assert all(
            tier.lookup(key, ReqContext("protected")) for key in protected
        )
        assert all(not tier.lookup(key, ReqContext("victim")) for key in victim)
        assert all(tier.lookup(key, ReqContext("incoming")) for key in incoming)
        assert _store_completion(metrics, 2)["evicted_key_ids"] == [
            ssd_module._key_text(key) for key in victim
        ]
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


def test_chain_ssd_replacement_excludes_group_with_active_sibling(
    tmp_path, monkeypatch
):
    rows = np.arange(10 * 96, dtype=np.uint8).reshape(10, 96)
    victim = [_key(86, 0), _key(86, 1)]
    active = [_key(87, 0), _key(87, 1)]
    incoming = [_key(88, 0), _key(88, 1)]
    coordinator, tier = _chain_tier(
        tmp_path, rows, 4, expected_kv_groups=2
    )
    _commit_chain(coordinator, [*victim, *active], "active")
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
        _store(tier, 1, [*active, *victim], [0, 1, 2, 3])
        tier.submit_load(_job(2, [active[0]], [6], load=True))
        assert entered.wait(1)
        _store(tier, 3, incoming, [4, 5])

        assert all(tier.lookup(key, ReqContext("active")) for key in active)
        assert all(not tier.lookup(key, ReqContext("victim")) for key in victim)
        release.set()
        assert _finished(tier, 2).success
    finally:
        release.set()
        tier.shutdown()


def test_chain_ssd_inexact_group_release_falls_back_to_physical_lru(tmp_path):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    oldest = [_key(89, 0), _key(89, 1)]
    incoming = _key(90, 0)
    coordinator, tier = _chain_tier(
        tmp_path, rows, 2, expected_kv_groups=2
    )
    _commit_chain(coordinator, oldest, "fallback")
    try:
        _store(tier, 1, oldest, [0, 1])
        _store(tier, 2, [incoming], [2])

        assert not tier.lookup(oldest[0], ReqContext("oldest"))
        assert tier.lookup(oldest[1], ReqContext("sibling"))
        assert tier.lookup(incoming, ReqContext("incoming"))
    finally:
        tier.shutdown()


def test_lru_ssd_replacement_does_not_read_chain_metadata(
    tmp_path, monkeypatch
):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    oldest, incoming = _key(91), _key(92)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")
    monkeypatch.setattr(
        coordinator,
        "committed_content_metadata",
        lambda _contents: (_ for _ in ()).throw(AssertionError("ranked")),
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity_bytes=_slot_capacity(rows, 1),
    )
    try:
        _store(tier, 1, [oldest], [0])
        _store(tier, 2, [incoming], [1])
        assert not tier.lookup(oldest, ReqContext("oldest"))
        assert tier.lookup(incoming, ReqContext("incoming"))
    finally:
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
