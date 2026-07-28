"""Small, end-to-end contracts for the persistent SSD block tier."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.base import JobMetadata

from src.integration.vllm.offloading import ssd_tier as ssd_tier_module
from src.integration.vllm.offloading.metrics import aggregate_metrics
from src.integration.vllm.offloading.ssd_tier import (
    SAVERSSDSecondaryTier,
    SSDFaultInjector,
)


def _key(seed: int, group: int = 0) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


def _job(job_id: int, key: bytes, row: int, *, load: bool = False) -> JobMetadata:
    return JobMetadata(job_id, [key], np.array([row]), load, ReqContext(f"r{job_id}"))


def _multi_job(
    job_id: int, keys: list[bytes], rows: list[int], *, load: bool = False
) -> JobMetadata:
    return JobMetadata(job_id, keys, np.array(rows), load, ReqContext(f"r{job_id}"))


def _tier(tmp_path, rows, **kwargs) -> SAVERSSDSecondaryTier:
    extra_config = dict(kwargs.pop("extra_config", {}))
    if "metrics_mode" in kwargs:
        extra_config["metrics_mode"] = kwargs.pop("metrics_mode")
    return SAVERSSDSecondaryTier(
        SimpleNamespace(extra_config=extra_config), memoryview(rows), root_dir=str(tmp_path),
        capacity_bytes=kwargs.pop("capacity", 16 * 1024),
        namespace=kwargs.pop("namespace", {"model": "unit", "layout": "canonical"}),
        persistence_mode=kwargs.pop("persistence", "restart"),
        fault_injector=SSDFaultInjector(kwargs.pop("fault", "none")), **kwargs,
    )


def _finished(tier, job_id: int):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        for result in tier.get_finished_jobs():
            if result.job_id == job_id:
                return result
        time.sleep(.005)
    raise AssertionError(f"job {job_id} did not finish")


def _load_completion_event(tier, job_id: int) -> dict:
    tier._metrics.flush()
    events = [
        json.loads(line)
        for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
    ]
    return next(
        event
        for event in reversed(events)
        if event.get("event") == "ssd_load_complete"
        and event.get("job_id") == job_id
    )


def test_restart_round_trip_restores_exact_whole_block(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    expected, key = rows[0].copy(), _key(1)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0))
    assert _finished(tier, 1).success
    tier.shutdown()

    rows[2].fill(0)
    restarted = _tier(tmp_path, rows)
    try:
        assert restarted.lookup(key, ReqContext("lookup"))
        restarted.submit_load(_job(2, key, 2, load=True))
        assert _finished(restarted, 2).success
        np.testing.assert_array_equal(rows[2], expected)
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("fault", ["enospc_before_write", "short_write_after_partial", "error_after_publish"])
def test_store_faults_never_publish_a_partial_block(tmp_path, fault):
    rows, key = np.ones((3, 96), dtype=np.uint8), _key(2)
    tier = _tier(tmp_path, rows, fault=fault)
    try:
        tier.submit_store(_job(1, key, 0))
        result = _finished(tier, 1)
        assert not result.success
        assert not tier.lookup(key, ReqContext("after-fault"))
        assert tier.stats()["used_bytes"] == 0
    finally:
        tier.shutdown()


def test_namespace_mismatch_does_not_reuse_another_model_payload(tmp_path):
    rows, key = np.ones((3, 96), dtype=np.uint8), _key(3)
    first = _tier(tmp_path, rows, namespace={"model": "a"})
    first.submit_store(_job(1, key, 0)); assert _finished(first, 1).success; first.shutdown()
    second = _tier(tmp_path, rows, namespace={"model": "b"})
    try:
        assert not second.lookup(key, ReqContext("wrong-model"))
    finally:
        second.shutdown()


def test_run_mode_is_ephemeral_across_restart_and_duplicate_store_is_idempotent(tmp_path):
    rows, key = np.ones((3, 96), dtype=np.uint8), _key(33)
    tier = _tier(tmp_path, rows, persistence="run")
    try:
        tier.submit_store(_job(1, key, 0)); assert _finished(tier, 1).success
        tier.submit_store(_job(2, key, 1)); assert _finished(tier, 2).success
        assert tier.stats()["blocks"] == 1
    finally:
        tier.shutdown()
    restarted = _tier(tmp_path, rows, persistence="run")
    try:
        assert not restarted.lookup(key, ReqContext("new-run"))
    finally:
        restarted.shutdown()


@pytest.mark.parametrize(
    ("persistence", "error"),
    [
        ("run", MemoryError("injected task allocation failure")),
        ("restart", ValueError("injected task construction failure")),
    ],
)
def test_load_submission_exception_releases_active_keys_and_read_budget(
    tmp_path, monkeypatch, persistence, error
):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(45)
    tier = _tier(tmp_path, rows, persistence=persistence)
    try:
        tier.submit_store(_job(1, key, 0))
        assert _finished(tier, 1).success

        def fail_submit_batch(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(tier._executor, "submit_batch", fail_submit_batch)
        tier.submit_load(_job(2, key, 2, load=True))
        result = _finished(tier, 2)
        assert not result.success
        stats = tier.stats()
        assert stats["pending_read_jobs"] == 0
        assert stats["pending_read_bytes"] == 0
        assert stats["active_key_ref_count"] == 0
    finally:
        tier.shutdown()


def test_checksum_corruption_is_quarantined_and_cannot_be_an_external_hit(tmp_path):
    rows, key = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96), _key(4)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0)); assert _finished(tier, 1).success; tier.shutdown()
    payload = next(tmp_path.rglob("*.saver")); payload.write_bytes(b"corrupt")
    restarted = _tier(tmp_path, rows)
    try:
        assert not restarted.lookup(key, ReqContext("corrupt"))
        assert restarted.stats()["blocks"] == 0
    finally:
        restarted.shutdown()


def test_capacity_is_bounded_and_never_reports_resource_skip_as_resident(tmp_path):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    tier = _tier(tmp_path, rows, capacity=128)
    try:
        tier.submit_store(_job(1, _key(5), 0))
        result = _finished(tier, 1)
        assert not result.success
        assert tier.stats()["used_bytes"] == 0
    finally:
        tier.shutdown()


def test_load_cancellation_leaves_destination_unmodified_and_no_active_lease(tmp_path):
    rows, key = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96), _key(6)
    expected = rows[2].copy()
    writer = _tier(tmp_path, rows)
    writer.submit_store(_job(1, key, 0)); assert _finished(writer, 1).success; writer.shutdown()
    reader = _tier(tmp_path, rows, fault="cancel_before_load_commit")
    try:
        reader.submit_load(_job(2, key, 2, load=True))
        result = _finished(reader, 2)
        assert not result.success
        event = _load_completion_event(reader, 2)
        assert isinstance(event["validation_completed_monotonic_ns"], int)
        assert event["cpu_commit_started_monotonic_ns"] is None
        assert event["cpu_commit_completed_monotonic_ns"] is None
        np.testing.assert_array_equal(rows[2], expected)
        assert reader.stats()["active_key_ref_count"] == 0
    finally:
        reader.shutdown()


def test_run_load_emits_monotonic_validation_and_cpu_commit_timestamps(tmp_path):
    rows, key = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96), _key(7)
    tier = _tier(tmp_path, rows, persistence="run")
    try:
        tier.submit_store(_job(1, key, 0))
        assert _finished(tier, 1).success
        rows[2].fill(0)
        tier.submit_load(_job(2, key, 2, load=True))
        assert _finished(tier, 2).success
        event = _load_completion_event(tier, 2)
        validation = event["validation_completed_monotonic_ns"]
        commit_started = event["cpu_commit_started_monotonic_ns"]
        commit_completed = event["cpu_commit_completed_monotonic_ns"]
        assert isinstance(validation, int)
        assert isinstance(commit_started, int)
        assert isinstance(commit_completed, int)
        assert validation <= commit_started <= commit_completed
        tier._metrics.flush()
        pre_shutdown_events = [
            json.loads(line)
            for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
        ]
        snapshots = [
            event
            for event in pre_shutdown_events
            if event.get("event") == "ssd_completion_poll_snapshot"
        ]
        assert snapshots
        assert not any(
            event.get("event") == "ssd_completion_poll_summary"
            for event in pre_shutdown_events
        )
        assert {event["source_id"] for event in snapshots} == {
            tier._completion_poll_source_id
        }
        assert all(event["final"] is False for event in snapshots)
        assert [event["snapshot_seq"] for event in snapshots] == sorted(
            event["snapshot_seq"] for event in snapshots
        )
    finally:
        tier.shutdown()
    tier._metrics.flush()
    events = [
        json.loads(line)
        for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
    ]
    summaries = [
        event
        for event in events
        if event.get("event") == "ssd_completion_poll_summary"
    ]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["calls"] >= 1
    assert summary["jobs_examined"] >= summary["completed_jobs"]
    assert summary["poll_cpu_us"] >= 0.0
    assert summary["final"] is True
    assert summary["snapshot_seq"] > snapshots[-1]["snapshot_seq"]


def test_summary_mode_omits_diagnostic_load_stages_and_poll_summary(tmp_path):
    rows, key = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96), _key(8)
    tier = _tier(tmp_path, rows, persistence="run", metrics_mode="summary")
    try:
        tier.submit_store(_job(1, key, 0))
        assert _finished(tier, 1).success
        rows[2].fill(0)
        tier.submit_load(_job(2, key, 2, load=True))
        assert _finished(tier, 2).success
        event = _load_completion_event(tier, 2)
        assert "validation_completed_monotonic_ns" not in event
        assert "cpu_commit_started_monotonic_ns" not in event
        assert "cpu_commit_completed_monotonic_ns" not in event
    finally:
        tier.shutdown()
    tier._metrics.flush()
    names = {
        json.loads(line)["event"]
        for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
    }
    assert "ssd_completion_poll_summary" not in names
    assert "ssd_completion_poll_snapshot" not in names


def test_shutdown_terminal_snapshot_and_final_summary_share_valid_counters(tmp_path):
    rows, key = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96), _key(9)
    tier = _tier(tmp_path, rows, persistence="run")
    tier.submit_store(_job(1, key, 0))
    # Do not poll from the test: shutdown waits for the executor, reaps the
    # terminal job, emits a non-final cumulative snapshot, then immediately
    # emits the final summary with the same counters.
    tier.shutdown()

    events = [
        json.loads(line)
        for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
    ]
    snapshot = next(
        event
        for event in reversed(events)
        if event.get("event") == "ssd_completion_poll_snapshot"
    )
    summary = next(
        event
        for event in reversed(events)
        if event.get("event") == "ssd_completion_poll_summary"
    )
    assert summary["snapshot_seq"] == snapshot["snapshot_seq"] + 1
    assert summary["calls"] == snapshot["calls"]
    assert summary["completed_jobs"] == snapshot["completed_jobs"] == 1

    funnel = aggregate_metrics(tmp_path / "metrics", "unscoped")[
        "promotion_execution_funnel"
    ]
    assert funnel["valid"] is True
    completion = funnel["opportunities"]["completion_queue"]
    assert completion["summary_seen"] is True
    assert completion["final_summary_seen"] is True
    assert completion["completed_jobs"] == 1


def test_multiblock_load_cancel_is_staged_all_or_nothing(tmp_path):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    keys = [_key(40), _key(41)]
    writer = _tier(tmp_path, rows)
    writer.submit_store(JobMetadata(1, keys, np.array([0, 1]), False, ReqContext("store")))
    assert _finished(writer, 1).success; writer.shutdown()
    before = rows[[3, 4]].copy()
    reader = _tier(tmp_path, rows, fault="cancel_before_load_commit")
    try:
        reader.submit_load(JobMetadata(2, keys, np.array([3, 4]), True, ReqContext("load")))
        assert not _finished(reader, 2).success
        np.testing.assert_array_equal(rows[[3, 4]], before)
        assert reader.stats()["active_key_ref_count"] == 0
    finally:
        reader.shutdown()


def test_run_load_uses_one_vectored_read_for_contiguous_slots(tmp_path, monkeypatch):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    source = rows[:3].copy()
    keys = [_key(60), _key(61), _key(62)]
    tier = _tier(tmp_path, rows, persistence="run")
    try:
        tier.submit_store(_multi_job(1, keys, [0, 1, 2]))
        assert _finished(tier, 1).success
        rows[4:7].fill(0)
        calls: list[int] = []
        preadv = ssd_tier_module.os.preadv

        def record_preadv(fd, vectors, offset):
            calls.append(len(vectors))
            return preadv(fd, vectors, offset)

        monkeypatch.setattr(ssd_tier_module.os, "preadv", record_preadv)
        tier.submit_load(_multi_job(2, [keys[2], keys[0], keys[1]], [4, 5, 6], load=True))
        assert _finished(tier, 2).success
        np.testing.assert_array_equal(rows[[4, 5, 6]], source[[2, 0, 1]])
        assert calls == [6]
    finally:
        tier.shutdown()


def test_run_load_cancel_short_read_and_checksum_fail_closed(tmp_path, monkeypatch):
    for fault in ("cancel_before_load_commit", "checksum", "short_read"):
        rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
        keys = [_key(63), _key(64)]
        tier = _tier(
            tmp_path / fault,
            rows,
            persistence="run",
            fault="cancel_before_load_commit"
            if fault == "cancel_before_load_commit"
            else "none",
        )
        try:
            tier.submit_store(_multi_job(1, keys, [0, 1]))
            assert _finished(tier, 1).success
            before = rows[[4, 5]].copy()
            if fault == "checksum":
                entry = tier._catalog[ssd_tier_module._key_text(keys[0])]
                assert entry.slot_index is not None
                payload_offset = (
                    entry.slot_index * tier._run_slot_size
                    + ssd_tier_module._RUN_SLAB_PREFIX.size
                )
                payload_byte = ssd_tier_module.os.pread(
                    tier._run_slab_fd, 1, payload_offset
                )
                assert len(payload_byte) == 1
                assert ssd_tier_module.os.pwrite(
                    tier._run_slab_fd,
                    bytes([payload_byte[0] ^ 1]),
                    payload_offset,
                ) == 1
            if fault == "short_read":
                preadv = ssd_tier_module.os.preadv
                read_count = 0

                def short_preadv(fd, vectors, offset):
                    nonlocal read_count
                    read_count += 1
                    if read_count > 1:
                        return 0
                    first = vectors[0][:8]
                    try:
                        return preadv(fd, [first], offset)
                    finally:
                        first.release()

                monkeypatch.setattr(ssd_tier_module.os, "preadv", short_preadv)
            tier.submit_load(_multi_job(2, keys, [4, 5], load=True))
            result = _finished(tier, 2)
            assert not result.success
            if fault == "short_read":
                assert read_count == 2
            np.testing.assert_array_equal(rows[[4, 5]], before)
            assert tier.stats()["active_key_ref_count"] == 0
        finally:
            tier.shutdown()


def test_run_load_splits_contiguous_reads_at_iov_max(tmp_path, monkeypatch):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    keys = [_key(70 + index) for index in range(5)]
    tier = _tier(tmp_path, rows, persistence="run")
    try:
        tier.submit_store(_multi_job(1, keys, [0, 1, 2, 3, 4]))
        assert _finished(tier, 1).success
        preadv_calls: list[int] = []
        preadv = ssd_tier_module.os.preadv
        sysconf = ssd_tier_module.os.sysconf

        def limit_iov(name):
            return 4 if name == "SC_IOV_MAX" else sysconf(name)

        def record_preadv(fd, vectors, offset):
            preadv_calls.append(len(vectors))
            return preadv(fd, vectors, offset)

        monkeypatch.setattr(ssd_tier_module.os, "sysconf", limit_iov)
        monkeypatch.setattr(ssd_tier_module.os, "preadv", record_preadv)
        tier.submit_load(_multi_job(2, keys, [6, 7, 8, 9, 10], load=True))
        assert _finished(tier, 2).success
        assert preadv_calls == [4, 4, 2]
    finally:
        tier.shutdown()
