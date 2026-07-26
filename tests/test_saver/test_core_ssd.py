"""Small, end-to-end contracts for the persistent SSD block tier."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.base import JobMetadata

from src.integration.vllm.offloading.ssd_tier import (
    SAVERSSDSecondaryTier,
    SSDFaultInjector,
)


def _key(seed: int, group: int = 0) -> bytes:
    return bytes([seed]) * 16 + group.to_bytes(4, "big")


def _job(job_id: int, key: bytes, row: int, *, load: bool = False) -> JobMetadata:
    return JobMetadata(job_id, [key], np.array([row]), load, ReqContext(f"r{job_id}"))


def _tier(tmp_path, rows, **kwargs) -> SAVERSSDSecondaryTier:
    return SAVERSSDSecondaryTier(
        SimpleNamespace(extra_config={}), memoryview(rows), root_dir=str(tmp_path),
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


def test_run_multiblock_loads_directly_to_primary_and_cancellation_stays_unpublished(
    tmp_path, monkeypatch
):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    keys = [_key(34), _key(35)]
    expected = rows[[0, 1]].copy()
    tier = _tier(tmp_path, rows, persistence="run")
    events = []
    tier._metrics = SimpleNamespace(
        record=lambda event, **fields: events.append((event, fields)),
        flush=lambda: None,
    )
    try:
        tier.submit_store(
            JobMetadata(1, keys, np.array([0, 1]), False, ReqContext("store"))
        )
        assert _finished(tier, 1).success
        rows[[3, 4]].fill(0)

        def forbid_load_staging(_size):
            raise AssertionError("run load must not allocate staging")

        monkeypatch.setattr(tier, "_allocate_load_staging", forbid_load_staging)
        tier.submit_load(
            JobMetadata(2, keys, np.array([3, 4]), True, ReqContext("load"))
        )
        assert _finished(tier, 2).success
        np.testing.assert_array_equal(rows[[3, 4]], expected)
        load_event = next(
            fields for event, fields in events if event == "ssd_load_complete"
        )
        assert load_event["cpu_commit_us"] == 0.0

        tier._fault_injector = SSDFaultInjector("cancel_before_load_commit")
        tier.submit_load(
            JobMetadata(3, keys, np.array([3, 4]), True, ReqContext("cancel"))
        )
        assert not _finished(tier, 3).success
        stats = tier.stats()
        assert stats["pending_read_jobs"] == stats["active_key_ref_count"] == 0
    finally:
        tier.shutdown()


def test_restart_load_staging_allocation_failure_is_not_a_direct_primary_load(
    tmp_path, monkeypatch
):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key, before = _key(36), rows[2].copy()
    writer = _tier(tmp_path, rows)
    writer.submit_store(_job(1, key, 0)); assert _finished(writer, 1).success; writer.shutdown()
    reader = _tier(tmp_path, rows)
    try:
        def fail_staging(_size):
            raise MemoryError("injected restart staging allocation failure")

        monkeypatch.setattr(reader, "_allocate_load_staging", fail_staging)
        reader.submit_load(_job(2, key, 2, load=True))
        assert not _finished(reader, 2).success
        np.testing.assert_array_equal(rows[2], before)
        assert reader.stats()["active_key_ref_count"] == 0
    finally:
        reader.shutdown()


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


def test_batch_plan_lookup_preserves_each_catalog_and_coordinator_effect(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    keys = [_key(37), _key(38)]
    tier = _tier(tmp_path, rows, persistence="run")
    try:
        tier.submit_store(
            JobMetadata(1, keys, np.array([0, 1]), False, ReqContext("store"))
        )
        assert _finished(tier, 1).success
        observed, absent = [], []
        tier._coordinator = SimpleNamespace(
            observe_ssd_resident=lambda key: observed.append(key),
            mark_ssd_absent=lambda key: absent.append(key),
        )
        missing = _key(39)
        result = tier.lookup_many_for_plan([keys[0], missing, keys[1]])
        assert result == {keys[0]: True, missing: False, keys[1]: True}
        assert observed == [keys[0], keys[1]]
        assert absent == [missing]
        assert set(tier._pending_access_ns) == set(tier._catalog)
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
        np.testing.assert_array_equal(rows[2], expected)
        assert reader.stats()["active_key_ref_count"] == 0
    finally:
        reader.shutdown()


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
