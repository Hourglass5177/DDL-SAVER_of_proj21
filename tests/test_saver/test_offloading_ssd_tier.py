import errno
import json
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.integration.vllm.offloading.codec import IdentityCodec
from src.integration.vllm.offloading.ssd_tier import (
    DiagnosticReceiptError,
    SAVERSSDSecondaryTier,
    SSDFaultInjector,
    _MAGIC,
    _PREFIX,
    _SCHEMA_VERSION,
    _key_text,
)
from src.integration.vllm.offloading.io_executor import CancelDisposition
from src.integration.vllm.offloading.policy import SAVERPolicyCoordinator
from src.saver.runtime.policy_engine import SAVERDecision, SAVERPolicyEngine
from src.saver.storage.base import Tier
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.base import JobMetadata


def _key(byte: int, group: int = 0) -> bytes:
    return bytes([byte]) * 16 + int(group).to_bytes(4, "big")


def _tier(
    tmp_path,
    array,
    *,
    namespace=None,
    capacity=64 * 1024,
    coordinator=None,
    fault_mode="none",
    persistence_mode="restart",
    max_pending_read_jobs=None,
    max_pending_read_bytes=None,
    max_pending_write_jobs=None,
    max_pending_write_bytes=None,
):
    extra_config = {}
    if max_pending_read_bytes is not None:
        extra_config["ssd_max_pending_read_bytes"] = max_pending_read_bytes
    spec = SimpleNamespace(extra_config=extra_config)
    return SAVERSSDSecondaryTier(
        spec,
        memoryview(array),
        root_dir=str(tmp_path),
        capacity_bytes=capacity,
        namespace=namespace or {"model": "unit", "layout": "canonical"},
        coordinator=coordinator,
        fault_injector=SSDFaultInjector(fault_mode),
        persistence_mode=persistence_mode,
        max_pending_read_jobs=max_pending_read_jobs,
        max_pending_write_jobs=max_pending_write_jobs,
        max_pending_write_bytes=max_pending_write_bytes,
    )


def _wait(tier, job_id, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for result in tier.get_finished_jobs():
            if result.job_id == job_id:
                return result
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


def _job(job_id, key, block_id, promotion):
    return JobMetadata(
        job_id=job_id,
        keys=[key],
        block_ids=np.array([block_id], dtype=np.int64),
        is_promotion=promotion,
        req_context=ReqContext(f"r{job_id}"),
    )


def _multi_job(job_id, keys, block_ids, promotion=False):
    return JobMetadata(
        job_id=job_id,
        keys=list(keys),
        block_ids=np.array(block_ids, dtype=np.int64),
        is_promotion=promotion,
        req_context=ReqContext(f"r{job_id}"),
    )


def test_ssd_whole_block_roundtrip_and_restart(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    expected = rows[1].copy()
    key = _key(7)
    tier = _tier(tmp_path, rows)

    tier.submit_store(_job(1, key, 1, False))
    assert _wait(tier, 1).success
    assert tier.lookup(key, ReqContext("lookup")) is True
    namespace_id = tier.namespace_id
    tier.shutdown()

    rows[2].fill(0)
    restarted = _tier(tmp_path, rows)
    assert restarted.namespace_id == namespace_id
    assert restarted.lookup(key, ReqContext("lookup2")) is True
    restarted.submit_load(_job(2, key, 2, True))
    assert _wait(restarted, 2).success
    np.testing.assert_array_equal(rows[2], expected)
    restarted.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_diagnostic_resident_receipt_transfers_same_lease_into_load(
    tmp_path, persistence_mode
):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    expected = rows[0].copy()
    key = _key(71)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success

    receipt = tier.acquire_diagnostic_resident_receipt(
        [key],
        request_id="r2",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=1,
    )
    assert tier.stats()["diagnostic_receipt_count"] == 1
    assert tier.stats()["active_key_ref_count"] == 1
    rows[2].fill(0)

    submission = tier.submit_load_with_diagnostic_receipt(
        _job(2, key, 2, True),
        receipt,
    )

    assert submission.lease_transferred
    assert submission.executor_enqueued
    assert tier.stats()["diagnostic_receipt_count"] == 0
    assert tier.stats()["active_key_ref_count"] == 1
    assert _wait(tier, 2).success
    assert tier.stats()["active_key_ref_count"] == 0
    np.testing.assert_array_equal(rows[2], expected)
    tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    acquired = [
        event
        for event in events
        if event["event"] == "diagnostic_ssd_receipt_acquired"
    ]
    transferred = [
        event
        for event in events
        if event["event"] == "diagnostic_ssd_receipt_transferred"
    ]
    assert acquired[-1]["receipt_id"] == receipt.receipt_id
    assert acquired[-1]["read_lease_acquired"] is True
    assert acquired[-1]["leased_key_count"] == 1
    assert transferred[-1]["receipt_id"] == receipt.receipt_id
    assert transferred[-1]["lease_transferred"] is True
    assert transferred[-1]["executor_enqueued"] is True


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_diagnostic_receipt_rejects_generation_change_without_load_or_leak(
    tmp_path, persistence_mode
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(72)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    receipt = tier.acquire_diagnostic_resident_receipt(
        [key],
        request_id="r2",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=2,
    )
    with tier._lock:
        tier._catalog[_key_text(key)].generation += 1
    rows[2].fill(31)
    before = rows[2].copy()

    with pytest.raises(DiagnosticReceiptError, match="generation"):
        tier.submit_load_with_diagnostic_receipt(
            _job(2, key, 2, True),
            receipt,
        )

    np.testing.assert_array_equal(rows[2], before)
    assert tier.stats()["diagnostic_receipt_count"] == 0
    assert tier.stats()["active_key_ref_count"] == 0
    assert 2 not in tier._jobs
    assert not tier.release_diagnostic_resident_receipt(
        receipt, reason="duplicate-release"
    )
    tier.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_diagnostic_queue_full_releases_consumed_receipt_immediately(
    tmp_path, persistence_mode, monkeypatch
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(75)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    receipt = tier.acquire_diagnostic_resident_receipt(
        [key],
        request_id="r2",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=4,
    )
    rows[2].fill(37)
    before = rows[2].copy()

    def reject_batch(*_args, **_kwargs):
        raise RuntimeError("queue full")

    monkeypatch.setattr(tier._executor, "submit_batch", reject_batch)
    submission = tier.submit_load_with_diagnostic_receipt(
        _job(2, key, 2, True),
        receipt,
    )

    assert not submission.lease_transferred
    assert not submission.executor_enqueued
    assert submission.failure_code == "queue_full"
    np.testing.assert_array_equal(rows[2], before)
    assert 2 not in tier._jobs
    stats = tier.stats()
    assert stats["diagnostic_receipt_count"] == 0
    assert stats["active_key_ref_count"] == 0
    assert stats["pending_read_bytes"] == 0
    tier.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
@pytest.mark.parametrize("error_type", [MemoryError, ValueError])
def test_diagnostic_submit_exception_rolls_back_pre_enqueue_ownership(
    tmp_path, persistence_mode, error_type, monkeypatch
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(76)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    receipt = tier.acquire_diagnostic_resident_receipt(
        [key],
        request_id="r2",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=5,
    )
    rows[2].fill(41)
    before = rows[2].copy()

    def reject_batch(*_args, **_kwargs):
        raise error_type("pre-enqueue failure")

    monkeypatch.setattr(tier._executor, "submit_batch", reject_batch)
    with pytest.raises(error_type, match="pre-enqueue failure"):
        tier.submit_load_with_diagnostic_receipt(
            _job(2, key, 2, True),
            receipt,
        )

    np.testing.assert_array_equal(rows[2], before)
    assert 2 not in tier._jobs
    stats = tier.stats()
    assert stats["diagnostic_receipt_count"] == 0
    assert stats["active_key_ref_count"] == 0
    assert stats["pending_read_jobs"] == 0
    assert stats["pending_read_bytes"] == 0
    assert stats["queued_read_blocks"] == 0
    tier.shutdown()


def test_diagnostic_receipt_acquisition_is_atomic_and_release_is_single_use(
    tmp_path,
):
    rows = np.arange(4 * 64, dtype=np.uint8).reshape(4, 64)
    key = _key(73)
    missing = _key(74)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success

    with pytest.raises(DiagnosticReceiptError, match="missing"):
        tier.acquire_diagnostic_resident_receipt(
            [key, missing],
            request_id="atomic",
            probe_nonce="probe",
            pair_nonce="pair",
            pair_index=3,
        )
    assert tier.stats()["active_key_ref_count"] == 0
    receipt = tier.acquire_diagnostic_resident_receipt(
        [key],
        request_id="released",
        probe_nonce="probe",
        pair_nonce="pair",
        pair_index=3,
    )
    assert tier.release_diagnostic_resident_receipt(
        receipt, reason="test"
    )
    assert not tier.release_diagnostic_resident_receipt(
        receipt, reason="duplicate"
    )
    assert tier.stats()["active_key_ref_count"] == 0
    tier.shutdown()


def test_policy_cost_uses_worker_latency_not_scheduler_poll_delay(
    tmp_path, monkeypatch
):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(70)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        store_admission_mode="all",
    )
    coordinator.observe_request([key], "cost-owner")
    coordinator.mark_cpu_resident(key, True)
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    try:
        tier.submit_store(_job(1, key, 1, False))
        pending = tier._jobs[1]
        outcome = pending.future.result(timeout=2.0)
        expected_worker_us = float(outcome.timings_us["total_worker_us"])

        monkeypatch.setattr(
            "src.integration.vllm.offloading.ssd_tier.time.monotonic_ns",
            lambda: pending.start_ns + 99_000_000_000,
        )
        assert list(tier.get_finished_jobs())[0].success

        assert coordinator.snapshot(key).ssd_store_cost_us == pytest.approx(
            expected_worker_us
        )
    finally:
        tier.shutdown()


def test_ssd_namespace_mismatch_is_a_miss(tmp_path):
    rows = np.arange(4 * 64, dtype=np.uint8).reshape(4, 64)
    key = _key(8)
    first = _tier(tmp_path, rows, namespace={"model": "a"})
    first.submit_store(_job(1, key, 0, False))
    assert _wait(first, 1).success
    first.shutdown()

    second = _tier(tmp_path, rows, namespace={"model": "b"})
    assert second.lookup(key, ReqContext("lookup")) is False
    second.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_ssd_corruption_fails_closed_without_modifying_destination(
    tmp_path, persistence_mode
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(9)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    if persistence_mode == "run":
        entry = next(iter(tier._catalog.values()))
        payload_offset = (
            entry.slot_index * tier._run_slot_size + tier._run_slot_size - 1
        )
        original = os.pread(tier._run_slab_fd, 1, payload_offset)
        os.pwrite(tier._run_slab_fd, bytes([original[0] ^ 0xFF]), payload_offset)
    else:
        block_file = next(
            (tmp_path / tier.namespace_id / "blocks").rglob("*.saver")
        )
        raw = bytearray(block_file.read_bytes())
        raw[-1] ^= 0xFF
        block_file.write_bytes(raw)

    rows[3].fill(17)
    before = rows[3].copy()
    tier.submit_load(_job(2, key, 3, True))
    assert not _wait(tier, 2).success
    np.testing.assert_array_equal(rows[3], before)

    assert tier.lookup(key, ReqContext("invalidated")) is False
    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    rejected = [event for event in events if event["event"] == "ssd_load_rejected"]
    assert rejected[-1]["failure_code"] == "checksum_mismatch"
    assert rejected[-1]["quarantined"] is (persistence_mode == "restart")
    assert bool(
        list((tmp_path / tier.namespace_id / "quarantine").glob("*.bad"))
    ) is (persistence_mode == "restart")
    rows[0] = np.arange(96, dtype=np.uint8)
    expected = rows[0].copy()
    tier.submit_store(_job(3, key, 0, False))
    assert _wait(tier, 3).success
    rows[3].fill(0)
    tier.submit_load(_job(4, key, 3, True))
    assert _wait(tier, 4).success
    np.testing.assert_array_equal(rows[3], expected)
    tier.shutdown()


def test_run_slab_corruption_reconciles_catalog_slot_and_backing_state(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(60)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        backing_mode="deferred",
        store_admission_mode="all",
    )
    coordinator.mark_cpu_resident(key, True)
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        capacity=200,
        persistence_mode="run",
    )
    try:
        assert tier._run_slot_count == 1
        tier.submit_store(_job(5, key, 0, False))
        assert _wait(tier, 5).success
        original_slot = next(iter(tier._catalog.values())).slot_index
        assert coordinator.snapshot(key).ssd_resident is True

        payload_offset = (
            original_slot * tier._run_slot_size + tier._run_slot_size - 1
        )
        original = os.pread(tier._run_slab_fd, 1, payload_offset)
        os.pwrite(tier._run_slab_fd, bytes([original[0] ^ 0xFF]), payload_offset)
        rows[3].fill(29)
        before = rows[3].copy()

        tier.submit_load(_job(6, key, 3, True))
        assert not _wait(tier, 6).success

        np.testing.assert_array_equal(rows[3], before)
        assert tier.lookup(key, ReqContext("corrupt-miss")) is False
        assert tier.stats()["blocks"] == 0
        assert tier.stats()["used_bytes"] == 0
        assert tier._run_free_slots == [original_slot]
        state = coordinator.snapshot(key)
        assert state.ssd_resident is False
        assert state.ssd_backing_state == "evicted"
        assert coordinator.should_schedule_backing(key)
        coordinator.request_urgent_backing([key])
        assert coordinator.urgent_backing_keys() == (key,)

        rows[1] = np.arange(96, dtype=np.uint8)[::-1]
        expected = rows[1].copy()
        tier.submit_store(_job(7, key, 1, False))
        assert _wait(tier, 7).success
        assert next(iter(tier._catalog.values())).slot_index == original_slot
        assert coordinator.snapshot(key).ssd_resident is True
        rows[2].fill(0)
        tier.submit_load(_job(8, key, 2, True))
        assert _wait(tier, 8).success
        np.testing.assert_array_equal(rows[2], expected)
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    ("persistence_mode", "checksum_algorithm"),
    [("run", "crc32"), ("restart", "blake2b-128")],
)
def test_ssd_checksum_matches_persistence_contract(
    tmp_path, persistence_mode, checksum_algorithm
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(19)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success

    if persistence_mode == "run":
        entry = next(iter(tier._catalog.values()))
        assert entry.checksum == tier._checksum(rows[0])
        assert tier.stats()["backend"] == "run-slab-v1"
    else:
        block_file = next(
            (tmp_path / tier.namespace_id / "blocks").rglob("*.saver")
        )
        header, payload = tier._decode_file(block_file, expected_key=None)
        assert header["checksum_algorithm"] == checksum_algorithm
        assert header["checksum"] == tier._checksum(payload)
    assert (
        json.loads((tmp_path / tier.namespace_id / "namespace.json").read_text())[
            "ssd_checksum_algorithm"
        ]
        == checksum_algorithm
    )
    tier.shutdown()


def test_restart_identity_codec_header_and_legacy_identity_header_are_readable(
    tmp_path,
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(20)
    tier = _tier(tmp_path, rows, persistence_mode="restart")
    try:
        encoded, checksum = tier._encode_file(key, memoryview(rows[0]))
        header, payload = tier._decode_bytes(encoded, expected_key=_key_text(key))
        assert header["codec_requested"] == "identity"
        assert header["codec_effective"] == "identity"
        assert header["codec_version"] == 1
        assert header["encoded_size"] == rows.shape[1]
        np.testing.assert_array_equal(np.frombuffer(payload, dtype=np.uint8), rows[0])

        legacy_header = dict(header)
        legacy_header["codec_requested"] = "none"
        legacy_header["codec_effective"] = "none"
        legacy_header.pop("codec_version")
        legacy_header.pop("encoded_size")
        serialized = json.dumps(
            legacy_header, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        legacy = (
            _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(serialized))
            + serialized
            + bytes(rows[0])
        )
        decoded_header, decoded_payload = tier._decode_bytes(
            legacy, expected_key=_key_text(key)
        )
        assert decoded_header["codec_requested"] == "none"
        assert tier._checksum(decoded_payload) == checksum
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown_codec",
        "unknown_version",
        "encoded_size_mismatch",
        "noncanonical_payload_size",
    ],
)
def test_restart_invalid_codec_header_fails_closed_without_cpu_commit(
    tmp_path, mutation
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(21)
    tier = _tier(tmp_path, rows, persistence_mode="restart")
    try:
        tier.submit_store(_job(1, key, 0, False))
        assert _wait(tier, 1).success
        block_file = next(
            (tmp_path / tier.namespace_id / "blocks").rglob("*.saver")
        )
        raw = block_file.read_bytes()
        _magic, _version, header_size = _PREFIX.unpack_from(raw)
        header_offset = _PREFIX.size
        header_end = header_offset + header_size
        header = json.loads(raw[header_offset:header_end])
        if mutation == "unknown_codec":
            header["codec_effective"] = "unknown"
        elif mutation == "unknown_version":
            header["codec_version"] = 2
        elif mutation == "encoded_size_mismatch":
            header["encoded_size"] = rows.shape[1] - 1
        else:
            header["payload_size"] = str(rows.shape[1])
        serialized = json.dumps(
            header, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        block_file.write_bytes(
            _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(serialized))
            + serialized
            + raw[header_end:]
        )

        rows[3].fill(37)
        before = rows[3].copy()
        tier.submit_load(_job(2, key, 3, True))
        assert not _wait(tier, 2).success
        np.testing.assert_array_equal(rows[3], before)
        assert tier.lookup(key, ReqContext(f"invalid-codec-{mutation}")) is False
    finally:
        tier.shutdown()


def test_restart_isolates_legacy_identity_namespace_and_writes_only_v1(
    tmp_path,
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    expected = rows[0].copy()
    key = _key(22)
    first = _tier(tmp_path, rows, persistence_mode="restart")
    first.submit_store(_job(1, key, 0, False))
    assert _wait(first, 1).success
    current_root = tmp_path / first.namespace_id
    legacy_root = tmp_path / first._legacy_namespace_id
    block_file = next((current_root / "blocks").rglob("*.saver"))
    raw = block_file.read_bytes()
    _magic, _version, header_size = _PREFIX.unpack_from(raw)
    header_offset = _PREFIX.size
    header_end = header_offset + header_size
    header = json.loads(raw[header_offset:header_end])
    header["namespace"] = first._legacy_namespace_id
    header["codec_requested"] = "none"
    header["codec_effective"] = "none"
    header.pop("codec_version")
    header.pop("encoded_size")
    serialized = json.dumps(
        header, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    block_file.write_bytes(
        _PREFIX.pack(_MAGIC, _SCHEMA_VERSION, len(serialized))
        + serialized
        + raw[header_end:]
    )
    legacy_namespace = dict(first._namespace)
    legacy_namespace.pop("ssd_codec")
    first.shutdown()
    current_root.rename(legacy_root)
    (legacy_root / "namespace.json").write_text(
        json.dumps(legacy_namespace, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    restarted = _tier(tmp_path, rows, persistence_mode="restart")
    try:
        assert restarted.namespace_id != first._legacy_namespace_id
        assert restarted.lookup(key, ReqContext("legacy-isolated")) is False
        assert json.loads(
            (tmp_path / restarted.namespace_id / "namespace.json").read_text()
        )["ssd_codec"] == IdentityCodec().namespace_identity

        new_key = _key(23)
        rows[1] = expected
        restarted.submit_store(_job(2, new_key, 1, False))
        assert _wait(restarted, 2).success
        assert restarted.lookup(new_key, ReqContext("v1-current")) is True
        assert list(legacy_root.joinpath("blocks").rglob("*.saver"))
        assert list(
            (tmp_path / restarted.namespace_id / "blocks").rglob("*.saver")
        )
        current_namespace_id = restarted.namespace_id
    finally:
        restarted.shutdown()

    again = _tier(tmp_path, rows, persistence_mode="restart")
    try:
        assert again.namespace_id == current_namespace_id
        assert again.lookup(new_key, ReqContext("v1-restart")) is True
        assert again.lookup(key, ReqContext("legacy-still-isolated")) is False
    finally:
        again.shutdown()


def test_ssd_capacity_evicts_oldest_complete_file(tmp_path):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    probe = _tier(tmp_path, rows)
    encoded_size = len(probe._encode_file(_key(1), bytes(rows[0]))[0])
    probe.shutdown()
    tier = _tier(tmp_path, rows, capacity=encoded_size * 2 + 16)
    keys = [_key(1), _key(2), _key(3)]
    for index, key in enumerate(keys):
        tier.submit_store(_job(index + 1, key, index, False))
        assert _wait(tier, index + 1).success

    assert tier.stats()["blocks"] == 2
    assert tier.lookup(keys[0], ReqContext("old")) is False
    assert tier.lookup(keys[1], ReqContext("middle")) is True
    assert tier.lookup(keys[2], ReqContext("new")) is True
    tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    evictions = [event for event in events if event["event"] == "ssd_evict_complete"]
    assert evictions[-1]["key_id"].startswith(bytes([1]).hex())
    assert evictions[-1]["blocks"] == 1
    assert evictions[-1]["bytes"] == encoded_size


def test_restart_removes_partial_temp_and_quarantines_bad_orphan(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    tier = _tier(tmp_path, rows)
    root = tmp_path / tier.namespace_id
    blocks = root / "blocks"
    partial = blocks / "aa" / "bb" / "partial.saver.tmp.1"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"partial")
    orphan = blocks / "cc" / "dd" / "bad.saver"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"not-a-valid-block")
    tier.shutdown()

    restarted = _tier(tmp_path, rows)
    assert not partial.exists()
    assert not orphan.exists()
    assert list((root / "quarantine").glob("bad.saver.*.bad"))
    restarted.shutdown()


def test_restart_does_not_trust_index_row_with_wrong_file_size(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(17)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    block_file = next((tmp_path / tier.namespace_id / "blocks").rglob("*.saver"))
    block_file.write_bytes(block_file.read_bytes()[:-1])
    tier.shutdown()

    restarted = _tier(tmp_path, rows)
    assert restarted.lookup(key, ReqContext("after-corruption")) is False
    assert not block_file.exists()
    assert list((tmp_path / tier.namespace_id / "quarantine").glob("*.bad"))
    restarted.shutdown()


def test_duplicate_store_does_not_report_physical_payload_bytes(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(22)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    tier.submit_store(_job(2, key, 1, False))
    assert _wait(tier, 2).success
    tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if '"event":"ssd_store_complete"' in line
    ]
    assert events[-1]["attempted_blocks"] == 1
    assert events[-1]["completed_blocks"] == 0
    assert events[-1]["bytes"] == 0
    assert events[-1]["attempted_key_ids"] == events[-1]["key_ids"]
    assert events[-1]["completed_key_ids"] == []
    assert events[-1]["skipped_existing_key_ids"] == events[-1]["key_ids"]


def test_restart_overlapping_store_coalesces_pending_key_and_writes_new_key(
    tmp_path, monkeypatch
):
    rows = np.arange(6 * 128, dtype=np.uint8).reshape(6, 128)
    pending_key = _key(73)
    new_key = _key(74)
    tier = _tier(tmp_path, rows, persistence_mode="restart")
    started = threading.Event()
    release = threading.Event()
    physical_calls = []
    real_store = tier._store_block

    def blocked_first_store(key, *args):
        physical_calls.append(key)
        if key == pending_key:
            started.set()
            assert release.wait(3.0)
        return real_store(key, *args)

    monkeypatch.setattr(tier, "_store_block", blocked_first_store)
    try:
        tier.submit_store(_job(73, pending_key, 0, False))
        assert started.wait(1.0)
        tier.submit_store(_multi_job(74, (pending_key, new_key), (0, 1)))

        assert _wait(tier, 74).success
        assert physical_calls.count(pending_key) == 1
        assert physical_calls.count(new_key) == 1
        assert tier.lookup(new_key, ReqContext("new-key")) is True

        release.set()
        assert _wait(tier, 73).success
        assert tier.lookup(pending_key, ReqContext("pending-key")) is True
        assert tier._active_keys == set()
        assert tier._active_key_refs == {}
    finally:
        release.set()
        tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if '"event":"ssd_store_complete"' in line
    ]
    second = next(event for event in events if event["attempted_blocks"] == 2)
    assert second["completed_blocks"] == 1
    assert second["skipped_pending_key_ids"] == [
        f"{pending_key[:-4].hex()}:g0"
    ]


def test_ssd_events_identify_exact_completed_load_and_store_keys(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(25)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0, False))
    assert _wait(tier, 1).success
    rows[2].fill(0)
    tier.submit_load(_job(2, key, 2, True))
    assert _wait(tier, 2).success
    tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if '"event":"ssd_' in line
    ]
    store = next(event for event in events if event["event"] == "ssd_store_complete")
    load = next(event for event in events if event["event"] == "ssd_load_complete")
    published = next(
        event for event in events if event["event"] == "ssd_store_published"
    )
    assert store["completed_key_ids"] == store["attempted_key_ids"]
    assert store["skipped_existing_key_ids"] == []
    assert published["key_id"] == store["completed_key_ids"][0]
    assert load["completed_key_ids"] == load["attempted_key_ids"]
    assert load["skipped_existing_key_ids"] == []
    assert store["origin"] == "foreground_store"
    assert load["origin"] == "promotion_load"


def test_enospc_store_does_not_publish_index_or_file(tmp_path, monkeypatch):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(23)
    tier = _tier(tmp_path, rows)

    def fail_write(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(tier, "_writev_all", fail_write)
    tier.submit_store(_job(1, key, 0, False))
    assert not _wait(tier, 1).success
    assert tier.lookup(key, ReqContext("missing")) is False
    assert not list((tmp_path / tier.namespace_id / "blocks").rglob("*.saver"))
    tier.shutdown()


def test_write_all_retries_partial_os_writes(tmp_path, monkeypatch):
    payload = bytes(range(251)) * 4
    target = tmp_path / "partial-write.bin"
    real_write = __import__("os").write

    def partial_write(fd, data):
        return real_write(fd, data[:7])

    monkeypatch.setattr("src.integration.vllm.offloading.ssd_tier.os.write", partial_write)
    SAVERSSDSecondaryTier._write_all(target, payload)
    assert target.read_bytes() == payload


def test_writev_all_retries_partial_os_writes(tmp_path, monkeypatch):
    target = tmp_path / "partial-writev.bin"
    payloads = (b"header-", bytes(range(251)) * 4)
    real_write = os.write

    def partial_writev(fd, vectors):
        raw = b"".join(bytes(vector) for vector in vectors)
        return real_write(fd, raw[:7])

    monkeypatch.setattr(
        "src.integration.vllm.offloading.ssd_tier.os.writev", partial_writev
    )
    SAVERSSDSecondaryTier._writev_all(target, payloads, sync_data=False)
    assert target.read_bytes() == b"".join(payloads)


@pytest.mark.skipif(not hasattr(os, "pwritev"), reason="pwritev is unavailable")
def test_run_slab_pwrite_retries_partial_os_writes(tmp_path, monkeypatch):
    target = tmp_path / "partial-pwritev.bin"
    fd = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    header = b"header-"
    payload = memoryview(bytes(range(251)) * 2)
    real_pwrite = os.pwrite

    def partial_pwritev(actual_fd, vectors, offset):
        raw = b"".join(bytes(vector) for vector in vectors)
        return real_pwrite(actual_fd, raw[:5], offset)

    monkeypatch.setattr(
        "src.integration.vllm.offloading.ssd_tier.os.pwritev", partial_pwritev
    )
    try:
        SAVERSSDSecondaryTier._pwrite_header_payload(fd, header, payload, 0)
        assert os.pread(fd, len(header) + len(payload), 0) == header + payload
    finally:
        payload.release()
        os.close(fd)


def test_writev_all_rejects_zero_write(tmp_path, monkeypatch):
    target = tmp_path / "zero-writev.bin"

    def zero_writev(*_args, **_kwargs):
        return 0

    monkeypatch.setattr(
        "src.integration.vllm.offloading.ssd_tier.os.writev", zero_writev
    )
    with pytest.raises(OSError, match="short SSD write"):
        SAVERSSDSecondaryTier._writev_all(target, (b"payload",), sync_data=False)


def test_short_write_failure_has_stable_reason_code():
    assert (
        SAVERSSDSecondaryTier._failure_code(OSError("short SSD write"))
        == "short_write"
    )


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_injected_short_write_never_publishes_ssd_state_and_cpu_can_fail_open(
    tmp_path, persistence_mode
):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(87)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.mark_cpu_resident(key, True)
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        fault_mode="short_write_after_partial",
        persistence_mode=persistence_mode,
    )
    try:
        tier.submit_store(_job(87, key, 0, False))
        assert not _wait(tier, 87).success
        assert tier.lookup(key, ReqContext("short-write-miss")) is False
        assert tier.stats()["blocks"] == 0
        state = coordinator.snapshot(key)
        assert state.cpu_resident is True
        assert state.ssd_resident is False
        assert state.ssd_backing_state == "failed"
        if persistence_mode == "run":
            assert len(tier._run_free_slots) == tier._run_slot_count
            assert not tier._catalog
        else:
            assert not list((tmp_path / tier.namespace_id / "blocks").rglob("*.saver"))
            assert not list((tmp_path / tier.namespace_id / "blocks").rglob("*.tmp.*"))
            assert tier._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0] == 0
    finally:
        tier.shutdown()


def test_diagnostic_queue_saturation_is_bounded_releases_and_preserves_read_priority(
    tmp_path,
):
    rows = np.arange(6 * 128, dtype=np.uint8).reshape(6, 128)
    readable_key, blocked_key, skipped_key = _key(88), _key(89), _key(90)
    writer = _tier(tmp_path, rows, persistence_mode="restart")
    try:
        writer.submit_store(_job(88, readable_key, 0, False))
        assert _wait(writer, 88).success
    finally:
        writer.shutdown()

    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    for key in (blocked_key, skipped_key):
        coordinator.mark_cpu_resident(key, True)
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        fault_mode="queue_saturation",
        persistence_mode="restart",
    )
    try:
        assert tier.stats()["max_pending_write_jobs"] == 1
        tier.submit_store(_job(89, blocked_key, 1, False))
        assert tier._fault_injector.wait_for_queue_saturation(1.0)

        rows[4].fill(0)
        tier.submit_load(_job(90, readable_key, 4, True))
        assert _wait(tier, 90).success
        np.testing.assert_array_equal(rows[4], rows[0])

        tier.submit_store(_job(91, skipped_key, 2, False))
        assert _wait(tier, 91).success
        assert tier.lookup(skipped_key, ReqContext("queue-skip")) is False
        skipped_state = coordinator.snapshot(skipped_key)
        assert skipped_state.cpu_resident is True
        assert skipped_state.ssd_resident is False
        assert skipped_state.last_action == "ssd_store_skipped"
        assert _wait(tier, 89).success
        assert tier.lookup(blocked_key, ReqContext("queue-published")) is True
    finally:
        tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    completion = next(
        event
        for event in events
        if event.get("event") == "ssd_store_complete"
        and event.get("job_id") == 91
    )
    assert completion["success"] is True
    assert completion["failure_code"] == "write_backpressure"
    assert completion["resource_skipped_key_ids"] == [_key_text(skipped_key)]


def test_queue_saturation_shutdown_releases_blocked_writer(tmp_path):
    rows = np.arange(3 * 128, dtype=np.uint8).reshape(3, 128)
    tier = _tier(
        tmp_path,
        rows,
        fault_mode="queue_saturation",
        persistence_mode="run",
    )
    tier.submit_store(_job(92, _key(91), 0, False))
    assert tier._fault_injector.wait_for_queue_saturation(1.0)
    closer = threading.Thread(target=tier.shutdown)
    closer.start()
    closer.join(timeout=1.0)
    assert not closer.is_alive()


def test_shutdown_drains_pending_store_before_restart(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(24)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(1, key, 0, False))
    tier.shutdown()

    restarted = _tier(tmp_path, rows)
    assert restarted.lookup(key, ReqContext("after-shutdown")) is True
    restarted.shutdown()


class _CPUOnlyStoreEngine(SAVERPolicyEngine):
    def decide_store(self, signals):
        return SAVERDecision(
            "store",
            True,
            Tier.CPU,
            1.0,
            "cpu_only",
            backing_tier=None,
        )


class _RejectLoadEngine(SAVERPolicyEngine):
    def decide_load(self, signals, *, saved_tokens):
        return SAVERDecision("load", False, None, -1.0, "recompute_preferred")


def test_policy_can_skip_ssd_publication_without_failing_parent_job(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(27)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        engine=_CPUOnlyStoreEngine(),
    )
    coordinator.observe_request([key], "r1")
    assert coordinator.decide_store(key).backing_tier is None
    tier = _tier(tmp_path, rows, coordinator=coordinator)

    tier.submit_store(_job(1, key, 0, False))

    assert _wait(tier, 1).success
    assert tier.stats()["blocks"] == 0
    assert tier.lookup(key, ReqContext("missing")) is False
    tier.shutdown()


def test_policy_can_reject_ssd_load_without_deleting_valid_payload(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(28)
    writer = _tier(tmp_path, rows)
    writer.submit_store(_job(1, key, 0, False))
    assert _wait(writer, 1).success
    namespace_id = writer.namespace_id
    writer.shutdown()

    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        ssd_enabled=True,
        engine=_RejectLoadEngine(),
    )
    reader = _tier(tmp_path, rows, coordinator=coordinator)

    assert reader.namespace_id == namespace_id
    assert reader.lookup_for_plan(key, ReqContext("planned")) is True
    assert reader.lookup(key, ReqContext("rejected")) is False
    assert reader.stats()["blocks"] == 1
    assert coordinator.snapshot(key).ssd_resident
    reader.shutdown()


def test_fault_after_publish_is_reconciled_as_valid_orphan(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(29)
    tier = _tier(tmp_path, rows, fault_mode="error_after_publish")

    tier.submit_store(_job(1, key, 0, False))

    assert not _wait(tier, 1).success
    assert tier.lookup(key, ReqContext("before-restart")) is False
    tier.shutdown()
    restarted = _tier(tmp_path, rows)
    assert restarted.lookup(key, ReqContext("after-restart")) is True
    restarted.shutdown()


def test_injected_load_cancellation_preserves_destination(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(30)
    writer = _tier(tmp_path, rows)
    writer.submit_store(_job(1, key, 0, False))
    assert _wait(writer, 1).success
    writer.shutdown()

    rows[3].fill(19)
    before = rows[3].copy()
    reader = _tier(tmp_path, rows, fault_mode="cancel_before_load_commit")
    reader.submit_load(_job(2, key, 3, True))

    assert not _wait(reader, 2).success
    np.testing.assert_array_equal(rows[3], before)
    assert reader.lookup(key, ReqContext("still-valid")) is True
    reader.shutdown()

    rejected = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if '"event":"ssd_load_complete"' in line
    ]
    assert rejected[-1]["failure_code"] == "canceled"
    assert rejected[-1]["quarantined"] is False


def test_restart_worker_cancellation_is_not_reported_as_quarantine(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(31)
    key_text = f"{key[:-4].hex()}:g0"
    tier = _tier(tmp_path, rows, persistence_mode="restart")
    tier.submit_store(_job(31, key, 0, False))
    assert _wait(tier, 31).success
    path = tier._absolute_path(tier._catalog[key_text].relpath)
    canceled = threading.Event()
    canceled.set()

    outcome = tier._load_block(
        key,
        3,
        path,
        time.monotonic_ns(),
        bytearray(128),
        0,
        canceled,
    )

    assert outcome.success is False
    assert outcome.failure_code == "canceled"
    assert outcome.quarantined is False
    assert path.is_file()
    assert tier.lookup(key, ReqContext("still-present")) is True
    tier.shutdown()


def test_run_mode_skips_data_and_directory_sync(tmp_path, monkeypatch):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    tier = _tier(tmp_path, rows, persistence_mode="run")
    calls = {"data": 0, "directory": 0}

    def record_data_sync(_fd):
        calls["data"] += 1

    def record_directory_sync(_path):
        calls["directory"] += 1

    monkeypatch.setattr(
        "src.integration.vllm.offloading.ssd_tier.os.fdatasync",
        record_data_sync,
    )
    monkeypatch.setattr(tier, "_fsync_dir", record_directory_sync)

    tier.submit_store(_job(41, _key(41), 0, False))

    assert _wait(tier, 41).success
    assert calls == {"data": 0, "directory": 0}
    tier.shutdown()


def test_run_slab_roundtrips_multiple_blocks_with_bounded_stripes(
    tmp_path, monkeypatch
):
    rows = np.arange(7 * 128, dtype=np.uint8).reshape(7, 128)
    keys = (_key(51), _key(52), _key(53))
    source_ids = (0, 2, 4)
    destination_ids = (6, 3, 1)
    expected = [rows[index].copy() for index in source_ids]
    tier = _tier(tmp_path, rows, persistence_mode="run")
    tier._io_stripe_bytes = tier._run_slot_size
    expected_stripes = math.ceil(
        len(keys) * tier._run_slot_size / tier._io_stripe_bytes
    )
    submitted = []
    real_submit_batch = tier._executor.submit_batch

    def record_submit_batch(direction, calls, *, job_id=None):
        submitted.append(
            (
                direction,
                job_id,
                len(calls),
                [len(args[0]) for _function, args in calls],
            )
        )
        return real_submit_batch(direction, calls, job_id=job_id)

    monkeypatch.setattr(tier._executor, "submit_batch", record_submit_batch)
    try:
        tier.submit_store(_multi_job(51, keys, source_ids))
        assert _wait(tier, 51).success
        for block_id in destination_ids:
            rows[block_id].fill(0)

        tier.submit_load(_multi_job(52, keys, destination_ids, promotion=True))
        assert _wait(tier, 52).success

        assert submitted == [
            ("store", 51, expected_stripes, [1, 1, 1]),
            ("load", 52, expected_stripes, [1, 1, 1]),
        ]
        assert all(task_count <= len(keys) for _, _, task_count, _ in submitted)
        for block_id, payload in zip(destination_ids, expected):
            np.testing.assert_array_equal(rows[block_id], payload)
        assert tier.stats()["backend"] == "run-slab-v1"
    finally:
        tier.shutdown()


def test_run_slab_multistripe_store_and_load_fail_atomically(
    tmp_path, monkeypatch
):
    rows = np.arange(7 * 128, dtype=np.uint8).reshape(7, 128)
    keys = (_key(62), _key(63), _key(64))
    tier = _tier(tmp_path, rows, persistence_mode="run")
    tier._io_stripe_bytes = tier._run_slot_size
    real_store_stripe = tier._run_store_stripe

    def fail_middle_store(assignments, enqueued_ns):
        if assignments[0][0] == keys[1]:
            raise OSError(errno.EIO, "injected stripe failure")
        return real_store_stripe(assignments, enqueued_ns)

    monkeypatch.setattr(tier, "_run_store_stripe", fail_middle_store)
    try:
        tier.submit_store(_multi_job(59, keys, (0, 1, 2)))
        assert not _wait(tier, 59).success
        assert tier.stats()["blocks"] == 0
        assert tier.stats()["used_bytes"] == 0
        assert len(tier._run_free_slots) == tier._run_slot_count

        monkeypatch.setattr(tier, "_run_store_stripe", real_store_stripe)
        tier.submit_store(_multi_job(60, keys, (0, 1, 2)))
        assert _wait(tier, 60).success
        assert tier.stats()["blocks"] == len(keys)

        corrupt_entry = tier._catalog[f"{keys[1][:-4].hex()}:g0"]
        payload_offset = (
            corrupt_entry.slot_index * tier._run_slot_size
            + tier._run_slot_size
            - 1
        )
        original = os.pread(tier._run_slab_fd, 1, payload_offset)
        os.pwrite(tier._run_slab_fd, bytes([original[0] ^ 0xFF]), payload_offset)
        destination_ids = (3, 4, 5)
        for block_id, fill in zip(destination_ids, (17, 29, 41)):
            rows[block_id].fill(fill)
        before = [rows[block_id].copy() for block_id in destination_ids]

        tier.submit_load(_multi_job(61, keys, destination_ids, promotion=True))
        assert not _wait(tier, 61).success
        for block_id, payload in zip(destination_ids, before):
            np.testing.assert_array_equal(rows[block_id], payload)
    finally:
        tier.shutdown()


def test_run_slab_capacity_eviction_reuses_the_reclaimed_slot(tmp_path):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    keys = (_key(54), _key(55), _key(56))
    capacity = 2 * (rows.shape[1] + 60)
    tier = _tier(tmp_path, rows, capacity=capacity, persistence_mode="run")
    key_ids = [f"{key[:-4].hex()}:g0" for key in keys]
    try:
        tier.submit_store(_job(53, keys[0], 0, False))
        assert _wait(tier, 53).success
        first_slot = tier._catalog[key_ids[0]].slot_index

        tier.submit_store(_job(54, keys[1], 1, False))
        assert _wait(tier, 54).success
        second_slot = tier._catalog[key_ids[1]].slot_index
        assert first_slot != second_slot

        tier.submit_store(_job(55, keys[2], 2, False))
        assert _wait(tier, 55).success

        assert tier.lookup(keys[0], ReqContext("evicted")) is False
        assert tier.lookup(keys[1], ReqContext("retained")) is True
        assert tier.lookup(keys[2], ReqContext("inserted")) is True
        assert tier._catalog[key_ids[2]].slot_index == first_slot
        assert len(tier._run_free_slots) == 0
        assert tier.stats()["blocks"] == 2
    finally:
        tier.shutdown()


def test_run_slab_store_failure_does_not_publish_or_leak_capacity(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    keys = (_key(57), _key(58))
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode="run",
        fault_mode="enospc_before_write",
    )
    try:
        tier.submit_store(_multi_job(56, keys, (0, 1)))
        result = _wait(tier, 56)

        assert not result.success
        assert all(tier.lookup(key, ReqContext("failed")) is False for key in keys)
        assert tier._active_keys == set()
        assert len(tier._run_free_slots) == tier._run_slot_count
        assert tier.stats()["blocks"] == 0
        assert tier.stats()["used_bytes"] == 0
        assert tier.stats()["reserved_bytes"] == 0
        assert tier.stats()["pending_jobs"] == 0
    finally:
        tier.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_enospc_store_failure_records_resource_skipped_keys(
    tmp_path, persistence_mode
):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    keys = (_key(59), _key(60))
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode=persistence_mode,
        fault_mode="enospc_before_write",
    )
    key_ids = {f"{key[:-4].hex()}:g0" for key in keys}
    try:
        tier.submit_store(_multi_job(57, keys, (0, 1)))
        result = _wait(tier, 57)
        assert not result.success
    finally:
        tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
        if '"event":"ssd_store_complete"' in line
    ]
    assert events
    assert events[-1]["job_id"] == 57
    assert events[-1]["failure_code"] == "enospc"
    assert set(events[-1]["attempted_key_ids"]) == key_ids
    completed = set(events[-1]["completed_key_ids"])
    resource_skipped = set(events[-1]["resource_skipped_key_ids"])
    assert completed.isdisjoint(resource_skipped)
    assert completed | resource_skipped == key_ids
    if persistence_mode == "run":
        assert completed == set()
        assert resource_skipped == key_ids
    else:
        assert resource_skipped == {events[-1]["failed_key"]}


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_read_byte_budget_rejects_second_staging_working_set(
    tmp_path, monkeypatch, persistence_mode
):
    rows = np.arange(6 * 128, dtype=np.uint8).reshape(6, 128)
    keys = (_key(71), _key(72))
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode=persistence_mode,
        max_pending_read_bytes=128,
    )
    tier.submit_store(_multi_job(70, keys, (0, 1)))
    assert _wait(tier, 70).success

    started = threading.Event()
    release = threading.Event()
    target_name = (
        "_run_load_stripe" if persistence_mode == "run" else "_load_block"
    )
    real_load = getattr(tier, target_name)

    def blocked_load(*args, **kwargs):
        started.set()
        assert release.wait(3.0)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(tier, target_name, blocked_load)
    try:
        tier.submit_load(_job(71, keys[0], 4, True))
        assert started.wait(1.0)
        assert tier.stats()["pending_read_bytes"] == 128
        assert tier.stats()["active_read_ref_count"] == 1
        assert tier.stats()["active_write_ref_count"] == 0

        tier.submit_load(_job(72, keys[1], 5, True))
        assert not _wait(tier, 72).success
        assert tier.stats()["pending_read_bytes"] == 128

        release.set()
        assert _wait(tier, 71).success
        assert tier.stats()["pending_read_bytes"] == 0
        assert tier.stats()["active_read_ref_count"] == 0
    finally:
        release.set()
        tier.shutdown()


@pytest.mark.parametrize("persistence_mode", ["run", "restart"])
def test_staging_allocation_failure_releases_read_claims(
    tmp_path, monkeypatch, persistence_mode
):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(75)
    tier = _tier(tmp_path, rows, persistence_mode=persistence_mode)
    tier.submit_store(_job(75, key, 0, False))
    assert _wait(tier, 75).success

    def fail_allocation(_size):
        raise MemoryError("injected staging allocation failure")

    monkeypatch.setattr(tier, "_allocate_load_staging", fail_allocation)
    try:
        tier.submit_load(_job(76, key, 3, True))
        assert not _wait(tier, 76).success
        assert tier.stats()["pending_read_bytes"] == 0
        assert tier.stats()["pending_read_jobs"] == 0
        assert tier._active_keys == set()
        assert tier._active_key_refs == {}
    finally:
        tier.shutdown()


def test_run_corruption_retires_slot_until_last_active_reader_releases(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(76)
    key_text = f"{key[:-4].hex()}:g0"
    tier = _tier(tmp_path, rows, persistence_mode="run")
    tier.submit_store(_job(77, key, 0, False))
    assert _wait(tier, 77).success
    slot = tier._catalog[key_text].slot_index

    try:
        with tier._lock:
            tier._hold_active_keys_locked((key_text,))
            tier._remove_catalog_key_locked(key_text)
            assert tier._retired_run_slots == {key_text: slot}
            assert slot not in tier._run_free_slots

            tier._release_active_keys_locked((key_text,))
            assert tier._retired_run_slots == {}
            assert tier._run_free_slots.count(slot) == 1
    finally:
        tier.shutdown()


def test_run_backpressure_does_not_mark_another_jobs_pending_key_failed(
    tmp_path, monkeypatch
):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    pending_key = _key(77)
    new_key = _key(78)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.observe_request((pending_key, new_key), "run-pending")
    for key in (pending_key, new_key):
        coordinator.mark_cpu_resident(key, True)
        assert coordinator.decide_store(key).backing_tier == Tier.SSD
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode="run",
        coordinator=coordinator,
        max_pending_write_jobs=1,
    )
    started = threading.Event()
    release = threading.Event()
    real_store = tier._run_store_stripe

    def blocked_store(*args):
        started.set()
        assert release.wait(3.0)
        return real_store(*args)

    monkeypatch.setattr(tier, "_run_store_stripe", blocked_store)
    try:
        tier.submit_store(_job(78, pending_key, 0, False))
        assert started.wait(1.0)
        assert coordinator._state(pending_key).ssd_backing_state == "inflight"
        assert tier.stats()["active_read_ref_count"] == 0
        assert tier.stats()["active_write_ref_count"] == 1

        tier.submit_store(_multi_job(79, (pending_key, new_key), (0, 1)))
        assert _wait(tier, 79).success
        assert coordinator._state(pending_key).ssd_backing_state == "inflight"
        assert coordinator._state(new_key).ssd_backing_state == "failed"

        release.set()
        assert _wait(tier, 78).success
        assert coordinator._state(pending_key).ssd_backing_state == "resident"
        assert tier.stats()["active_write_ref_count"] == 0
    finally:
        release.set()
        tier.shutdown()


def test_run_resident_duplicate_is_not_mislabeled_as_write_backpressure(
    tmp_path, monkeypatch
):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    resident_key, blocker_key = _key(83), _key(84)
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode="run",
        max_pending_write_jobs=1,
    )
    tier.submit_store(_job(83, resident_key, 0, False))
    assert _wait(tier, 83).success
    started = threading.Event()
    release = threading.Event()
    real_store = tier._run_store_stripe

    def blocked_store(*args):
        started.set()
        assert release.wait(3.0)
        return real_store(*args)

    monkeypatch.setattr(tier, "_run_store_stripe", blocked_store)
    try:
        tier.submit_store(_job(84, blocker_key, 1, False))
        assert started.wait(1.0)
        tier.submit_store(_job(85, resident_key, 0, False))
        assert _wait(tier, 85).success
        tier._metrics.flush()
        completions = [
            json.loads(line)
            for path in (tmp_path / "metrics").glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("event") == "ssd_store_complete"
        ]
        duplicate = next(
            event
            for event in completions
            if event.get("skipped_existing_key_ids")
            == [_key_text(resident_key)]
        )
        assert duplicate["failure_code"] == ""
        assert duplicate["resource_skipped_key_ids"] == []
    finally:
        release.set()
        assert _wait(tier, 84).success
        tier.shutdown()


@pytest.mark.parametrize("failure_path", ["capacity", "submit_race"])
def test_run_failed_new_write_preserves_another_owners_pending_duplicate(
    tmp_path, monkeypatch, failure_path
):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    pending_key, new_key = _key(85), _key(86)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.observe_request((pending_key, new_key), "run-failure-pending")
    for key in (pending_key, new_key):
        coordinator.mark_cpu_resident(key, True)
        assert coordinator.decide_store(key).backing_tier == Tier.SSD
    tier = _tier(
        tmp_path,
        rows,
        persistence_mode="run",
        coordinator=coordinator,
    )
    started = threading.Event()
    release = threading.Event()
    real_store = tier._run_store_stripe

    def blocked_store(*args):
        started.set()
        assert release.wait(3.0)
        return real_store(*args)

    monkeypatch.setattr(tier, "_run_store_stripe", blocked_store)
    try:
        tier.submit_store(_job(86, pending_key, 0, False))
        assert started.wait(1.0)
        if failure_path == "capacity":
            monkeypatch.setattr(tier, "_evict_for", lambda *_args: (False, 0.0))
        else:
            monkeypatch.setattr(
                tier._executor,
                "submit_batch",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("queue changed after can_submit")
                ),
            )

        tier.submit_store(_multi_job(87, (pending_key, new_key), (0, 1)))
        result = _wait(tier, 87)
        assert result.success is (failure_path == "submit_race")
        assert coordinator._state(pending_key).ssd_backing_state == "inflight"
        assert coordinator._state(new_key).ssd_backing_state == "failed"
    finally:
        release.set()
        assert _wait(tier, 86).success
        tier.shutdown()


def test_run_slab_canceling_queued_load_never_changes_cpu_destination(tmp_path):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    key = _key(59)
    tier = _tier(tmp_path, rows, persistence_mode="run")
    tier.submit_store(_job(57, key, 0, False))
    assert _wait(tier, 57).success

    rows[4].fill(37)
    before = rows[4].copy()
    release = threading.Event()
    started = [threading.Event(), threading.Event()]

    def block(index):
        started[index].set()
        assert release.wait(2.0)

    blockers = [
        tier._executor.submit("load", block, 0),
        tier._executor.submit("store", block, 1),
    ]
    try:
        assert all(event.wait(1.0) for event in started)
        tier.submit_load(_job(58, key, 4, True))

        assert tier.cancel_load(58) is CancelDisposition.QUEUED_CANCELED
        assert not _wait(tier, 58).success
        np.testing.assert_array_equal(rows[4], before)
        assert tier._active_keys == set()
        assert tier.stats()["pending_read_jobs"] == 0
    finally:
        release.set()
        for future in blockers:
            future.result(timeout=1.0)
        tier.shutdown()


def test_restart_mode_syncs_batch_once_per_directory(tmp_path, monkeypatch):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    tier = _tier(tmp_path, rows, persistence_mode="restart")
    calls = {"data": 0, "directory": 0}
    real_data_sync = __import__("os").fdatasync
    real_directory_sync = tier._fsync_dir

    def record_data_sync(fd):
        calls["data"] += 1
        real_data_sync(fd)

    def record_directory_sync(path):
        calls["directory"] += 1
        real_directory_sync(path)

    monkeypatch.setattr(
        "src.integration.vllm.offloading.ssd_tier.os.fdatasync",
        record_data_sync,
    )
    monkeypatch.setattr(tier, "_fsync_dir", record_directory_sync)
    key1 = b"\x44" * 16 + (0).to_bytes(4, "big")
    key2 = b"\x44" * 15 + b"\x45" + (0).to_bytes(4, "big")

    tier.submit_store(_multi_job(42, (key1, key2), (0, 1)))

    assert _wait(tier, 42).success
    assert calls == {"data": 2, "directory": 1}
    tier.shutdown()


def test_store_batch_uses_one_index_commit(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    tier = _tier(tmp_path, rows)
    statements = []
    tier._db.set_trace_callback(statements.append)

    tier.submit_store(_multi_job(43, (_key(43), _key(44)), (0, 1)))

    assert _wait(tier, 43).success
    commits = [statement for statement in statements if statement == "COMMIT"]
    assert len(commits) == 1
    tier.shutdown()


def test_lookup_access_is_buffered_until_flush(tmp_path):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(45)
    tier = _tier(tmp_path, rows)
    tier.submit_store(_job(44, key, 0, False))
    assert _wait(tier, 44).success
    key_text = next(iter(tier._db.execute("SELECT key FROM blocks")))[0]
    before = tier._db.execute(
        "SELECT last_access_ns FROM blocks WHERE key = ?", (key_text,)
    ).fetchone()[0]

    assert tier.lookup(key, ReqContext("touch")) is True
    buffered = tier._pending_access_ns[key_text]
    unchanged = tier._db.execute(
        "SELECT last_access_ns FROM blocks WHERE key = ?", (key_text,)
    ).fetchone()[0]
    assert unchanged == before
    with tier._lock:
        tier._flush_accesses_locked()
    flushed = tier._db.execute(
        "SELECT last_access_ns FROM blocks WHERE key = ?", (key_text,)
    ).fetchone()[0]
    assert flushed == buffered
    tier.shutdown()


def test_write_backpressure_skips_backing_without_failing_parent(tmp_path, monkeypatch):
    rows = np.arange(5 * 128, dtype=np.uint8).reshape(5, 128)
    keys = (_key(46), _key(47))
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.observe_request(keys, "backpressure")
    for key in keys:
        assert coordinator.decide_store(key).backing_tier == Tier.SSD
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        max_pending_write_jobs=1,
    )
    started = threading.Event()
    release = threading.Event()
    real_store_block = tier._store_block

    def blocked_store(*args, **kwargs):
        started.set()
        assert release.wait(3.0)
        return real_store_block(*args, **kwargs)

    monkeypatch.setattr(tier, "_store_block", blocked_store)
    tier.submit_store(_job(45, keys[0], 0, False))
    assert started.wait(1.0)
    tier.submit_store(_job(46, keys[1], 1, False))

    assert _wait(tier, 46).success
    skipped = coordinator.snapshot(keys[1])
    assert skipped.ssd_backing_state == "failed"
    assert skipped.last_action == "ssd_store_skipped"
    release.set()
    assert _wait(tier, 45).success
    assert tier.stats()["blocks"] == 1
    tier.shutdown()

    events = [
        json.loads(line)
        for path in (tmp_path / "metrics").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    backpressure = [event for event in events if event["event"] == "ssd_store_backpressure"]
    assert backpressure[-1]["reason"] == "pending_write_jobs"
    completions = [event for event in events if event["event"] == "ssd_store_complete"]
    skipped_completion = next(
        event for event in completions if event["failure_code"] == "write_backpressure"
    )
    assert skipped_completion["success"] is True
    assert skipped_completion["completed_blocks"] == 0
    assert skipped_completion["resource_skipped_key_ids"]


def test_write_backpressure_preserves_already_resident_duplicate(tmp_path, monkeypatch):
    rows = np.arange(6 * 128, dtype=np.uint8).reshape(6, 128)
    resident_key = _key(48)
    blocker_key = _key(49)
    skipped_key = _key(50)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, ssd_enabled=True)
    coordinator.observe_request(
        (resident_key, blocker_key, skipped_key),
        "duplicate-backpressure",
    )
    for key in (resident_key, blocker_key, skipped_key):
        assert coordinator.decide_store(key).backing_tier == Tier.SSD
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        max_pending_write_jobs=1,
    )
    tier.submit_store(_job(47, resident_key, 0, False))
    assert _wait(tier, 47).success

    started = threading.Event()
    release = threading.Event()
    real_store_block = tier._store_block

    def blocked_store(*args, **kwargs):
        started.set()
        assert release.wait(3.0)
        return real_store_block(*args, **kwargs)

    monkeypatch.setattr(tier, "_store_block", blocked_store)
    tier.submit_store(_job(48, blocker_key, 1, False))
    assert started.wait(1.0)
    tier.submit_store(
        _multi_job(49, (resident_key, skipped_key), (0, 2))
    )

    assert _wait(tier, 49).success
    assert coordinator.snapshot(resident_key).ssd_resident is True
    skipped = coordinator.snapshot(skipped_key)
    assert skipped.ssd_resident is False
    assert skipped.last_action == "ssd_store_skipped"
    release.set()
    assert _wait(tier, 48).success
    tier.shutdown()
