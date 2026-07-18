import errno
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.integration.vllm.offloading.ssd_tier import (
    SAVERSSDSecondaryTier,
    SSDFaultInjector,
)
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
    max_pending_write_jobs=None,
    max_pending_write_bytes=None,
):
    spec = SimpleNamespace(extra_config={})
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
    block_file = next((tmp_path / tier.namespace_id / "blocks").rglob("*.saver"))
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
    assert rejected[-1]["quarantined"] is True
    assert list((tmp_path / tier.namespace_id / "quarantine").glob("*.bad"))
    rows[0] = np.arange(96, dtype=np.uint8)
    expected = rows[0].copy()
    tier.submit_store(_job(3, key, 0, False))
    assert _wait(tier, 3).success
    rows[3].fill(0)
    tier.submit_load(_job(4, key, 3, True))
    assert _wait(tier, 4).success
    np.testing.assert_array_equal(rows[3], expected)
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

    block_file = next((tmp_path / tier.namespace_id / "blocks").rglob("*.saver"))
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


def test_short_write_failure_has_stable_reason_code():
    assert (
        SAVERSSDSecondaryTier._failure_code(OSError("short SSD write"))
        == "short_write"
    )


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
