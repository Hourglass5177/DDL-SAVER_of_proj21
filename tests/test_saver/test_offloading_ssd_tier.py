import errno
import json
import time
from types import SimpleNamespace

import numpy as np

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


def test_ssd_corruption_fails_closed_without_modifying_destination(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(9)
    tier = _tier(tmp_path, rows)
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


def test_enospc_store_does_not_publish_index_or_file(tmp_path, monkeypatch):
    rows = np.arange(4 * 128, dtype=np.uint8).reshape(4, 128)
    key = _key(23)
    tier = _tier(tmp_path, rows)

    def fail_write(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(tier, "_write_all", fail_write)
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
