"""Focused data-plane tests for the run-scoped SSD slab."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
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
    req_id: str | None = None,
) -> JobMetadata:
    return JobMetadata(
        job_id,
        keys,
        np.asarray(rows),
        load,
        ReqContext(req_id or f"request-{job_id}"),
    )


def _tier(tmp_path, rows: np.ndarray, **kwargs) -> SAVERSSDSecondaryTier:
    extra = {
        "metrics_dir": str(tmp_path / "metrics"),
    }
    source_exchange_pipeline = bool(
        kwargs.pop("source_exchange_pipeline", False)
    )
    if "io_stripe_bytes" in kwargs:
        extra["ssd_io_stripe_bytes"] = kwargs.pop("io_stripe_bytes")
    return SAVERSSDSecondaryTier(
        SimpleNamespace(extra_config=extra),
        memoryview(rows),
        root_dir=str(tmp_path / "ssd"),
        capacity_bytes=kwargs.pop("capacity_bytes", 16 * 1024),
        source_exchange_pipeline=source_exchange_pipeline,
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


class _RecordingMetrics:
    def __init__(self):
        self.events = []

    def record(self, event, **fields):
        self.events.append((event, fields))

    def named(self, event):
        return [fields for name, fields in self.events if name == event]


def test_last_copy_admission_off_keeps_native_ssd_replacement(tmp_path):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    victim, incoming = _key(70), _key(71)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
    )
    coordinator.mark_cpu_resident(incoming, True)
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, [victim], [0]))
        assert _finished(tier, 1).success

        tier.submit_store(_job(2, [incoming], [1]))
        assert _finished(tier, 2).success

        assert not tier.lookup(victim, ReqContext("victim-replaced"))
        assert tier.lookup(incoming, ReqContext("incoming-published"))
    finally:
        tier.shutdown()


def test_last_copy_admission_uses_free_slot_and_skips_native_victim(
    tmp_path, monkeypatch
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    victim, free_incoming, skipped_incoming = (
        _key(72),
        _key(73),
        _key(74),
    )
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
        last_copy_admission_enabled=True,
    )
    try:
        tier.submit_store(_job(1, [victim], [0]))
        assert _finished(tier, 1).success
        coordinator.observe_request(
            [free_incoming, skipped_incoming],
            "shift-0",
        )
        coordinator.finish_request("shift-0")
        coordinator.mark_cpu_resident(free_incoming, True)
        coordinator.mark_cpu_resident(skipped_incoming, True)
        stored: list[bytes] = []
        real_store = tier._store_stripe

        def observed_store(assignments):
            stored.extend(key for key, _block, _slot in assignments)
            return real_store(assignments)

        monkeypatch.setattr(tier, "_store_stripe", observed_store)
        tier.submit_store(
            _job(2, [free_incoming, skipped_incoming], [1, 2])
        )
        assert _finished(tier, 2).success

        assert stored == [free_incoming]
        assert tier.lookup(victim, ReqContext("victim-preserved"))
        assert tier.lookup(free_incoming, ReqContext("free-slot-published"))
        assert not tier.lookup(skipped_incoming, ReqContext("incoming-skipped"))
        state = coordinator._states[skipped_incoming]
        assert state.ssd_backing_attempts == 0
        assert skipped_incoming not in coordinator._inflight_backing
        assert coordinator.ssd_is_ready(skipped_incoming) is False
        assert tier.stats()["pending_write_bytes"] == 0

        events = [
            json.loads(line)
            for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
        ]
        completion = next(
            event
            for event in events
            if event.get("event") == "ssd_store_complete"
            and event.get("job_id") == 2
        )
        assert completion["completed_blocks"] == 1
        assert completion["attempted_blocks"] == 1
        assert completion["intentional_skipped_blocks"] == 1
        assert completion["request_id"] == "request-2"
        assert completion["intentional_skipped_owner_counts"] == {
            "shift-0": 1
        }
        assert completion["resource_skipped_key_ids"] == []
        assert ssd_module._key_text(skipped_incoming) not in completion[
            "attempted_key_ids"
        ]
    finally:
        tier.shutdown()


def test_last_copy_admission_all_skip_is_success_without_payload_io(
    tmp_path, monkeypatch
):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    victim, incoming = _key(75), _key(76)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=slot_size,
        coordinator=coordinator,
        last_copy_admission_enabled=True,
    )
    try:
        tier.submit_store(_job(1, [victim], [0]))
        assert _finished(tier, 1).success
        gpu_resident = {incoming}
        coordinator.set_gpu_residency_probe(gpu_resident.__contains__)
        assert coordinator.gpu_is_ready(incoming) is True
        gpu_resident.clear()
        assert coordinator.gpu_is_ready(incoming) is False
        gpu_resident.add(incoming)
        monkeypatch.setattr(
            tier._executor,
            "submit_batch",
            lambda *_args, **_kwargs: pytest.fail("all-skip submitted SSD I/O"),
        )

        tier.submit_store(_job(2, [incoming], [1]))
        assert _finished(tier, 2).success

        assert tier.lookup(victim, ReqContext("all-skip-victim"))
        assert not tier.lookup(incoming, ReqContext("all-skip-incoming"))
        assert tier.stats()["pending_jobs"] == 0
        assert tier.stats()["pending_write_bytes"] == 0
        assert coordinator._states[incoming].ssd_backing_attempts == 0
        events = [
            json.loads(line)
            for line in tier._metrics.path.read_text(encoding="utf-8").splitlines()
        ]
        completion = next(
            event
            for event in events
            if event.get("event") == "ssd_store_complete"
            and event.get("job_id") == 2
        )
        assert completion["attempted_blocks"] == 0
        assert completion["intentional_skipped_blocks"] == 1
        assert completion["attempted_key_ids"] == []
    finally:
        tier.shutdown()


def test_last_copy_admission_never_partially_skips_complete_group(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    victims = [_key(77, 0), _key(77, 1)]
    incoming = [_key(78, 0), _key(78, 1)]
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="lru",
        ssd_enabled=True,
        expected_kv_groups=2,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
        last_copy_admission_enabled=True,
    )
    try:
        tier.submit_store(_job(1, victims, [0, 1]))
        assert _finished(tier, 1).success
        coordinator.mark_cpu_resident(incoming[0], True)

        tier.submit_store(_job(2, incoming, [2, 3]))
        assert _finished(tier, 2).success

        assert all(
            not tier.lookup(key, ReqContext("group-victim")) for key in victims
        )
        assert all(
            tier.lookup(key, ReqContext("group-incoming")) for key in incoming
        )
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    ("failure", "commit_allowed"),
    (("submit", True), ("worker", False), ("cancel", True)),
)
def test_regret2_commits_actual_ssd_eviction_before_store_terminal(
    tmp_path,
    monkeypatch,
    failure,
    commit_allowed,
):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    lru_victim, value_victim, incoming = _key(79), _key(80), _key(81)
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        policy_mode="regret2",
        ssd_enabled=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
        n_read_threads=1,
        n_write_threads=1,
    )
    release = threading.Event()
    try:
        tier.submit_store(_job(1, [lru_victim, value_victim], [0, 1]))
        assert _finished(tier, 1).success
        coordinator._state(lru_victim).reuse_count = 1
        coordinator.refresh_resident("ssd", lru_victim)
        coordinator.observe_request([incoming], "request-2")

        if failure == "submit":
            monkeypatch.setattr(
                tier._executor,
                "submit_batch",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("submit")
                ),
            )
        elif failure == "worker":
            monkeypatch.setattr(
                tier,
                "_store_stripe",
                lambda assignments: ssd_module._Outcome(
                    False,
                    len(assignments),
                    failure_code="injected",
                ),
            )
        else:
            entered = (threading.Event(), threading.Event())

            def occupy_worker(index):
                entered[index].set()
                release.wait(2)

            tier._executor.submit("load", occupy_worker, 0)
            tier._executor.submit("load", occupy_worker, 1)
            assert all(event.wait(1) for event in entered)

        tier.submit_store(_job(2, [incoming], [2]))
        summary = coordinator.regret2_engine.state_summary()
        assert summary["applied"] == 1
        assert summary["selected_pending"] == 0
        assert summary["applied_pending_clean"] == 1

        if failure == "cancel":
            assert tier._executor.cancel(2) == CancelDisposition.QUEUED_CANCELED
            release.set()
        _finished(tier, 2)

        assert not tier.lookup(lru_victim, ReqContext("regret2-evicted"))
        assert tier.lookup(value_victim, ReqContext("regret2-retained"))
        assert not tier.lookup(incoming, ReqContext("store-failed"))
        summary = coordinator.regret2_engine.state_summary()
        assert summary["applied"] == 1
        assert summary["selected_pending"] == 0
        assert summary["applied_pending_clean"] == 1

        coordinator.finish_request(
            "request-2",
            commit_allowed=commit_allowed,
        )
        summary = coordinator.regret2_engine.state_summary()
        assert summary["applied_pending_clean"] == 0
        assert summary["open_decisions"] == int(commit_allowed)
        assert summary["clean_commits"] == int(commit_allowed)
        assert summary["aborts"] == int(not commit_allowed)
    finally:
        release.set()
        tier.shutdown()


def test_ssd_expected_recovery_closes_agree_selection_with_none_token(
    tmp_path,
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    first, second, incoming = _key(82), _key(83), _key(84)
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="regret2",
        ssd_enabled=True,
        expected_recovery_shadow=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success

        tier.submit_store(_job(2, [incoming], [2]))
        assert _finished(tier, 2).success

        snapshot = metrics.named("expected_recovery_snapshot")
        actions = metrics.named("expected_recovery_action")
        assert len(snapshot) == 1
        assert snapshot[0]["experts_agree"] is True
        assert len(actions) == 1
        action = actions[0]
        evicted = next(
            key
            for key in (first, second)
            if not tier.lookup(key, ReqContext("eviction-check"))
        )
        assert action["request_id"] == "request-2"
        assert action["tier"] == "ssd"
        assert action["path"] == "ssd_reservation"
        assert action["mutation_sequence"] == 1
        assert action["applied_content_ids_hex"] == [
            coordinator.content_id(evicted).hex()
        ]
        assert metrics.named("expected_recovery_mutation") == []
        assert metrics.named("expected_recovery_discard") == []
    finally:
        tier.shutdown()


def test_ssd_expected_recovery_discards_agree_selection_on_overbudget(
    tmp_path,
    monkeypatch,
):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    first, second, incoming = _key(85), _key(86), _key(87)
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="regret2",
        ssd_enabled=True,
        expected_recovery_shadow=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success
        monkeypatch.setattr(tier._executor, "can_submit", lambda *_args: False)

        tier.submit_store(_job(2, [incoming], [2]))
        result = _finished(tier, 2)

        assert result.success
        assert metrics.named("expected_recovery_action") == []
        discards = metrics.named("expected_recovery_discard")
        assert len(discards) == 1
        assert discards[0]["request_id"] == "request-2"
        assert discards[0]["tier"] == "ssd"
        assert discards[0]["path"] == "ssd_reservation"
        assert discards[0]["reason"] == "selected_applied_mismatch"
        assert tier.lookup(first, ReqContext("first-retained"))
        assert tier.lookup(second, ReqContext("second-retained"))
        assert not tier.lookup(incoming, ReqContext("incoming-skipped"))
    finally:
        tier.shutdown()


def test_ssd_expected_recovery_default_off_has_no_effect(tmp_path, monkeypatch):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    first, second, incoming = _key(88), _key(89), _key(90)
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="regret2",
        ssd_enabled=True,
    )
    monkeypatch.setattr(
        coordinator,
        "close_expected_recovery_action",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("disabled sidecar closed an SSD action")
        ),
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success

        tier.submit_store(_job(2, [incoming], [2]))
        assert _finished(tier, 2).success

        assert not any(
            name.startswith("expected_recovery_") for name, _fields in metrics.events
        )
        assert coordinator._expected_recovery_snapshot_sequence == 0
        assert coordinator._expected_recovery_action_sequence == 0
        assert coordinator._expected_recovery_mutation_sequence == 0
        assert tier.lookup(incoming, ReqContext("incoming-published"))
    finally:
        tier.shutdown()


def test_deferred_ssd_action_uses_physical_action_clean_serial(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    first, second, incoming = _key(91), _key(92), _key(93)
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="regret2",
        ssd_enabled=True,
        expected_recovery_shadow=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, [first, second], [0, 1]))
        assert _finished(tier, 1).success
        coordinator.observe_request([incoming], "deferred-owner")
        coordinator.finish_request("deferred-owner")
        owner_terminal = next(
            row
            for row in metrics.named("expected_recovery_request_terminal")
            if row["request_id"] == "deferred-owner"
        )
        assert owner_terminal["clean_serial"] == 1
        coordinator.begin_request("later-clean")
        coordinator.finish_request("later-clean")
        assert coordinator._expected_recovery_clean_serial == 2

        tier.submit_store(
            _job(
                2,
                [incoming],
                [2],
                req_id="__saver_deferred_backing__",
            )
        )
        assert _finished(tier, 2).success

        snapshot = metrics.named("expected_recovery_snapshot")[0]
        action = metrics.named("expected_recovery_action")[0]
        assert snapshot["request_id"] == "deferred-owner"
        assert action["request_id"] == "deferred-owner"
        assert snapshot["clean_serial"] == 2
        assert action["clean_serial"] == 2
        assert action["clean_serial"] != owner_terminal["clean_serial"]
    finally:
        tier.shutdown()


def test_ssd_nonindexed_complete_group_eviction_records_mutation(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    victims = [_key(94, group) for group in (0, 1)]
    incoming = [_key(95, group) for group in (0, 1)]
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        policy_mode="lru",
        ssd_enabled=True,
        expected_kv_groups=2,
        expected_recovery_shadow=True,
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(
        tmp_path,
        rows,
        capacity_bytes=2 * slot_size,
        coordinator=coordinator,
    )
    try:
        tier.submit_store(_job(1, victims, [0, 1]))
        assert _finished(tier, 1).success
        tier.submit_store(_job(2, incoming, [2, 3]))
        assert _finished(tier, 2).success

        assert metrics.named("expected_recovery_snapshot") == []
        assert metrics.named("expected_recovery_action") == []
        mutation = metrics.named("expected_recovery_mutation")[0]
        assert mutation["request_id"] == "request-2"
        assert mutation["tier"] == "ssd"
        assert mutation["path"] == "ssd_reservation"
        assert mutation["applied_content_ids_hex"] == [
            coordinator.content_id(victims[0]).hex()
        ]
        assert mutation["applied_release_units"] == [2]
    finally:
        tier.shutdown()


def test_promotion_load_reads_directly_into_reserved_primary_rows(
    tmp_path, monkeypatch
):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    expected = rows[:2].copy()
    keys = [_key(1), _key(2)]
    tier = _tier(tmp_path, rows, io_stripe_bytes=1)
    slab_path = tier._slab_path
    real_load = tier._load_stripe
    staging_targets: list[bytearray | None] = []

    def observed_load(items, staging, cancel_event):
        staging_targets.append(staging)
        return real_load(items, staging, cancel_event)

    monkeypatch.setattr(tier, "_load_stripe", observed_load)
    try:
        tier.submit_store(_job(1, keys, [0, 1]))
        assert _finished(tier, 1).success
        rows[4:6].fill(0)
        tier.submit_load(_job(2, keys, [4, 5], load=True))
        assert _finished(tier, 2).success
        assert staging_targets and all(target is None for target in staging_targets)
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


def test_read_path_preserves_recency_until_explicit_touch(tmp_path):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    keys = [_key(seed) for seed in (61, 62, 63)]
    tier = _tier(tmp_path, rows)
    context = ReqContext("recency")
    try:
        tier.submit_store(_job(1, keys, [0, 1, 2]))
        assert _finished(tier, 1).success
        expected = [ssd_module._key_text(key) for key in keys]
        assert list(tier._catalog) == expected

        assert tier.lookup(keys[0], context)
        assert tier.lookup_for_plan(keys[1], context)
        assert list(tier._catalog) == expected

        tier.submit_load(_job(2, [keys[0]], [4], load=True))
        assert list(tier._catalog) == expected
        assert _finished(tier, 2).success
        assert list(tier._catalog) == expected

        assert tier.touch([keys[0]], context) == 1
        assert list(tier._catalog) == [expected[1], expected[2], expected[0]]
    finally:
        tier.shutdown()


def test_same_size_decode_result_is_committed(tmp_path):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(70)
    tier = _tier(tmp_path, rows)

    class ReturningCodec:
        @staticmethod
        def encode(payload):
            return payload

        @staticmethod
        def decode(payload, *, logical_size):
            assert len(payload) == logical_size
            return bytes(byte ^ 0xFF for byte in payload)

    tier._codec = ReturningCodec()
    expected = rows[0] ^ 0xFF
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        rows[2].fill(0)
        tier.submit_load(_job(2, [key], [2], load=True))
        assert _finished(tier, 2).success
        np.testing.assert_array_equal(rows[2], expected)
    finally:
        tier.shutdown()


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


def test_nonpromotion_crc_failure_keeps_multiblock_destination_unmodified(tmp_path):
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
        tier.submit_load(_job(2, keys, [4, 5]))
        assert not _finished(tier, 2).success
        np.testing.assert_array_equal(rows[4:6], before)
        assert not tier.lookup(keys[1], ReqContext("corrupt"))
    finally:
        tier.shutdown()


def test_promotion_direct_load_reports_crc_failure(tmp_path, monkeypatch):
    rows = np.arange(3 * 96, dtype=np.uint8).reshape(3, 96)
    key = _key(58)
    tier = _tier(tmp_path, rows)
    real_load = tier._load_stripe
    staging_targets: list[bytearray | None] = []

    def observed_load(items, staging, cancel_event):
        staging_targets.append(staging)
        return real_load(items, staging, cancel_event)

    monkeypatch.setattr(tier, "_load_stripe", observed_load)
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        entry = tier._catalog[ssd_module._key_text(key)]
        payload_offset = entry.slot * tier._slot_size + ssd_module._SLOT_HEADER.size
        byte = ssd_module.os.pread(tier._slab_fd, 1, payload_offset)
        assert ssd_module.os.pwrite(
            tier._slab_fd, bytes([byte[0] ^ 1]), payload_offset
        ) == 1

        tier.submit_load(_job(2, [key], [2], load=True))
        assert not _finished(tier, 2).success
        assert staging_targets == [None]
        assert not tier.lookup(key, ReqContext("corrupt-promotion"))
    finally:
        tier.shutdown()


@pytest.mark.parametrize("failure", ("read", "crc", "submission"))
def test_source_slot_exchange_prepublication_failure_does_not_publish(
    tmp_path,
    monkeypatch,
    failure,
):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    incoming, victim = _key(92), _key(93)
    tier = _tier(tmp_path, rows)
    try:
        tier.submit_store(_job(1, [incoming], [0]))
        assert _finished(tier, 1).success
        if failure == "read":
            monkeypatch.setattr(
                ssd_module.os,
                "preadv",
                lambda *_args: (_ for _ in ()).throw(OSError("read")),
            )
        elif failure == "crc":
            entry = tier._catalog[ssd_module._key_text(incoming)]
            payload_offset = (
                entry.slot * tier._slot_size + ssd_module._SLOT_HEADER.size
            )
            byte = ssd_module.os.pread(tier._slab_fd, 1, payload_offset)
            ssd_module.os.pwrite(
                tier._slab_fd,
                bytes([byte[0] ^ 1]),
                payload_offset,
            )
        else:
            monkeypatch.setattr(
                tier._executor,
                "submit_batch",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("submission")
                ),
            )

        tier.submit_source_slot_exchange(
            _job(2, [incoming], [], load=True),
            [victim],
            [1],
        )
        assert not _finished(tier, 2).success
        assert tier.lookup(incoming, ReqContext("incoming-check")) is (
            failure != "crc"
        )
        assert not tier.lookup(victim, ReqContext("victim-not-published"))
        tier.rollback_source_slot_exchange(2)
    finally:
        tier.shutdown()


def test_source_slot_exchange_rejects_active_deferred_backing_victim(
    tmp_path, monkeypatch
):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    incoming, victim = _key(100), _key(101)
    tier = _tier(tmp_path, rows)
    entered, release = threading.Event(), threading.Event()
    try:
        tier.submit_store(_job(1, [incoming], [0]))
        assert _finished(tier, 1).success
        real_store = tier._store_stripe

        def paused_store(assignments):
            entered.set()
            release.wait(2)
            return real_store(assignments)

        monkeypatch.setattr(tier, "_store_stripe", paused_store)
        tier.submit_store(_job(2, [victim], [1]))
        assert entered.wait(1)
        tier.submit_source_slot_exchange(
            _job(3, [incoming], [], load=True),
            [victim],
            [1],
        )

        assert not _finished(tier, 3).success
        assert tier.source_slot_exchange_status(3)["failure_code"] == "victim_active"
        assert tier.lookup(incoming, ReqContext("source-preserved"))
        tier.rollback_source_slot_exchange(3)
        release.set()
        assert _finished(tier, 2).success
    finally:
        release.set()
        tier.shutdown()


def test_source_slot_exchange_holds_backed_victim_against_store_pressure(tmp_path):
    rows = np.arange(7 * 96, dtype=np.uint8).reshape(7, 96)
    incoming, backed, exchange, pressure = (
        _key(102),
        _key(103),
        _key(104),
        _key(105),
    )
    slot_size = ssd_module._SLOT_HEADER.size + rows.shape[1]
    tier = _tier(tmp_path, rows, capacity_bytes=2 * slot_size)
    try:
        tier.submit_store(_job(1, [incoming, backed], [0, 1]))
        assert _finished(tier, 1).success
        slots_before = {entry.slot for entry in tier._catalog.values()}
        tier.submit_source_slot_exchange(
            _job(2, [incoming], [], load=True),
            [backed, exchange],
            [1, 2],
        )
        assert _finished(tier, 2).success

        tier.submit_store(_job(3, [pressure], [3]))
        assert _finished(tier, 3).success
        assert not tier.lookup(pressure, ReqContext("pressure-skipped"))
        assert tier.lookup(backed, ReqContext("backed-held"))
        assert tier.lookup(exchange, ReqContext("exchange-held"))
        assert {entry.slot for entry in tier._catalog.values()} == slots_before
        tier.complete_source_slot_exchange(2, [4])
        assert tier.stats()["active_key_ref_count"] == 0
    finally:
        tier.shutdown()


def test_source_slot_exchange_selects_deepest_complete_interleaved_group(tmp_path):
    rows = np.arange(10 * 96, dtype=np.uint8).reshape(10, 96)
    shallow = [_key(106, group) for group in (0, 1)]
    deep = [_key(107, group) for group in (0, 1)]
    victims = [_key(108, group) for group in (0, 1)]
    incoming = [shallow[0], deep[0], shallow[1], deep[1]]
    metrics = _RecordingMetrics()
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        metrics=metrics,
        expected_kv_groups=2,
        policy_mode="lru",
        expected_recovery_shadow=True,
    )
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    try:
        expected = rows[:4].copy()
        tier.submit_store(_job(1, incoming, [0, 1, 2, 3]))
        assert _finished(tier, 1).success
        deep_slots = {
            tier._catalog[ssd_module._key_text(key)].slot for key in deep
        }
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [4, 5],
        )
        assert _finished(tier, 2).success

        assert all(tier.lookup(key, ReqContext("shallow")) for key in shallow)
        assert all(not tier.lookup(key, ReqContext("deep")) for key in deep)
        assert all(tier.lookup(key, ReqContext("victim")) for key in victims)
        assert {
            tier._catalog[ssd_module._key_text(key)].slot for key in victims
        } == deep_slots
        assert metrics.named("expected_recovery_mutation") == []
        assert tier.touch(incoming, ReqContext("recency")) == 2
        tier.complete_source_slot_exchange(2, [6, 7, 8, 9])
        np.testing.assert_array_equal(rows[6:10], expected)
        assert tier.stats()["active_key_ref_count"] == 0
        mutation = metrics.named("expected_recovery_mutation")[0]
        assert mutation["request_id"] == "request-2"
        assert mutation["tier"] == "ssd"
        assert mutation["path"] == "ssd_promotion_source_slot"
        assert mutation["applied_content_ids_hex"] == [
            coordinator.content_id(deep[0]).hex()
        ]
        assert mutation["applied_release_units"] == [2]
    finally:
        tier.shutdown()


@pytest.mark.parametrize("terminal", ("commit", "rollback"))
def test_finished_source_slot_staging_holds_read_budget_until_terminal(
    tmp_path, terminal
):
    rows = np.arange(6 * 96, dtype=np.uint8).reshape(6, 96)
    incoming, victim = _key(109), _key(110)
    tier = _tier(tmp_path, rows, max_pending_read_jobs=1)
    try:
        tier.submit_store(_job(1, [incoming], [0]))
        assert _finished(tier, 1).success
        tier.submit_source_slot_exchange(
            _job(2, [incoming], [], load=True),
            [victim],
            [1],
        )
        assert _finished(tier, 2).success
        stats = tier.stats()
        assert stats["pending_read_jobs"] == 1
        assert stats["pending_read_bytes"] == rows.shape[1]

        tier.submit_load(_job(3, [victim], [3], load=True))
        assert not _finished(tier, 3).success
        if terminal == "commit":
            tier.complete_source_slot_exchange(2, [4])
        else:
            tier.rollback_source_slot_exchange(2)
        assert tier.stats()["pending_read_jobs"] == 0
        assert tier.stats()["pending_read_bytes"] == 0
        assert tier.stats()["pending_write_bytes"] == 0
    finally:
        tier.shutdown()


def test_store_and_load_latency_update_independent_ewmas(tmp_path):
    rows = np.arange(4 * 96, dtype=np.uint8).reshape(4, 96)
    key = _key(111)
    coordinator = SAVERPolicyCoordinator(block_tokens=16, policy_mode="lru")
    tier = _tier(tmp_path, rows, coordinator=coordinator)
    try:
        tier.submit_store(_job(1, [key], [0]))
        assert _finished(tier, 1).success
        store_cost = coordinator._ssd_store_cost_us
        assert store_cost is not None
        assert coordinator._ssd_load_cost_us is None
        tier.submit_load(_job(2, [key], [2], load=True))
        assert _finished(tier, 2).success
        assert coordinator._ssd_load_cost_us is not None
        assert coordinator._ssd_store_cost_us == store_cost
    finally:
        tier.shutdown()


def test_partial_source_slot_rewrite_restores_all_incoming(tmp_path, monkeypatch):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    incoming = [_key(94), _key(95)]
    victims = [_key(96), _key(97)]
    tier = _tier(tmp_path, rows, io_stripe_bytes=1)
    try:
        tier.submit_store(_job(1, incoming, [0, 1]))
        assert _finished(tier, 1).success
        slots = {
            key: tier._catalog[ssd_module._key_text(key)].slot for key in incoming
        }
        real_store = tier._store_stripe
        calls = 0

        def fail_second(assignments):
            nonlocal calls
            calls += 1
            if calls == 2:
                return ssd_module._Outcome(
                    False,
                    len(assignments),
                    failure_code="injected",
                )
            return real_store(assignments)

        monkeypatch.setattr(tier, "_store_stripe", fail_second)
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [2, 3],
        )
        assert not _finished(tier, 2).success
        assert tier.source_slot_exchange_status(2)["failure_code"] == (
            "rewrite_injected"
        )
        assert all(tier.lookup(key, ReqContext("restored")) for key in incoming)
        assert all(not tier.lookup(key, ReqContext("absent")) for key in victims)
        assert {
            key: tier._catalog[ssd_module._key_text(key)].slot for key in incoming
        } == slots
        tier.rollback_source_slot_exchange(2)
    finally:
        tier.shutdown()


def test_concurrent_source_slot_rewrites_finish_without_pool_deadlock(
    tmp_path, monkeypatch
):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    incoming = [_key(seed) for seed in (112, 113, 114, 115)]
    victims = [_key(seed) for seed in (116, 117, 118, 119)]
    tier = _tier(
        tmp_path,
        rows,
        io_stripe_bytes=1,
        n_read_threads=1,
        n_write_threads=1,
    )
    both_continued = threading.Event()
    continue_lock = threading.Lock()
    continue_count = 0
    try:
        tier.submit_store(_job(1, incoming, [0, 1, 2, 3]))
        assert _finished(tier, 1).success

        def catalog_slots(keys):
            return [
                tier._catalog[ssd_module._key_text(key)].slot for key in keys
            ]

        source_slots = catalog_slots(incoming)
        real_continue = tier._continue_source_slot_exchange

        def synchronized_continue(results, exchange, cancel_event):
            nonlocal continue_count
            with continue_lock:
                continue_count += 1
                if continue_count == 2:
                    both_continued.set()
            assert both_continued.wait(2)
            return real_continue(results, exchange, cancel_event)

        monkeypatch.setattr(
            tier,
            "_continue_source_slot_exchange",
            synchronized_continue,
        )
        tier.submit_source_slot_exchange(
            _job(2, incoming[:2], [], load=True),
            victims[:2],
            [2, 3],
        )
        tier.submit_source_slot_exchange(
            _job(3, incoming[2:], [], load=True),
            victims[2:],
            [4, 5],
        )

        finished: list[tuple[int, bool]] = []
        deadline = time.monotonic() + 3
        while len(finished) < 2 and time.monotonic() < deadline:
            finished.extend(
                (result.job_id, result.success)
                for result in tier.get_finished_jobs()
                if result.job_id in (2, 3)
            )
            time.sleep(0.005)
        assert sorted(finished) == [(2, True), (3, True)]
        assert continue_count == 2
        assert all(
            ssd_module._key_text(key) not in tier._catalog for key in incoming
        )
        assert catalog_slots(victims) == source_slots

        tier.complete_source_slot_exchange(2, [8, 9])
        tier.rollback_source_slot_exchange(3)
        retained = victims[:2] + incoming[2:]
        removed = incoming[:2] + victims[2:]
        assert catalog_slots(retained) == source_slots
        assert all(
            ssd_module._key_text(key) not in tier._catalog for key in removed
        )
        stats = tier.stats()
        assert stats["pending_read_bytes"] == 0
        assert stats["pending_write_bytes"] == 0
        assert stats["active_key_ref_count"] == 0
    finally:
        both_continued.set()
        tier.shutdown()


def test_failed_source_restoration_retires_incoming_catalog(tmp_path, monkeypatch):
    rows = np.arange(5 * 96, dtype=np.uint8).reshape(5, 96)
    incoming, victim = _key(98), _key(99)
    tier = _tier(tmp_path, rows)
    try:
        tier.submit_store(_job(1, [incoming], [0]))
        assert _finished(tier, 1).success
        monkeypatch.setattr(
            tier,
            "_store_stripe",
            lambda assignments: ssd_module._Outcome(
                False, len(assignments), failure_code="rewrite"
            ),
        )
        monkeypatch.setattr(
            tier,
            "_store_staging_stripe",
            lambda assignments, _staging: ssd_module._Outcome(
                False, len(assignments), failure_code="restore"
            ),
        )

        tier.submit_source_slot_exchange(
            _job(2, [incoming], [], load=True),
            [victim],
            [1],
        )
        assert not _finished(tier, 2).success
        assert tier.source_slot_exchange_status(2)["failure_code"] == "restore_failed"
        assert not tier.lookup(incoming, ReqContext("retired"))
        assert not tier.lookup(victim, ReqContext("not-published"))
        tier.rollback_source_slot_exchange(2)
    finally:
        tier.shutdown()


def test_source_slot_exchange_pipeline_overlaps_read_and_rewrite(
    tmp_path, monkeypatch
):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    incoming = [_key(130, group) for group in (0, 1)] + [
        _key(131, group) for group in (0, 1)
    ]
    victims = [_key(132, group) for group in (0, 1)] + [
        _key(133, group) for group in (0, 1)
    ]
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="lru",
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        source_exchange_pipeline=True,
        n_read_threads=2,
        n_write_threads=1,
    )
    second_read_started = threading.Event()
    release_second_read = threading.Event()
    first_read_completed = threading.Event()
    rewrite_started = threading.Event()
    try:
        tier.submit_store(_job(1, incoming, [0, 1, 2, 3]))
        assert _finished(tier, 1).success
        source_slots = [
            tier._catalog[ssd_module._key_text(key)].slot for key in incoming
        ]
        second_slot = source_slots[2]
        real_preadv = tier._preadv_exact
        real_store = tier._store_stripe

        def delayed_preadv(fd, buffers, offset):
            if offset == second_slot * tier._slot_size:
                second_read_started.set()
                assert release_second_read.wait(2)
            result = real_preadv(fd, buffers, offset)
            if offset == source_slots[0] * tier._slot_size:
                first_read_completed.set()
            return result

        def observed_store(assignments):
            if assignments[0][2] == source_slots[0]:
                assert first_read_completed.is_set()
                rewrite_started.set()
            return real_store(assignments)

        monkeypatch.setattr(tier, "_preadv_exact", delayed_preadv)
        monkeypatch.setattr(tier, "_store_stripe", observed_store)
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [4, 5, 6, 7],
        )
        assert second_read_started.wait(1)
        assert rewrite_started.wait(1)
        release_second_read.set()
        assert _finished(tier, 2).success
        tier.complete_source_slot_exchange(2, [8, 9, 10, 11])
    finally:
        release_second_read.set()
        tier.shutdown()


def test_source_slot_exchange_pipeline_requires_two_complete_groups(
    tmp_path, monkeypatch
):
    rows = np.arange(8 * 96, dtype=np.uint8).reshape(8, 96)
    incoming = [_key(138, group) for group in (0, 1)]
    victims = [_key(139, group) for group in (0, 1)]
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="lru",
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        source_exchange_pipeline=True,
    )
    try:
        tier.submit_store(_job(1, incoming, [0, 1]))
        assert _finished(tier, 1).success

        def unexpected_pipeline(*_args):
            raise AssertionError("single group must use the legacy path")

        monkeypatch.setattr(
            tier,
            "_run_source_exchange_work_item",
            unexpected_pipeline,
        )
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [2, 3],
        )
        assert _finished(tier, 2).success
        tier.complete_source_slot_exchange(2, [4, 5])
    finally:
        tier.shutdown()


def test_source_slot_exchange_pipeline_restores_only_completed_reads(
    tmp_path, monkeypatch
):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    incoming = [_key(134, group) for group in (0, 1)] + [
        _key(135, group) for group in (0, 1)
    ]
    victims = [_key(136, group) for group in (0, 1)] + [
        _key(137, group) for group in (0, 1)
    ]
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="lru",
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        source_exchange_pipeline=True,
        n_read_threads=2,
    )
    restored_keys: list[bytes] = []
    try:
        tier.submit_store(_job(1, incoming, [0, 1, 2, 3]))
        assert _finished(tier, 1).success
        slots = {
            key: tier._catalog[ssd_module._key_text(key)].slot
            for key in incoming
        }
        before = {
            key: ssd_module.os.pread(
                tier._slab_fd,
                tier._slot_size,
                slots[key] * tier._slot_size,
            )
            for key in incoming
        }
        real_load = tier._load_stripe
        real_restore = tier._store_staging_stripe

        def fail_first_group(items, staging, cancel_event):
            if items[0][1] in incoming[:2]:
                return ssd_module._Outcome(
                    False,
                    len(items),
                    failure_code="injected_read",
                )
            return real_load(items, staging, cancel_event)

        def observed_restore(assignments, staging):
            restored_keys.extend(key for _index, key, _block, _slot in assignments)
            return real_restore(assignments, staging)

        monkeypatch.setattr(tier, "_load_stripe", fail_first_group)
        monkeypatch.setattr(tier, "_store_staging_stripe", observed_restore)
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [4, 5, 6, 7],
        )
        assert not _finished(tier, 2).success
        assert tier.source_slot_exchange_status(2)["failure_code"] == (
            "injected_read"
        )
        assert restored_keys == incoming[2:]
        for key, payload in before.items():
            assert ssd_module.os.pread(
                tier._slab_fd,
                tier._slot_size,
                slots[key] * tier._slot_size,
            ) == payload
        assert all(tier.lookup(key, ReqContext("source-preserved")) for key in incoming)
        assert all(not tier.lookup(key, ReqContext("victim-not-published")) for key in victims)
        tier.rollback_source_slot_exchange(2)
    finally:
        tier.shutdown()


def test_source_slot_exchange_pipeline_cancel_restores_completed_groups(
    tmp_path, monkeypatch
):
    rows = np.arange(12 * 96, dtype=np.uint8).reshape(12, 96)
    incoming = [_key(140, group) for group in (0, 1)] + [
        _key(141, group) for group in (0, 1)
    ]
    victims = [_key(142, group) for group in (0, 1)] + [
        _key(143, group) for group in (0, 1)
    ]
    coordinator = SAVERPolicyCoordinator(
        block_tokens=16,
        expected_kv_groups=2,
        policy_mode="lru",
    )
    tier = _tier(
        tmp_path,
        rows,
        coordinator=coordinator,
        source_exchange_pipeline=True,
        n_read_threads=2,
    )
    second_read_started = threading.Event()
    release_second_read = threading.Event()
    first_rewrite_started = threading.Event()
    try:
        tier.submit_store(_job(1, incoming, [0, 1, 2, 3]))
        assert _finished(tier, 1).success
        slots = {
            key: tier._catalog[ssd_module._key_text(key)].slot
            for key in incoming
        }
        before = {
            key: ssd_module.os.pread(
                tier._slab_fd,
                tier._slot_size,
                slots[key] * tier._slot_size,
            )
            for key in incoming
        }
        second_slot = slots[incoming[2]]
        real_preadv = tier._preadv_exact
        real_store = tier._store_stripe

        def delayed_preadv(fd, buffers, offset):
            if offset == second_slot * tier._slot_size:
                second_read_started.set()
                assert release_second_read.wait(2)
            return real_preadv(fd, buffers, offset)

        def observed_store(assignments):
            if assignments[0][2] == slots[incoming[0]]:
                first_rewrite_started.set()
            return real_store(assignments)

        monkeypatch.setattr(tier, "_preadv_exact", delayed_preadv)
        monkeypatch.setattr(tier, "_store_stripe", observed_store)
        tier.submit_source_slot_exchange(
            _job(2, incoming, [], load=True),
            victims,
            [4, 5, 6, 7],
        )
        assert second_read_started.wait(1)
        assert first_rewrite_started.wait(1)
        disposition = tier.cancel_load(2)
        assert disposition in {
            CancelDisposition.RUNNING_MARKED,
            CancelDisposition.QUEUED_CANCELED,
        }
        release_second_read.set()
        assert not _finished(tier, 2).success
        assert tier.source_slot_exchange_status(2)["failure_code"] == "canceled"
        for key, payload in before.items():
            assert ssd_module.os.pread(
                tier._slab_fd,
                tier._slot_size,
                slots[key] * tier._slot_size,
            ) == payload
        assert all(tier.lookup(key, ReqContext("source-preserved")) for key in incoming)
        assert all(not tier.lookup(key, ReqContext("victim-not-published")) for key in victims)
        tier.rollback_source_slot_exchange(2)
    finally:
        release_second_read.set()
        tier.shutdown()


def test_nonpromotion_cancel_after_read_never_commits_staging(
    tmp_path, monkeypatch
):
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
        tier.submit_load(_job(2, [key], [3]))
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
