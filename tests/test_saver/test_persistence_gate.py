import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from experiments.run_persistence_gate import (
    _assert_no_load_rejections,
    _command,
    _completed_key_ids,
    _events,
    _loaded_keys_before_first_store,
    _reconcile_persistence_events,
    _validate_corruption_recovery,
    _validate_restart_reuse,
    _validate_saver_file,
)


def _store(timestamp, *, completed=(), skipped=()):
    return {
        "event": "ssd_store_complete",
        "timestamp_ns": timestamp,
        "success": True,
        "attempted_blocks": len(completed) + len(skipped),
        "completed_blocks": len(completed),
        "completed_key_ids": list(completed),
        "skipped_existing_key_ids": list(skipped),
    }


def _published(timestamp, key):
    return {
        "event": "ssd_store_published",
        "timestamp_ns": timestamp,
        "success": True,
        "key_id": key,
    }


def _stage_result(
    *,
    run_id="run-2",
    read_bytes=128,
    external_tokens=16,
    gpu_blocks=1,
):
    return {
        "config": {
            "run_id": run_id,
            "metrics_run_id": run_id,
            "metrics_git_commit": "abc123",
            "metrics_git_dirty": False,
        },
        "phase": {"num_errors": 0},
        "validation": {"exact_match": True},
        "system": {"ssd_read_bytes": read_bytes},
        "saver": {
            "external_hit_tokens": external_tokens,
            "ssd_gpu_load_completed_blocks": gpu_blocks,
        },
    }


def _load(timestamp, key, *, run_id="run-2", completed_bytes=128):
    return {
        "event": "ssd_load_complete",
        "run_id": run_id,
        "timestamp_ns": timestamp,
        "success": True,
        "completed_blocks": 1,
        "completed_bytes": completed_bytes,
        "completed_key_ids": [key],
    }


def _gpu_load(timestamp, key, *, run_id="run-2", tokens=16):
    return {
        "event": "promotion_gpu_load_completed",
        "run_id": run_id,
        "timestamp_ns": timestamp,
        "success": True,
        "blocks": 1,
        "tokens": tokens,
        "completed_key_ids": [key],
    }


def test_persistence_gate_rejects_malformed_metric_shard(tmp_path):
    metrics = tmp_path / "raw_metrics"
    metrics.mkdir()
    (metrics / "run.worker.p1.jsonl").write_text(
        '{"event":"ssd_store_complete","timestamp_ns":1}\n{truncated\n',
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="malformed records"):
        _events(tmp_path)


def test_reconciliation_allows_restart_to_add_new_logical_keys():
    events = [
        _published(1, "c"),
        _published(2, "d"),
        _store(3, completed=("c", "d"), skipped=("a",)),
    ]

    result = _reconcile_persistence_events(
        {"a", "b"}, events, {"a", "b", "c", "d"}, 4
    )

    assert result == {
        "completed_store_count": 2,
        "skipped_existing_count": 1,
        "evicted_count": 0,
        "rejected_count": 0,
    }


def test_reconciliation_replays_evict_then_republish_in_order():
    events = [
        {
            "event": "ssd_evict_complete",
            "timestamp_ns": 1,
            "success": True,
            "key_id": "a",
        },
        _published(2, "a"),
        _store(3, completed=("a",)),
    ]

    result = _reconcile_persistence_events({"a", "b"}, events, {"a", "b"}, 2)

    assert result["completed_store_count"] == 1
    assert result["evicted_count"] == 1


def test_reconciliation_rejects_duplicate_physical_publication():
    with pytest.raises(AssertionError, match="existing key"):
        _reconcile_persistence_events(
            {"a"},
            [_published(1, "a"), _store(2, completed=("a",))],
            {"a"},
            1,
        )


def test_reconciliation_rejects_file_index_mismatch():
    with pytest.raises(AssertionError, match="file/index mismatch"):
        _reconcile_persistence_events({"a"}, [], {"a"}, 2)


def test_completed_keys_require_exact_telemetry_for_partial_store():
    with pytest.raises(AssertionError, match="exact completed_key_ids"):
        _completed_key_ids(
            {
                "event": "ssd_store_complete",
                "success": False,
                "attempted_blocks": 2,
                "completed_blocks": 1,
                "key_ids": ["a", "b"],
            }
        )


def test_reconciliation_rejects_missing_physical_publication_event():
    with pytest.raises(AssertionError, match="publication events"):
        _reconcile_persistence_events(
            set(), [_store(1, completed=("a",))], {"a"}, 1
        )


def test_reused_key_count_is_bounded_by_first_physical_store():
    loads = [
        {
            "event": "ssd_load_complete",
            "timestamp_ns": 1,
            "completed_blocks": 2,
            "completed_key_ids": ["a", "b"],
        },
        {
            "event": "ssd_load_complete",
            "timestamp_ns": 3,
            "completed_blocks": 1,
            "completed_key_ids": ["c"],
        },
    ]

    assert _loaded_keys_before_first_store(loads, [_published(2, "d")]) == {
        "a",
        "b",
    }


def test_persistence_commands_only_require_same_run_roundtrip_for_populate(
    tmp_path,
):
    args = SimpleNamespace(
        model="Qwen/Qwen3-4B",
        model_path=None,
        served_model_name=None,
        context_len=2048,
        max_model_len=4608,
        gpu_memory_utilization=0.4,
        output_len=4,
        cpu_gb=0.25,
        ssd_gb=4.0,
        seed=42,
        port=18910,
        wsl=False,
    )

    populate = _command(
        args,
        tmp_path / "run1",
        tmp_path / "ssd",
        require_roundtrip=True,
    )
    restart = _command(
        args,
        tmp_path / "run2",
        tmp_path / "ssd",
        require_roundtrip=False,
    )

    assert "--require-offload-roundtrip" in populate
    assert "--require-offload-roundtrip" not in restart


def test_restart_reuse_accepts_physical_load_without_current_store():
    events = [_load(20, "a"), _gpu_load(30, "a")]

    evidence = _validate_restart_reuse(
        _stage_result(), events, persisted_keys={"a"}
    )

    assert evidence["reused_key_count"] == 1
    assert evidence["physical_read_bytes"] == 128
    assert evidence["first_store_timestamp_ns"] is None


def test_populate_rejects_any_ssd_load_rejection():
    with pytest.raises(AssertionError, match="run1: SSD load rejection"):
        _assert_no_load_rejections(
            [
                {
                    "event": "ssd_load_rejected",
                    "timestamp_ns": 10,
                    "success": False,
                    "key_id": "rejected",
                }
            ],
            "run1",
        )


def test_restart_reuse_rejects_any_ssd_load_rejection():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-2",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "rejected",
        },
        _load(20, "a"),
        _gpu_load(30, "a"),
    ]

    with pytest.raises(AssertionError, match="run2: SSD load rejection"):
        _validate_restart_reuse(
            _stage_result(), events, persisted_keys={"a"}
        )


def test_restart_reuse_rejects_missing_physical_read_bytes():
    events = [_load(20, "a", completed_bytes=0), _gpu_load(30, "a")]

    with pytest.raises(AssertionError, match="physical completed bytes"):
        _validate_restart_reuse(
            _stage_result(read_bytes=0), events, persisted_keys={"a"}
        )


def test_restart_reuse_rejects_gpu_completion_before_ssd_load():
    events = [_gpu_load(10, "a"), _load(20, "a")]

    with pytest.raises(AssertionError, match="did not restore a run1 key"):
        _validate_restart_reuse(
            _stage_result(), events, persisted_keys={"a"}
        )


def test_restart_reuse_rejects_key_outside_run1_persisted_set():
    events = [_load(20, "other"), _gpu_load(30, "other")]

    with pytest.raises(AssertionError, match="did not restore a run1 key"):
        _validate_restart_reuse(
            _stage_result(), events, persisted_keys={"a"}
        )


def test_restart_reuse_rejects_load_after_first_new_publication():
    events = [
        {
            "event": "ssd_store_published",
            "run_id": "run-2",
            "timestamp_ns": 10,
            "success": True,
            "key_id": "new",
        },
        _load(20, "a"),
        _gpu_load(30, "a"),
    ]

    with pytest.raises(AssertionError, match="before this run's first store"):
        _validate_restart_reuse(
            _stage_result(), events, persisted_keys={"a"}
        )


def test_corruption_recovery_requires_unaffected_physical_restore():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        _load(20, "good", run_id="run-3"),
        _gpu_load(30, "good", run_id="run-3"),
    ]

    evidence = _validate_corruption_recovery(
        _stage_result(run_id="run-3"),
        events,
        persisted_keys={"bad", "good"},
        corrupt_key="bad",
    )

    assert evidence["unaffected_reused_key_count"] == 1
    assert evidence["unaffected_causal_tokens"] == 16


def test_corruption_recovery_rejects_external_hits_below_unaffected_causal_tokens():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        {
            "event": "ssd_store_published",
            "run_id": "run-3",
            "timestamp_ns": 20,
            "success": True,
            "key_id": "bad",
        },
        {**_store(30, completed=("bad",)), "run_id": "run-3"},
        _load(40, "bad", run_id="run-3"),
        _gpu_load(50, "bad", run_id="run-3"),
        _load(60, "good", run_id="run-3"),
        _gpu_load(70, "good", run_id="run-3", tokens=32),
    ]

    with pytest.raises(AssertionError, match="cover unaffected causal"):
        _validate_corruption_recovery(
            _stage_result(run_id="run-3", external_tokens=16, gpu_blocks=2),
            events,
            persisted_keys={"bad", "good"},
            corrupt_key="bad",
        )


def test_corruption_recovery_rejects_corrupt_key_as_successful_load():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        _load(20, "bad", run_id="run-3"),
        _gpu_load(30, "bad", run_id="run-3"),
        _load(40, "good", run_id="run-3"),
        _gpu_load(50, "good", run_id="run-3"),
    ]

    with pytest.raises(AssertionError, match="corrupt payload"):
        _validate_corruption_recovery(
            _stage_result(run_id="run-3", external_tokens=32, gpu_blocks=2),
            events,
            persisted_keys={"bad", "good"},
            corrupt_key="bad",
        )


def test_corruption_recovery_accepts_restore_after_valid_republication():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        {
            "event": "ssd_store_published",
            "run_id": "run-3",
            "timestamp_ns": 20,
            "success": True,
            "key_id": "bad",
        },
        {
            "event": "ssd_store_complete",
            "run_id": "run-3",
            "timestamp_ns": 30,
            "success": True,
            "completed_blocks": 1,
            "completed_bytes": 128,
            "completed_key_ids": ["bad"],
            "skipped_existing_key_ids": [],
        },
        _load(40, "bad", run_id="run-3"),
        _gpu_load(50, "bad", run_id="run-3"),
        _load(60, "good", run_id="run-3"),
        _gpu_load(70, "good", run_id="run-3"),
    ]

    evidence = _validate_corruption_recovery(
        _stage_result(run_id="run-3", external_tokens=32, gpu_blocks=2),
        events,
        persisted_keys={"bad", "good"},
        corrupt_key="bad",
    )

    assert evidence["target_republished"] is True
    assert evidence["target_restored_after_republication"] is True


def test_corruption_recovery_resets_republication_after_later_rejection():
    events = [
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 10,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        {
            "event": "ssd_store_published",
            "run_id": "run-3",
            "timestamp_ns": 20,
            "success": True,
            "key_id": "bad",
        },
        {
            "event": "ssd_store_complete",
            "run_id": "run-3",
            "timestamp_ns": 30,
            "success": True,
            "completed_blocks": 1,
            "completed_bytes": 128,
            "completed_key_ids": ["bad"],
            "skipped_existing_key_ids": [],
        },
        {
            "event": "ssd_load_rejected",
            "run_id": "run-3",
            "timestamp_ns": 40,
            "success": False,
            "key_id": "bad",
            "failure_code": "checksum_mismatch",
            "quarantined": True,
        },
        _load(50, "bad", run_id="run-3"),
        _gpu_load(60, "bad", run_id="run-3"),
        _load(70, "good", run_id="run-3"),
        _gpu_load(80, "good", run_id="run-3"),
    ]

    with pytest.raises(AssertionError, match="successful SSD load"):
        _validate_corruption_recovery(
            _stage_result(run_id="run-3", external_tokens=32, gpu_blocks=2),
            events,
            persisted_keys={"bad", "good"},
            corrupt_key="bad",
        )


def test_validate_saver_file_accepts_valid_republication(tmp_path):
    payload = b"replacement-payload"
    checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
    header = json.dumps(
        {
            "block_hash": "abc",
            "group": 0,
            "payload_size": len(payload),
            "checksum": checksum,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    path = tmp_path / "block.saver"
    path.write_bytes(
        struct.pack("<8sII", b"SVRKVSSD", 1, len(header)) + header + payload
    )

    result = _validate_saver_file(path, "abc:g0")

    assert result["payload_bytes"] == len(payload)


def test_validate_saver_file_rejects_corrupt_republication(tmp_path):
    payload = b"corrupt"
    header = json.dumps(
        {
            "block_hash": "abc",
            "group": 0,
            "payload_size": len(payload),
            "checksum": "0" * 32,
        }
    ).encode()
    path = tmp_path / "block.saver"
    path.write_bytes(
        struct.pack("<8sII", b"SVRKVSSD", 1, len(header)) + header + payload
    )

    with pytest.raises(AssertionError, match="checksum"):
        _validate_saver_file(path, "abc:g0")
