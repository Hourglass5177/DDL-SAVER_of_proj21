import pytest

from experiments.run_persistence_gate import (
    _completed_key_ids,
    _reconcile_persistence_events,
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
