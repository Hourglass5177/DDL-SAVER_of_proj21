from __future__ import annotations

from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
)


def test_online_recovery_order_tracks_publish_refresh_touch_and_retire() -> None:
    index = ResidentCandidateIndex()
    shared = ResidentValue(last_access_step=0)
    index.publish_member("cpu", "first", 0, "first-key", 1, shared)
    index.publish_member("cpu", "second", 0, "second-key", 1, shared)

    initial = index.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    )
    assert initial is not None
    assert initial.logical_content_ids == ("first",)

    index.touch("cpu", "first")
    touched = index.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    )
    assert touched is not None
    assert touched.logical_content_ids == ("second",)

    index.refresh_member(
        "cpu",
        "second",
        0,
        ResidentValue(last_access_step=128),
    )
    refreshed = index.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    )
    assert refreshed is not None
    assert refreshed.logical_content_ids == ("first",)

    index.retire_member("cpu", "first", 0, "first-key")
    retired = index.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    )
    assert retired is not None
    assert retired.logical_content_ids == ("second",)


def test_online_recovery_plan_is_probability_first() -> None:
    index = ResidentCandidateIndex()
    values = {
        "lower-risk-expensive": ResidentValue(
            reuse_count=0,
            request_seen_count=6,
            token_start=0,
            last_access_step=0,
        ),
        "higher-risk-cheap": ResidentValue(
            reuse_count=0,
            request_seen_count=0,
            token_start=100,
            last_access_step=0,
        ),
    }
    for content_id, value in values.items():
        index.publish_member(
            "ssd", content_id, 0, f"{content_id}-key", 1, value
        )

    plan = index.online_recovery_plan(
        "ssd", 1, lambda _candidate: True
    )

    assert plan is not None
    assert plan.expert == "expected_recovery_cost"
    assert plan.logical_content_ids == ("lower-risk-expensive",)


def test_online_recovery_plan_uses_full_order_and_exact_legal_units() -> None:
    index = ResidentCandidateIndex()
    shared = ResidentValue(last_access_step=0)
    index.publish_member("cpu", "too-large", 0, "large-0", 2, shared)
    index.publish_member("cpu", "too-large", 1, "large-1", 2, shared)
    index.publish_member("cpu", "illegal", 0, "illegal-key", 1, shared)
    index.publish_member("cpu", "selected", 0, "selected-key", 1, shared)

    plan = index.online_recovery_plan(
        "cpu",
        1,
        lambda candidate: candidate.logical_content_id != "illegal",
    )

    assert plan is not None
    assert plan.release_units == 1
    assert plan.logical_content_ids == ("selected",)


def test_online_recovery_has_no_resident_queue_state_and_survives_clear() -> None:
    index = ResidentCandidateIndex()
    assert not hasattr(index, "_online_recovery_enabled")
    assert not hasattr(index, "_online_recovery_heaps")
    assert "online_recovery_queue_entries" not in (
        index.state_summary()["tiers"]["cpu"]
    )

    index.clear()
    index.publish_member(
        "cpu", "after-clear", 0, "after-clear-key", 1, ResidentValue()
    )
    assert index.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    ) is not None


def test_online_recovery_frontier_is_bounded_before_legal_filtering() -> None:
    index = ResidentCandidateIndex()
    for ordinal in range(300):
        index.publish_member(
            "cpu",
            f"content-{ordinal}",
            0,
            f"key-{ordinal}",
            1,
            ResidentValue(last_access_step=ordinal),
        )

    frontier = index.online_recovery_frontier(
        "cpu", 1, lambda _candidate: True
    )

    assert len(frontier) == 24
    assert frontier[0].logical_content_id == "content-0"

    greedy_frontier = index.online_recovery_frontier(
        "cpu",
        10,
        lambda _candidate: True,
        min_nodes=16,
        max_nodes=32,
    )
    exact_frontier = index.online_recovery_frontier(
        "cpu", 20, lambda _candidate: True
    )

    assert len(greedy_frontier) == 32
    assert len(exact_frontier) == 64

    filtered = index.online_recovery_frontier(
        "cpu",
        1,
        lambda candidate: candidate.logical_content_id == "content-24",
    )
    assert filtered == ()
