from __future__ import annotations

from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
)


def test_online_recovery_heap_tracks_publish_refresh_and_touch() -> None:
    index = ResidentCandidateIndex(enable_online_recovery=True)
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


def test_online_recovery_plan_is_probability_first_and_does_not_scan_groups() -> None:
    index = ResidentCandidateIndex(enable_online_recovery=True)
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

    class _NoResidentTableIteration(dict):
        def __iter__(self):
            raise AssertionError("online planning scanned resident groups")

        def items(self):
            raise AssertionError("online planning scanned resident groups")

        def values(self):
            raise AssertionError("online planning scanned resident groups")

    index._groups["ssd"] = _NoResidentTableIteration(index._groups["ssd"])
    plan = index.online_recovery_plan(
        "ssd", 1, lambda _candidate: True
    )

    assert plan is not None
    assert plan.expert == "expected_recovery_cost"
    assert plan.logical_content_ids == ("lower-risk-expensive",)


def test_online_recovery_index_is_opt_in_and_survives_clear() -> None:
    disabled = ResidentCandidateIndex()
    disabled.publish_member(
        "cpu", "disabled", 0, "disabled-key", 1, ResidentValue()
    )
    assert disabled.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    ) is None
    assert "online_recovery_queue_entries" not in (
        disabled.state_summary()["tiers"]["cpu"]
    )

    enabled = ResidentCandidateIndex(enable_online_recovery=True)
    enabled.publish_member(
        "cpu", "enabled", 0, "enabled-key", 1, ResidentValue()
    )
    assert enabled.state_summary()["tiers"]["cpu"][
        "online_recovery_queue_entries"
    ] == 1

    enabled.clear()

    assert enabled.state_summary()["tiers"]["cpu"][
        "online_recovery_queue_entries"
    ] == 0
    enabled.publish_member(
        "cpu", "after-clear", 0, "after-clear-key", 1, ResidentValue()
    )
    assert enabled.online_recovery_plan(
        "cpu", 1, lambda _candidate: True
    ) is not None


def test_online_recovery_frontier_is_bounded_and_does_not_scan_groups() -> None:
    index = ResidentCandidateIndex(enable_online_recovery=True)
    for ordinal in range(300):
        index.publish_member(
            "cpu",
            f"content-{ordinal}",
            0,
            f"key-{ordinal}",
            1,
            ResidentValue(last_access_step=ordinal),
        )

    class _NoResidentTableIteration(dict):
        def __iter__(self):
            raise AssertionError("online frontier scanned resident groups")

        def items(self):
            raise AssertionError("online frontier scanned resident groups")

        def values(self):
            raise AssertionError("online frontier scanned resident groups")

    index._groups["cpu"] = _NoResidentTableIteration(index._groups["cpu"])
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
