from __future__ import annotations

from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
)


def _publish_group(
    index: ResidentCandidateIndex,
    content_id: str,
    *,
    token_start: int,
    reuse_count: int,
    group_count: int = 1,
    tier: str = "cpu",
) -> None:
    for group_index in range(group_count):
        index.publish_member(
            tier,
            content_id,
            group_index,
            f"{content_id}-key-{group_index}",
            group_count,
            ResidentValue(
                reuse_count=reuse_count,
                request_seen_count=reuse_count + 1,
                token_start=token_start,
                last_access_step=reuse_count + 1,
            ),
        )


def test_prefix_value_evicts_low_reuse_before_later_hot_group() -> None:
    for tier in ("cpu", "ssd"):
        index = ResidentCandidateIndex()
        _publish_group(
            index,
            "early-rare",
            token_start=0,
            reuse_count=0,
            tier=tier,
        )
        _publish_group(
            index,
            "late-frequent",
            token_start=128,
            reuse_count=8,
            tier=tier,
        )

        lru = index.plan(tier, "lru", 1, lambda _candidate: True)
        reuse = index.plan(
            tier, "prefix_value", 1, lambda _candidate: True
        )

        assert lru is not None
        assert reuse is not None
        assert lru.logical_content_ids == ("early-rare",)
        assert reuse.logical_content_ids == ("early-rare",)


def test_prefix_value_expires_stale_historical_credit() -> None:
    index = ResidentCandidateIndex()
    index.publish_member(
        "cpu",
        "stale-hot",
        0,
        "stale-hot-key",
        1,
        ResidentValue(12, 13, 0, 1),
    )
    index.publish_member(
        "cpu",
        "recent-scan",
        0,
        "recent-scan-key",
        1,
        ResidentValue(0, 1, 0, 700),
    )

    plan = index.plan(
        "cpu", "prefix_value", 1, lambda _candidate: True
    )

    assert plan is not None
    assert plan.logical_content_ids == ("stale-hot",)


def test_prefix_value_protects_a_reused_prefix_anchor() -> None:
    index = ResidentCandidateIndex()
    index.publish_member(
        "cpu",
        "anchor",
        0,
        "anchor-key",
        1,
        ResidentValue(1, 2, 0, 20, 8),
    )
    index.publish_member(
        "cpu",
        "tail",
        0,
        "tail-key",
        1,
        ResidentValue(1, 2, 128, 20, 0),
    )

    plan = index.plan("cpu", "prefix_value", 1, lambda _candidate: True)

    assert plan is not None
    assert plan.logical_content_ids == ("tail",)


def test_prefix_value_value_and_recency_break_position_ties() -> None:
    index = ResidentCandidateIndex()
    values = (
        ("low-probability", ResidentValue(0, 9, 64, 9)),
        ("old", ResidentValue(1, 2, 64, 1)),
        ("recent-old-lru", ResidentValue(1, 2, 64, 2)),
        ("recent-new-lru", ResidentValue(1, 2, 64, 2)),
        ("high-probability", ResidentValue(1, 1, 64, 9)),
    )
    for content_id, value in values:
        index.publish_member(
            "cpu", content_id, 0, f"{content_id}-key", 1, value
        )

    plan = index.plan(
        "cpu", "prefix_value", len(values), lambda _candidate: True
    )

    assert plan is not None
    assert plan.logical_content_ids == (
        "low-probability",
        "old",
        "recent-old-lru",
        "recent-new-lru",
        "high-probability",
    )


def test_prefix_value_releases_multiple_complete_groups_exactly() -> None:
    index = ResidentCandidateIndex()
    _publish_group(
        index,
        "early-rare",
        token_start=0,
        reuse_count=0,
        group_count=2,
    )
    _publish_group(
        index,
        "late",
        token_start=128,
        reuse_count=4,
        group_count=2,
    )
    _publish_group(
        index,
        "latest",
        token_start=256,
        reuse_count=8,
        group_count=2,
    )

    plan = index.plan(
        "cpu", "prefix_value", 4, lambda _candidate: True
    )

    assert plan is not None
    assert plan.logical_content_ids == ("early-rare", "late")
    assert plan.release_units == 4
    assert tuple(candidate.release_units for candidate in plan.candidates) == (
        2,
        2,
    )
    assert plan.physical_keys == (
        "early-rare-key-0",
        "early-rare-key-1",
        "late-key-0",
        "late-key-1",
    )


def test_prefix_value_depth_only_breaks_equal_value_ties() -> None:
    index = ResidentCandidateIndex()
    _publish_group(
        index, "early-frequent", token_start=0, reuse_count=8
    )
    _publish_group(index, "late-rare", token_start=128, reuse_count=0)

    initial = index.plan(
        "cpu", "prefix_value", 1, lambda _candidate: True
    )
    assert initial is not None
    assert initial.logical_content_ids == ("late-rare",)

    index.refresh_member(
        "cpu",
        "early-frequent",
        0,
        ResidentValue(
            reuse_count=8,
            request_seen_count=9,
            token_start=256,
            last_access_step=9,
        ),
    )
    refreshed = index.plan(
        "cpu", "prefix_value", 1, lambda _candidate: True
    )

    assert refreshed is not None
    assert refreshed.logical_content_ids == ("late-rare",)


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
