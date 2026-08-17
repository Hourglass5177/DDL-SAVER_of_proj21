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


def test_reuse_prefix_evicts_low_reuse_before_later_hot_group() -> None:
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

        prefix = index.reuse_plan(
            tier, "reuse_prefix", 1, lambda _candidate: True
        )

        assert prefix is not None
        assert prefix.logical_content_ids == ("early-rare",)


def test_reuse_prefix_orders_by_accumulated_value() -> None:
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

    plan = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
    )

    assert plan is not None
    assert plan.logical_content_ids == ("recent-scan",)


def test_reuse_prefix_uses_depth_only_after_value_ties() -> None:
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

    plan = index.reuse_plan(
        "cpu", "reuse_prefix", len(values), lambda _candidate: True
    )

    assert plan is not None
    assert plan.logical_content_ids == (
        "low-probability",
        "high-probability",
        "old",
        "recent-old-lru",
        "recent-new-lru",
    )


def test_reuse_prefix_releases_multiple_complete_groups_exactly() -> None:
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

    plan = index.reuse_plan(
        "cpu", "reuse_prefix", 4, lambda _candidate: True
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


def test_reuse_prefix_depth_only_breaks_equal_value_ties() -> None:
    index = ResidentCandidateIndex()
    _publish_group(
        index, "early-frequent", token_start=0, reuse_count=8
    )
    _publish_group(index, "late-rare", token_start=128, reuse_count=0)

    initial = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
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
    refreshed = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
    )

    assert refreshed is not None
    assert refreshed.logical_content_ids == ("late-rare",)
