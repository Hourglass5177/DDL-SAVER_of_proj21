"""Focused tests for the bounded committed-prefix closure index."""

from __future__ import annotations

from src.saver.engine.prefix_closure import (
    PREFIX_CLOSURE_CHAIN_CAPACITY,
    PREFIX_CLOSURE_CONTENT_MEMBERSHIP_CAPACITY,
    PREFIX_CLOSURE_MEMBERSHIP_CAPACITY,
    CommittedPrefixIndex,
    PrefixGroup,
)


def _group(
    content_id: str,
    position: int,
    tokens: int | None = 1,
    byte_count: int | None = 10,
    *,
    complete: bool = True,
    expected_group_count: int = 1,
) -> PrefixGroup:
    return PrefixGroup(
        content_id,
        position,
        tokens,
        byte_count,
        expected_group_count=expected_group_count,
        group_indices=(
            tuple(range(expected_group_count)) if complete else ()
        ),
    )


def _commit(
    index: CommittedPrefixIndex, groups: list[PrefixGroup]
) -> None:
    result = index.commit_chain(groups, clean=True, committed=True)
    assert result.committed


def _ready(
    index: CommittedPrefixIndex,
    contents: list[str] | tuple[str, ...],
    tier: str = "gpu",
    *,
    version: int = 0,
) -> None:
    for content_id in contents:
        update = index.update_ready_state(
            tier,
            content_id,
            content_residency_version=version,
            ready=True,
        )
        assert update.applied


def test_only_clean_commits_survive_and_request_identity_is_not_retained() -> None:
    index = CommittedPrefixIndex()
    first = [_group("a", 0)]

    aborted = index.commit_chain(
        first,
        clean=True,
        committed=False,
        request_id="reused",
        generation=1,
    )
    unclean = index.commit_chain(
        first,
        clean=False,
        committed=True,
        request_id="reused",
        generation=1,
    )
    assert not aborted.committed
    assert aborted.reason == "aborted"
    assert not unclean.committed
    assert unclean.reason == "unclean"
    assert index.chain_count == 0

    accepted = index.commit_chain(
        first,
        clean=True,
        committed=True,
        request_id="reused",
        generation=1,
    )
    unrelated = index.commit_chain(
        [_group("b", 0)],
        clean=True,
        committed=True,
        request_id="reused",
        generation=1,
    )
    duplicate = index.commit_chain(
        first,
        clean=True,
        committed=True,
        request_id="different",
        generation=99,
    )

    assert accepted.inserted
    assert unrelated.inserted
    assert duplicate.committed and duplicate.deduplicated
    assert duplicate.chain_id == accepted.chain_id
    assert index.chain_count == 2
    assert index.membership_count == 2


def test_first_position_gap_or_incomplete_group_truncates_the_chain() -> None:
    gap_index = CommittedPrefixIndex()
    gap = gap_index.commit_chain(
        [_group("root", 0), _group("skipped", 2), _group("later", 3)],
        clean=True,
        committed=True,
    )
    assert gap.committed
    assert gap.truncated
    assert gap.committed_groups == 1
    assert gap.reason == "position_gap"
    assert not gap_index.update_ready_state(
        "gpu", "skipped", content_residency_version=0, ready=True
    ).applied

    incomplete_index = CommittedPrefixIndex()
    incomplete = incomplete_index.commit_chain(
        [
            _group("root", 0),
            _group("partial", 1, complete=False),
            _group("later", 2),
        ],
        clean=True,
        committed=True,
    )
    assert incomplete.committed
    assert incomplete.truncated
    assert incomplete.committed_groups == 1
    assert incomplete.reason == "incomplete_group"
    assert not incomplete_index.update_ready_state(
        "gpu", "partial", content_residency_version=0, ready=True
    ).applied


def test_incomplete_cpu_not_ready_and_ssd_pending_or_failed_clear_bits() -> None:
    index = CommittedPrefixIndex()
    _commit(index, [_group("anchor", 0), _group("child", 1)])
    _ready(index, ["anchor", "child"])

    assert index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=0,
        ready=True,
        complete=False,
    ).ready is False
    assert index.update_ready_state(
        "cpu", "child", content_residency_version=0, state="not_ready"
    ).ready is False
    assert index.update_ready_state(
        "ssd", "child", content_residency_version=0, state="pending"
    ).ready is False

    pending = index.closure_externality("anchor", "gpu")
    assert pending.available
    assert pending.successor_groups == 0
    assert pending.diagnostics[0].recoverable_prefix_length == 1
    assert pending.diagnostics[0].cpu_ready_mask == 0
    assert pending.diagnostics[0].ssd_ready_mask == 0

    pending_replay = index.update_ready_state(
        "ssd", "child", content_residency_version=0, state="pending"
    )
    assert pending_replay.applied
    assert pending_replay.reason == "idempotent_ready_state"

    failed_update = index.update_ready_state(
        "ssd", "child", content_residency_version=0, state="failed"
    )
    assert not failed_update.applied
    assert not failed_update.ready
    assert failed_update.reason == "conflicting_content_residency_version"
    failed = index.closure_externality("anchor", "gpu")
    assert failed.successor_groups == 0
    assert failed.diagnostics[0].ssd_ready_mask == 0


def test_other_tier_copy_makes_externality_zero() -> None:
    index = CommittedPrefixIndex()
    _commit(
        index,
        [_group("anchor", 0), _group("one", 1), _group("two", 2)],
    )
    _ready(index, ["anchor", "one", "two"])
    _ready(index, ["anchor"], tier="cpu")

    externality = index.closure_externality("anchor", "gpu")

    assert externality.available
    assert externality.successor_groups == 0
    assert externality.successor_tokens == 0
    assert externality.successor_bytes == 0
    assert externality.diagnostics[0].reason == "other_tier_copy"


def test_exact_first_zero_math_and_gap_before_anchor() -> None:
    index = CommittedPrefixIndex()
    contents = ["zero", "anchor", "two", "gap"]
    _commit(
        index,
        [_group(content_id, position) for position, content_id in enumerate(contents)],
    )
    _ready(index, ["zero"], tier="gpu")
    _ready(index, ["anchor"], tier="cpu")
    _ready(index, ["two"], tier="ssd")

    root_externality = index.closure_externality("zero", "gpu")
    anchor_externality = index.closure_externality("anchor", "cpu")
    assert root_externality.diagnostics[0].recoverable_prefix_length == 3
    assert root_externality.successor_groups == 2
    assert anchor_externality.successor_groups == 1

    assert index.update_ready_state(
        "gpu", "zero", content_residency_version=1, ready=False
    ).applied
    after_prior_gap = index.closure_externality("anchor", "cpu")
    assert after_prior_gap.available
    assert after_prior_gap.successor_groups == 0
    assert after_prior_gap.diagnostics[0].recoverable_prefix_length == 0
    assert after_prior_gap.diagnostics[0].reason == "anchor_at_or_after_gap"


def test_successor_token_and_byte_prefix_sums_exclude_candidate() -> None:
    index = CommittedPrefixIndex()
    groups = [
        _group("anchor", 0, 5, 50),
        _group("one", 1, 7, 70),
        _group("two", 2, 11, 110),
        _group("gap", 3, 13, 130),
    ]
    _commit(index, groups)
    _ready(index, ["anchor", "one", "two"])

    externality = index.closure_externality("anchor", "gpu")

    assert externality.successor_groups == 2
    assert externality.successor_tokens == 18
    assert externality.successor_bytes == 180


def test_branches_are_deduplicated_and_externality_takes_max() -> None:
    index = CommittedPrefixIndex()
    short = [_group("root", 0, 2, 20), _group("short", 1, 3, 30)]
    long = [
        _group("root", 0, 2, 20),
        _group("long-1", 1, 5, 50),
        _group("long-2", 2, 7, 70),
    ]
    _commit(index, short)
    duplicate = index.commit_chain(short, clean=True, committed=True)
    _commit(index, long)
    _ready(index, ["root", "short", "long-1", "long-2"])

    externality = index.closure_externality("root", "gpu")

    assert duplicate.deduplicated
    assert index.chain_count == 2
    assert index.membership_count == 5
    assert len(externality.diagnostics) == 2
    assert externality.successor_groups == 2
    assert externality.successor_tokens == 12
    assert externality.successor_bytes == 120


def test_mixed_calculable_and_missing_geometry_memberships_fail_whole_query() -> None:
    index = CommittedPrefixIndex()
    _commit(
        index,
        [_group("root", 0, 2, 20), _group("valid-child", 1, 5, 50)],
    )
    _commit(
        index,
        [
            _group("root", 0, 2, 20),
            _group("missing-child", 1, None, 70),
        ],
    )
    _ready(index, ["root", "valid-child", "missing-child"])

    externality = index.closure_externality("root", "gpu")

    assert not externality.available
    assert externality.reason == "missing_geometry"
    assert externality.successor_groups == 0
    assert externality.successor_tokens == 0
    assert externality.successor_bytes == 0
    assert [diagnostic.available for diagnostic in externality.diagnostics] == [
        True,
        False,
    ]
    assert externality.diagnostics[0].successor_tokens == 5
    assert externality.diagnostics[1].reason == "missing_geometry"


def test_hard_caps_fail_closed_without_partial_growth() -> None:
    chain_limited = CommittedPrefixIndex()
    for ordinal in range(PREFIX_CLOSURE_CHAIN_CAPACITY):
        result = chain_limited.commit_chain(
            [_group(f"chain-{ordinal}", 0)], clean=True, committed=True
        )
        assert result.committed
    rejected_chain_groups = [
        _group(f"chain-overflow-{position}", position)
        for position in range(12)
    ]
    rejected_chain = chain_limited.commit_chain(
        rejected_chain_groups, clean=True, committed=True
    )
    assert not rejected_chain.committed
    assert rejected_chain.reason == "chain_capacity"
    assert chain_limited.chain_count == PREFIX_CLOSURE_CHAIN_CAPACITY
    assert chain_limited.membership_count == PREFIX_CLOSURE_CHAIN_CAPACITY
    for group in rejected_chain_groups:
        query = chain_limited.closure_externality(group.content_id, "gpu")
        assert not query.available
        assert query.reason == "coverage_tainted"

    membership_limited = CommittedPrefixIndex()
    full_membership_chain = [
        _group(f"member-{position}", position)
        for position in range(PREFIX_CLOSURE_MEMBERSHIP_CAPACITY)
    ]
    _commit(membership_limited, full_membership_chain)
    assert (
        membership_limited.membership_count
        == PREFIX_CLOSURE_MEMBERSHIP_CAPACITY
    )
    rejected_membership_groups = [
        _group(f"membership-overflow-{position}", position)
        for position in range(12)
    ]
    rejected_memberships = membership_limited.commit_chain(
        rejected_membership_groups,
        clean=True,
        committed=True,
    )
    assert not rejected_memberships.committed
    assert rejected_memberships.reason == "membership_capacity"
    assert (
        membership_limited.membership_count
        == PREFIX_CLOSURE_MEMBERSHIP_CAPACITY
    )
    assert membership_limited.chain_count == 1
    assert PREFIX_CLOSURE_MEMBERSHIP_CAPACITY == 4096
    for group in rejected_membership_groups:
        query = membership_limited.closure_externality(
            group.content_id, "gpu"
        )
        assert query.reason == "coverage_tainted"

    content_limited = CommittedPrefixIndex()
    for branch in range(PREFIX_CLOSURE_CONTENT_MEMBERSHIP_CAPACITY):
        _commit(
            content_limited,
            [_group("shared", 0), _group(f"branch-{branch}", 1)],
        )
    before = content_limited.membership_count
    rejected_content_groups = [_group("shared", 0)] + [
        _group(f"branch-overflow-{position}", position)
        for position in range(1, 12)
    ]
    rejected_content = content_limited.commit_chain(
        rejected_content_groups,
        clean=True,
        committed=True,
    )
    assert not rejected_content.committed
    assert rejected_content.reason == "content_membership_capacity"
    assert content_limited.membership_count == before
    assert content_limited.chain_count == 8
    diagnostics = content_limited.state_summary()["diagnostics"]
    assert diagnostics["content_membership_capacity"] == 1
    for group in rejected_content_groups:
        query = content_limited.closure_externality(group.content_id, "gpu")
        assert not query.available
        assert query.reason == "coverage_tainted"
    summary = content_limited.state_summary()
    assert summary["taints"]["coverage"] == len(rejected_content_groups)

    content_limited.reset()
    assert content_limited.state_summary()["taints"]["contents"] == 0
    assert (
        content_limited.closure_externality("shared", "gpu").reason
        == "untracked_content"
    )


def test_canonical_content_geometry_conflicts_reject_and_taint_transaction() -> None:
    conflicting_geometries = (
        (6, 50, 2),
        (5, 60, 2),
        (5, 50, 1),
    )
    for ordinal, (tokens, byte_count, expected_group_count) in enumerate(
        conflicting_geometries
    ):
        index = CommittedPrefixIndex()
        original = _group(
            "shared",
            0,
            5,
            50,
            expected_group_count=2,
        )
        _commit(index, [original])
        entry = index._contents["shared"]
        assert (
            entry.token_count,
            entry.byte_count,
            entry.expected_group_count,
        ) == (5, 50, 2)
        before = (index.chain_count, index.membership_count)

        rejected_groups = [
            _group(f"other-{ordinal}", 0),
            _group(
                "shared",
                1,
                tokens,
                byte_count,
                expected_group_count=expected_group_count,
            ),
        ]
        rejected = index.commit_chain(
            rejected_groups, clean=True, committed=True
        )

        assert not rejected.committed
        assert rejected.reason == "geometry_conflict"
        assert (index.chain_count, index.membership_count) == before
        for group in rejected_groups:
            query = index.closure_externality(group.content_id, "gpu")
            assert not query.available
            assert query.reason == "geometry_tainted"
        assert index.state_summary()["taints"]["geometry"] == 2


def test_duplicate_content_within_chain_rejects_and_taints_all_participants() -> None:
    index = CommittedPrefixIndex()
    groups = [
        _group("duplicate", 0),
        _group("middle", 1),
        _group("duplicate", 2),
    ]

    rejected = index.commit_chain(groups, clean=True, committed=True)

    assert not rejected.committed
    assert rejected.reason == "duplicate_content"
    assert index.chain_count == 0
    assert index.membership_count == 0
    for content_id in ("duplicate", "middle"):
        query = index.closure_externality(content_id, "gpu")
        assert not query.available
        assert query.reason == "duplicate_content_tainted"
    assert index.state_summary()["taints"]["duplicate_content"] == 2


def test_taint_tracking_cap_broadens_to_global_fail_closed_state() -> None:
    index = CommittedPrefixIndex()
    index.membership_capacity = 2
    index.chain_capacity = 0

    first = index.commit_chain(
        [_group("first", 0), _group("second", 1)],
        clean=True,
        committed=True,
    )
    overflow = index.commit_chain(
        [_group("third", 0)], clean=True, committed=True
    )

    assert first.reason == "chain_capacity"
    assert overflow.reason == "chain_capacity"
    summary = index.state_summary()["taints"]
    assert summary["contents"] == 2
    assert summary["capacity"] == 2
    assert summary["global"] == "global_coverage_tainted"
    assert summary["overflow_events"] == 1
    unrelated = index.closure_externality("unrelated", "gpu")
    assert not unrelated.available
    assert unrelated.reason == "global_coverage_tainted"


def test_unknown_epoch_revalidation_and_tier_reset_fail_closed() -> None:
    index = CommittedPrefixIndex()
    _commit(index, [_group("anchor", 0), _group("child", 1)])
    _ready(index, ["anchor", "child"])
    assert index.closure_externality("anchor", "gpu").successor_groups == 1

    assert index.mark_tier_epoch_unknown("gpu")
    unknown = index.closure_externality("anchor", "gpu")
    assert not unknown.available
    assert unknown.successor_groups == 0
    assert unknown.reason == "unknown_tier_epoch"
    assert all(
        diagnostic.reason == "unknown_tier_epoch:gpu"
        for diagnostic in unknown.diagnostics
    )

    _ready(index, ["anchor", "child"], version=1)
    still_unknown = index.closure_externality("anchor", "gpu")
    assert not still_unknown.available
    assert index.revalidate_tier_epoch("gpu")
    assert index.closure_externality("anchor", "gpu").successor_groups == 1

    assert index.reset_tier_epoch("gpu")
    reset = index.closure_externality("anchor", "gpu")
    assert not reset.available
    assert reset.reason == "target_not_ready"

    replay = index.update_ready_state(
        "gpu",
        "anchor",
        content_residency_version=1,
        ready=True,
    )
    assert replay.applied
    assert replay.reason == "idempotent_ready_state"
    assert not index.closure_externality("anchor", "gpu").available

    _ready(index, ["anchor", "child"], version=2)
    republished = index.closure_externality("anchor", "gpu")
    assert republished.available
    assert republished.successor_groups == 1


def test_residency_versions_reject_old_events_and_fail_closed_on_conflict() -> None:
    index = CommittedPrefixIndex()
    _commit(index, [_group("anchor", 0), _group("child", 1)])
    _ready(index, ["anchor", "child"], version=5)
    assert index.closure_externality("anchor", "gpu").successor_groups == 1

    stale = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=4,
        ready=False,
    )
    assert not stale.applied
    assert stale.reason == "stale_content_residency_version"
    assert index.closure_externality("anchor", "gpu").successor_groups == 1

    idempotent = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=5,
        ready=True,
    )
    assert idempotent.applied
    assert idempotent.updated_memberships == 0
    assert idempotent.reason == "idempotent_ready_state"

    conflict = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=5,
        ready=False,
    )
    assert not conflict.applied
    assert conflict.reason == "conflicting_content_residency_version"
    child = index.closure_externality("child", "gpu")
    assert not child.available
    assert child.reason == "target_not_ready"

    replay_after_conflict = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=5,
        ready=True,
    )
    assert not replay_after_conflict.applied
    assert not index.closure_externality("child", "gpu").available

    republished = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=6,
        ready=True,
    )
    assert republished.applied
    assert index.closure_externality("anchor", "gpu").successor_groups == 1

    invalid = index.update_ready_state(
        "gpu",
        "child",
        content_residency_version=-1,
        ready=True,
    )
    assert not invalid.applied
    assert invalid.reason == "invalid_content_residency_version"
    summary = index.state_summary()
    assert summary["stale"]["readiness_updates"] == 1
    assert summary["stale"]["readiness_conflicts"] == 2


def test_ssd_pending_cancel_and_late_success_cannot_revive_retired_copy() -> None:
    index = CommittedPrefixIndex()
    _commit(index, [_group("anchor", 0), _group("child", 1)])
    _ready(index, ["anchor"], tier="gpu")

    pending = index.update_ready_state(
        "ssd",
        "child",
        content_residency_version=10,
        state="pending",
    )
    cancelled = index.update_ready_state(
        "ssd",
        "child",
        content_residency_version=11,
        state="cancelled",
    )
    late_success = index.update_ready_state(
        "ssd",
        "child",
        content_residency_version=10,
        state="ready",
    )

    assert pending.applied and not pending.ready
    assert cancelled.applied and not cancelled.ready
    assert not late_success.applied
    assert late_success.reason == "stale_content_residency_version"
    before_republish = index.closure_externality("anchor", "gpu")
    assert before_republish.available
    assert before_republish.successor_groups == 0
    assert before_republish.diagnostics[0].ssd_ready_mask == 0

    new_success = index.update_ready_state(
        "ssd",
        "child",
        content_residency_version=12,
        state="ready",
    )
    assert new_success.applied
    after_republish = index.closure_externality("anchor", "gpu")
    assert after_republish.available
    assert after_republish.successor_groups == 1


def test_invalid_tier_and_missing_geometry_fail_closed() -> None:
    index = CommittedPrefixIndex()
    _commit(
        index,
        [_group("anchor", 0, 1, 10), _group("child", 1, None, 20)],
    )
    _ready(index, ["anchor", "child"])

    invalid = index.closure_externality("anchor", "network")
    missing = index.closure_externality("anchor", "gpu")

    assert not invalid.available
    assert invalid.reason == "invalid_tier"
    assert not missing.available
    assert missing.reason == "missing_geometry"
    assert missing.diagnostics[0].reason == "missing_geometry"


def test_missing_geometry_at_and_after_first_zero_does_not_block_query() -> None:
    index = CommittedPrefixIndex()
    _commit(
        index,
        [
            _group("anchor", 0, 2, 20),
            _group("known-successor", 1, 3, 30),
            _group("first-gap", 2, None, 40),
            _group("irrelevant-tail", 3, None, None),
        ],
    )
    _ready(index, ["anchor", "known-successor"])

    before_gap_moves = index.closure_externality("anchor", "gpu")
    assert before_gap_moves.available
    assert before_gap_moves.successor_groups == 1
    assert before_gap_moves.successor_tokens == 3
    assert before_gap_moves.successor_bytes == 30
    assert before_gap_moves.diagnostics[0].recoverable_prefix_length == 2

    _ready(index, ["first-gap"])
    required_missing = index.closure_externality("anchor", "gpu")
    assert not required_missing.available
    assert required_missing.reason == "missing_geometry"
    assert required_missing.successor_groups == 0


def test_update_and_query_use_only_bounded_reverse_memberships() -> None:
    index = CommittedPrefixIndex()
    children = [
        f"child-{ordinal}"
        for ordinal in range(PREFIX_CLOSURE_CONTENT_MEMBERSHIP_CAPACITY)
    ]
    for child in children:
        _commit(index, [_group("anchor", 0), _group(child, 1)])

    class _NoGlobalIteration(dict):
        def __iter__(self):
            raise AssertionError("global prefix index was scanned")

        def items(self):
            raise AssertionError("global prefix index was scanned")

        def values(self):
            raise AssertionError("global prefix index was scanned")

    index._chains = _NoGlobalIteration(index._chains)
    index._contents = _NoGlobalIteration(index._contents)
    _ready(index, ["anchor", *children])

    externality = index.closure_externality("anchor", "gpu")
    assert externality.successor_groups == 1
    assert len(externality.diagnostics) == 8


def test_stale_membership_fails_closed_and_is_summarized() -> None:
    index = CommittedPrefixIndex()
    _commit(index, [_group("anchor", 0)])
    membership = index._contents["anchor"].memberships[0]
    index._chains.pop(membership.chain_id)

    externality = index.closure_externality("anchor", "gpu")

    assert not externality.available
    assert externality.reason == "stale_membership"
    assert externality.diagnostics[0].reason == "stale_membership"
    assert index.state_summary()["stale"]["memberships"] == 1
