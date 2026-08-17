from __future__ import annotations

from src.saver.engine.prefix_closure import (
    CommittedPrefixIndex,
    PrefixGroup,
)


def _groups(*contents: str) -> tuple[PrefixGroup, ...]:
    return tuple(
        PrefixGroup(content, position, 16, 64)
        for position, content in enumerate(contents)
    )


def _ready(
    index: CommittedPrefixIndex,
    tier: str,
    content: str,
    version: int = 0,
) -> None:
    update = index.update_ready_state(
        tier,
        content,
        content_residency_version=version,
        ready=True,
        state="ready",
    )
    assert update.applied


def test_committed_chain_reports_successor_prefix_externality() -> None:
    index = CommittedPrefixIndex()
    result = index.commit_chain(
        _groups("root", "anchor", "child", "tail"),
        clean=True,
        committed=True,
    )
    assert result.inserted
    for content in ("root", "anchor", "child", "tail"):
        _ready(index, "gpu", content)

    externality = index.closure_externality("anchor", "gpu")
    assert externality.available
    assert externality.successor_groups == 2
    assert externality.successor_tokens == 32
    assert externality.successor_bytes == 128


def test_other_tier_copy_removes_anchor_externality() -> None:
    index = CommittedPrefixIndex()
    index.commit_chain(
        _groups("anchor", "child"), clean=True, committed=True
    )
    for content in ("anchor", "child"):
        _ready(index, "gpu", content)
    _ready(index, "cpu", "anchor")
    externality = index.closure_externality("anchor", "gpu")
    assert externality.available
    assert externality.successor_tokens == 0


def test_shared_prefix_keeps_more_than_eight_recent_memberships() -> None:
    index = CommittedPrefixIndex()
    for number in range(32):
        result = index.commit_chain(
            _groups("shared", f"tail-{number}"),
            clean=True,
            committed=True,
        )
        assert result.committed
        _ready(index, "gpu", f"tail-{number}")
    _ready(index, "gpu", "shared")

    externality = index.closure_externality("shared", "gpu")
    assert externality.available
    assert len(externality.diagnostics) == 32
    assert externality.successor_tokens == 16


def test_unready_membership_does_not_censor_a_ready_recent_membership() -> None:
    index = CommittedPrefixIndex()
    index.commit_chain(
        _groups("shared", "ready-child"), clean=True, committed=True
    )
    index.commit_chain(
        _groups("shared", "missing-child"), clean=True, committed=True
    )
    _ready(index, "gpu", "shared")
    _ready(index, "gpu", "ready-child")

    externality = index.closure_externality("shared", "gpu")
    assert externality.available
    assert externality.successor_tokens == 16


def test_capacity_rolls_oldest_chains_instead_of_poisoning_new_coverage() -> None:
    index = CommittedPrefixIndex()
    index.chain_capacity = 3
    for number in range(4):
        result = index.commit_chain(
            _groups(f"root-{number}", f"tail-{number}"),
            clean=True,
            committed=True,
        )
        assert result.committed
    assert index.chain_count == 3
    assert not index.closure_externality("root-0", "gpu").available
    _ready(index, "gpu", "root-3")
    _ready(index, "gpu", "tail-3")
    assert index.closure_externality("root-3", "gpu").available


def test_epoch_reset_requires_fresh_readiness() -> None:
    index = CommittedPrefixIndex()
    index.commit_chain(
        _groups("anchor", "child"), clean=True, committed=True
    )
    _ready(index, "gpu", "anchor")
    _ready(index, "gpu", "child")
    assert index.closure_externality("anchor", "gpu").available
    assert index.mark_tier_epoch_unknown("gpu")
    assert not index.closure_externality("anchor", "gpu").available
    assert index.reset_tier_epoch("gpu")
    _ready(index, "gpu", "anchor", 1)
    _ready(index, "gpu", "child", 1)
    assert index.closure_externality("anchor", "gpu").available


def test_only_clean_complete_dense_chains_are_committed() -> None:
    index = CommittedPrefixIndex()
    assert not index.commit_chain(
        _groups("a"), clean=False, committed=True
    ).committed
    assert not index.commit_chain(
        (
            PrefixGroup("a", 0, 16, 64),
            PrefixGroup("b", 2, 16, 64),
        ),
        clean=True,
        committed=True,
    ).committed
    assert index.chain_count == 0
