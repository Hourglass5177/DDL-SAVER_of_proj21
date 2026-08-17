from __future__ import annotations

import random

import pytest

from src.saver.engine.regret2 import Regret2Engine, Regret2Plan
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentValue,
    _PriorityQueue,
)


def test_regret2_engine_commits_clean_feedback_and_discards_abort():
    engine = Regret2Engine()
    lru = Regret2Plan("lru", (b"a",), (1,))
    reuse_prefix = Regret2Plan("reuse_prefix", (b"b",), (1,))

    decision = engine.select("gpu", "request-1", (lru, reuse_prefix))
    assert decision is not None
    assert decision.expert == "lru"
    assert decision.disagreement is True
    assert engine.close_applied(decision.token, (b"a",), (1,)) is True
    committed = engine.finish_request("request-1", commit_allowed=True)
    assert committed.published_decisions == 1

    assert engine.observe_recall("request-2", b"a", source="recompute") == 1
    feedback = engine.finish_request("request-2", commit_allowed=True)
    assert feedback.feedback_updates == 1

    aborted_decision = engine.select("cpu", "request-3", (lru, reuse_prefix))
    assert aborted_decision is not None
    assert engine.close_applied(aborted_decision.token, (b"a",), (1,)) is True
    aborted = engine.finish_request("request-3", commit_allowed=False)
    assert aborted.published_decisions == 0
    summary = engine.state_summary()
    assert summary["disagreements"] == 2
    assert summary["aborts"] == 1
    assert summary["tiers"]["gpu"]["feedback_updates"] == 1


def test_resident_index_reaches_complete_groups_beyond_oldest_64():
    index = ResidentCandidateIndex()
    for ordinal in range(96):
        content = f"content-{ordinal:03d}"
        index.publish_member(
            "cpu",
            content,
            0,
            f"key-{ordinal:03d}",
            1,
            ResidentValue(
                reuse_count=100 if ordinal < 95 else 0,
                request_seen_count=2,
                token_start=ordinal * 16,
                last_access_step=ordinal,
            ),
        )

    reuse_prefix = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
    )
    assert reuse_prefix is not None
    assert reuse_prefix.logical_content_ids == ("content-095",)
    assert index.state_summary()["tiers"]["cpu"] == {
        "member_groups": 96,
        "complete_groups": 96,
        "value_queue_entries": 96,
    }


def test_priority_queue_ordered_iteration_matches_repeated_pop():
    randomizer = random.Random(17)
    insertion_order = list(range(192))
    randomizer.shuffle(insertion_order)
    queue = _PriorityQueue()
    pop_queue = _PriorityQueue()
    for ordinal in insertion_order:
        item = (
            f"content-{ordinal:03d}",
            (randomizer.randrange(12), randomizer.randrange(12)),
            randomizer.randrange(24),
        )
        for target in (queue, pop_queue):
            target.set(*item)

    heap_before = list(queue._heap)
    positions_before = dict(queue._positions)
    expected = []
    while len(pop_queue):
        expected.append(pop_queue.pop())

    assert list(queue.iter_ordered()) == expected
    assert queue._heap == heap_before
    assert queue._positions == positions_before


def test_resident_index_plan_is_repeatable_and_non_destructive():
    index = ResidentCandidateIndex()
    for group_index in range(2):
        index.publish_member(
            "cpu",
            "oversize",
            group_index,
            f"oversize-key-{group_index}",
            2,
            ResidentValue(),
        )
    for logical_content_id in ("illegal", "selected"):
        index.publish_member(
            "cpu",
            logical_content_id,
            0,
            f"{logical_content_id}-key",
            1,
            ResidentValue(),
        )

    def queue_state():
        queue = index._value_heaps["cpu"]
        return list(queue._heap), dict(queue._positions)

    state_before = queue_state()
    clocks_before = (
        index._event_sequence,
        index._residency_epoch_sequence,
        {
            logical_content_id: (
                group.version,
                group.lru_event,
                group.residency_epoch,
            )
            for logical_content_id, group in index._groups["cpu"].items()
        },
    )
    examined = []

    def legal(candidate):
        examined.append(candidate.logical_content_id)
        return candidate.logical_content_id != "illegal"

    first = index.reuse_plan("cpu", "reuse_prefix", 1, legal)
    first_examined = list(examined)
    examined.clear()
    second = index.reuse_plan("cpu", "reuse_prefix", 1, legal)

    assert first is not None
    assert first.logical_content_ids == ("selected",)
    assert second == first
    assert first_examined == ["illegal", "selected"]
    assert examined == first_examined
    assert queue_state() == state_before
    assert (
        index._event_sequence,
        index._residency_epoch_sequence,
        {
            logical_content_id: (
                group.version,
                group.lru_event,
                group.residency_epoch,
            )
            for logical_content_id, group in index._groups["cpu"].items()
        },
    ) == clocks_before

    examined.clear()
    exact = index.reuse_plan("cpu", "reuse_prefix", 2, legal)
    assert exact is not None
    assert exact.logical_content_ids == ("oversize",)
    assert examined == ["oversize"]

    examined.clear()
    assert index.reuse_plan("cpu", "reuse_prefix", 4, legal) is None
    assert examined == ["oversize", "illegal", "selected"]
    assert queue_state() == state_before

    examined.clear()
    assert index.reuse_plan("cpu", "reuse_prefix", 0, legal).candidates == ()
    assert index.reuse_plan("cpu", "reuse_prefix", -1, legal) is None
    assert examined == []


def test_resident_index_snapshot_legal_is_complete_filtered_repeatable_and_read_only():
    index = ResidentCandidateIndex()
    index.publish_member(
        "cpu", "first", 0, "first-key", 1, ResidentValue(token_start=1)
    )
    index.publish_member("cpu", "incomplete", 0, "incomplete-key-0", 2, ResidentValue())
    index.publish_member(
        "cpu", "multi", 0, "multi-key-0", 2, ResidentValue(token_start=2)
    )
    index.publish_member(
        "cpu", "multi", 1, "multi-key-1", 2, ResidentValue(token_start=3)
    )
    index.publish_member(
        "cpu", "filtered", 0, "filtered-key", 1, ResidentValue(token_start=4)
    )
    index.publish_member(
        "cpu", "stale", 0, "stale-key", 1, ResidentValue(token_start=5)
    )
    # Leave a complete group behind an old queue version.  The public update
    # operations keep this invariant themselves; this models an entry that
    # a read-side snapshot must reject if one ever reaches the queue.
    index._groups["cpu"]["stale"].version -= 1

    def mutable_state():
        return {
            "summary": index.state_summary(),
            "event_sequence": index._event_sequence,
            "residency_epoch_sequence": index._residency_epoch_sequence,
            "groups": {
                tier: {
                    logical_content_id: (
                        group.expected_group_count,
                        dict(group.physical_keys),
                        dict(group.values),
                        group.lru_event,
                        group.version,
                        group.residency_epoch,
                    )
                    for logical_content_id, group in groups.items()
                }
                for tier, groups in index._groups.items()
            },
            "queues": {
                queue_name: {
                    tier: (tuple(queue._heap), dict(queue._positions))
                    for tier, queue in queues.items()
                }
                for queue_name, queues in (("value", index._value_heaps),)
            },
        }

    plans_before = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
    )
    state_before = mutable_state()
    examined = []

    def legal(candidate):
        examined.append(candidate.logical_content_id)
        return candidate.logical_content_id != "filtered"

    first = index.snapshot_legal("CPU", legal)
    first_examined = list(examined)
    state_after_first = mutable_state()
    examined.clear()
    second = index.snapshot_legal("cpu", legal)

    assert tuple(candidate.logical_content_id for candidate in first) == (
        "multi",
        "first",
    )
    assert first[0].physical_keys == ("multi-key-0", "multi-key-1")
    assert first[1].physical_keys == ("first-key",)
    assert first_examined == ["filtered", "multi", "first"]
    assert second == first
    assert examined == first_examined
    assert state_after_first == state_before
    assert mutable_state() == state_before

    all_candidates = index.snapshot_legal("cpu", lambda _candidate: True)
    assert tuple(candidate.logical_content_id for candidate in all_candidates) == (
        "filtered",
        "multi",
        "first",
    )
    assert index.snapshot_legal("unknown", lambda _candidate: True) == ()
    assert mutable_state() == state_before

    plans_after = index.reuse_plan(
        "cpu", "reuse_prefix", 1, lambda _candidate: True
    )
    assert plans_after == plans_before


def test_resident_index_has_no_live_lru_plan():
    index = ResidentCandidateIndex()
    with pytest.raises(ValueError, match="unknown resident reuse expert"):
        index.reuse_plan("cpu", "lru", 1, lambda _candidate: True)
