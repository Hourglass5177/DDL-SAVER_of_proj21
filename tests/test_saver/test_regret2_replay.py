from __future__ import annotations

import random
from itertools import combinations

import pytest

from src.saver.engine.expected_recovery import (
    CandidateSnapshot,
    ExpectedRecoveryPlanner,
)
from src.saver.engine.regret2 import Regret2Engine, Regret2Plan
from src.saver.engine.resident_index import (
    ResidentCandidateIndex,
    ResidentRecoveryMetadata,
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

    assert engine.observe_recall("request-2", b"b", source="recompute") == 1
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

    plans = index.plans("cpu", 1, lambda _candidate: True)
    assert plans is not None
    lru, reuse_prefix = plans
    assert lru.logical_content_ids == ("content-000",)
    assert reuse_prefix.logical_content_ids == ("content-095",)
    assert index.state_summary()["tiers"]["cpu"] == {
        "member_groups": 96,
        "complete_groups": 96,
        "lru_queue_entries": 96,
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
        return {
            expert: (list(queue._heap), dict(queue._positions))
            for expert, queue in (
                ("lru", index._lru_heaps["cpu"]),
                ("reuse_prefix", index._value_heaps["cpu"]),
            )
        }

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

    first = index.plan("cpu", "lru", 1, legal)
    first_examined = list(examined)
    examined.clear()
    second = index.plan("cpu", "lru", 1, legal)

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
    exact = index.plan("cpu", "lru", 2, legal)
    assert exact is not None
    assert exact.logical_content_ids == ("oversize",)
    assert examined == ["oversize"]

    examined.clear()
    assert index.plan("cpu", "lru", 4, legal) is None
    assert examined == ["oversize", "illegal", "selected"]
    assert queue_state() == state_before

    examined.clear()
    assert index.plan("cpu", "lru", 0, legal).candidates == ()
    assert index.plan("cpu", "lru", -1, legal) is None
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
                for queue_name, queues in (
                    ("lru", index._lru_heaps),
                    ("value", index._value_heaps),
                )
            },
        }

    plans_before = index.plans("cpu", 1, lambda _candidate: True)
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
        "first",
        "multi",
    )
    assert first[0].physical_keys == ("first-key",)
    assert first[1].physical_keys == ("multi-key-0", "multi-key-1")
    assert first_examined == ["first", "multi", "filtered"]
    assert second == first
    assert examined == first_examined
    assert state_after_first == state_before
    assert mutable_state() == state_before

    all_candidates = index.snapshot_legal("cpu", lambda _candidate: True)
    assert tuple(candidate.logical_content_id for candidate in all_candidates) == (
        "first",
        "multi",
        "filtered",
    )
    assert index.snapshot_legal("unknown", lambda _candidate: True) == ()
    assert mutable_state() == state_before

    plans_after = index.plans("cpu", 1, lambda _candidate: True)
    assert plans_after == plans_before


@pytest.mark.parametrize(
    ("publish_order", "reuse_counts", "expected_experts"),
    (
        (("wide", "narrow"), {"wide": 10, "narrow": 0}, ("lru",)),
        (
            ("narrow", "wide"),
            {"wide": 0, "narrow": 10},
            ("reuse_prefix",),
        ),
        (("narrow", "wide"), {"wide": 10, "narrow": 0}, ()),
        (
            ("wide", "narrow"),
            {"wide": 0, "narrow": 10},
            ("lru", "reuse_prefix"),
        ),
    ),
)
def test_resident_index_returns_each_complete_legal_baseline_plan(
    publish_order,
    reuse_counts,
    expected_experts,
):
    index = ResidentCandidateIndex()
    for content_id in publish_order:
        group_count = 2 if content_id == "wide" else 1
        for group_index in range(group_count):
            index.publish_member(
                "cpu",
                content_id,
                group_index,
                f"{content_id}-{group_index}",
                group_count,
                ResidentValue(reuse_count=reuse_counts[content_id]),
            )

    plans = index.plans("cpu", 2, lambda _candidate: True)

    assert tuple(plan.expert for plan in plans) == expected_experts
    for plan in plans:
        assert plan.logical_content_ids == ("wide",)
        assert plan.physical_keys == ("wide-0", "wide-1")
        assert plan.release_units == 2


def _expected_recovery_snapshot(candidate, *, clean_serial=64):
    recovery = candidate.recovery
    assert recovery is not None
    return CandidateSnapshot(
        content_id=candidate.logical_content_id,
        release_units=candidate.release_units,
        reuse_count=recovery.reuse_count,
        clean_seen_count=recovery.clean_seen_count,
        clean_age=clean_serial - recovery.last_clean_serial,
        lru_event=candidate.lru_event,
        token_start=candidate.value.token_start,
        epoch=candidate.residency_epoch,
        fallback_source=recovery.fallback_source,
        fallback_cost=recovery.fallback_cost,
    )


def test_expected_recovery_hit_probability_precedes_fallback_cost():
    planner = ExpectedRecoveryPlanner()
    cold_expensive = CandidateSnapshot(
        "cold-expensive",
        1,
        clean_age=64,
        fallback_cost=1.0,
    )
    hot_cheap = CandidateSnapshot(
        "hot-cheap",
        1,
        clean_age=0,
        fallback_cost=0.01,
    )

    plan = planner.plan(
        "expected_recovery_cost", (hot_cheap, cold_expensive), 1
    )

    assert plan is not None
    assert planner.p(cold_expensive) < planner.p(hot_cheap)
    assert planner.erc(cold_expensive) > planner.erc(hot_cheap)
    assert plan.content_ids == ("cold-expensive",)


def test_expected_recovery_cost_breaks_exact_hit_probability_ties():
    planner = ExpectedRecoveryPlanner()
    expensive = CandidateSnapshot(
        "expensive",
        1,
        reuse_count=2,
        clean_seen_count=3,
        clean_age=17,
        fallback_cost=0.9,
    )
    cheap = CandidateSnapshot(
        "cheap",
        1,
        reuse_count=2,
        clean_seen_count=3,
        clean_age=17,
        fallback_cost=0.1,
    )

    plan = planner.plan("expected_recovery_cost", (expensive, cheap), 1)

    assert plan is not None
    assert planner.p(expensive) == planner.p(cheap)
    assert plan.content_ids == ("cheap",)


def test_expected_recovery_plan_minimizes_hit_probability_mass():
    planner = ExpectedRecoveryPlanner()
    candidates = tuple(
        CandidateSnapshot(
            content_id,
            2,
            clean_age=clean_age,
            fallback_cost=fallback_cost,
        )
        for content_id, clean_age, fallback_cost in (
            ("coldest-expensive", 64, 1.0),
            ("colder-expensive", 48, 0.9),
            ("warmer-cheap", 24, 0.01),
            ("hot-cheap", 8, 0.01),
        )
    )

    plan = planner.plan("expected_recovery_cost", candidates, 4)

    assert plan is not None
    assert plan.content_ids == ("coldest-expensive", "colder-expensive")
    selected_mass = sum(
        planner.p(candidate) * candidate.release_units
        for candidate in plan.candidates
    )
    alternative_masses = (
        sum(planner.p(candidate) * candidate.release_units for candidate in choice)
        for choice in combinations(candidates, len(plan.candidates))
    )
    assert all(selected_mass <= mass for mass in alternative_masses)


def test_resident_recovery_plan_matches_frozen_planner_without_group_scan():
    index = ResidentCandidateIndex(enable_expected_recovery=True)
    evidence = {
        "fresh-cheap": ResidentRecoveryMetadata(2, 3, 64, "cpu", 0.4),
        "stale-costly": ResidentRecoveryMetadata(2, 3, 32, "cpu", 0.5),
        "expensive": ResidentRecoveryMetadata(2, 3, 63, "cpu", 0.9),
        "cold": ResidentRecoveryMetadata(0, 1, 56, "recompute", 1.0),
    }
    for ordinal, (content_id, recovery) in enumerate(evidence.items()):
        index.publish_member(
            "cpu",
            content_id,
            0,
            f"key-{content_id}",
            1,
            ResidentValue(token_start=ordinal * 7),
        )
        index.update_recovery_metadata("cpu", content_id, recovery)
    index.touch("cpu", "later-lru")

    legal_ids = frozenset(evidence)
    candidates = index.snapshot_legal(
        "cpu", lambda candidate: candidate.logical_content_id in legal_ids
    )
    expected = ExpectedRecoveryPlanner().plan(
        "expected_recovery_cost",
        tuple(_expected_recovery_snapshot(item) for item in candidates),
        2,
    )
    assert expected is not None

    class _NoResidentTableIteration(dict):
        def __iter__(self):
            raise AssertionError("recovery planning scanned resident groups")

        def items(self):
            raise AssertionError("recovery planning scanned resident groups")

        def values(self):
            raise AssertionError("recovery planning scanned resident groups")

    index._groups["cpu"] = _NoResidentTableIteration(index._groups["cpu"])
    actual = index.recovery_plan(
        "cpu", 2, lambda candidate: candidate.logical_content_id in legal_ids
    )

    assert actual is not None
    assert actual.expert == "expected_recovery_cost"
    assert actual.logical_content_ids == expected.content_ids
    assert actual.logical_content_ids == ("cold", "stale-costly")


def test_resident_recovery_randomized_incremental_order_matches_planner():
    randomizer = random.Random(412)
    planner = ExpectedRecoveryPlanner()
    index = ResidentCandidateIndex(enable_expected_recovery=True)
    contents = [f"recovery-{ordinal:03d}" for ordinal in range(48)]

    for ordinal, content_id in enumerate(contents):
        index.publish_member(
            "ssd",
            content_id,
            0,
            f"key-{ordinal}",
            1,
            ResidentValue(token_start=randomizer.randrange(256)),
        )
        seen = randomizer.randrange(12)
        index.update_recovery_metadata(
            "ssd",
            content_id,
            ResidentRecoveryMetadata(
                reuse_count=randomizer.randrange(seen + 1),
                clean_seen_count=seen,
                last_clean_serial=randomizer.randrange(65),
                fallback_source="cpu_primary",
                fallback_cost=randomizer.randrange(11) / 10,
            ),
        )

    for _ in range(96):
        content_id = randomizer.choice(contents)
        if randomizer.randrange(3) == 0:
            index.touch("ssd", content_id)
        elif randomizer.randrange(2) == 0:
            index.refresh_member(
                "ssd",
                content_id,
                0,
                ResidentValue(token_start=randomizer.randrange(256)),
            )
        else:
            seen = randomizer.randrange(12)
            index.update_recovery_metadata(
                "ssd",
                content_id,
                ResidentRecoveryMetadata(
                    reuse_count=randomizer.randrange(seen + 1),
                    clean_seen_count=seen,
                    last_clean_serial=randomizer.randrange(65),
                    fallback_source="cpu_primary",
                    fallback_cost=randomizer.randrange(11) / 10,
                ),
            )

        legal_ids = frozenset(
            content for content in contents if randomizer.randrange(4)
        )
        required_units = randomizer.randrange(1, len(legal_ids) + 1)
        candidates = index.snapshot_legal(
            "ssd", lambda item, allowed=legal_ids: item.logical_content_id in allowed
        )
        expected = planner.plan(
            "expected_recovery_cost",
            tuple(_expected_recovery_snapshot(item) for item in candidates),
            required_units,
        )
        actual = index.recovery_plan(
            "ssd",
            required_units,
            lambda item, allowed=legal_ids: item.logical_content_id in allowed,
        )

        assert expected is not None
        assert actual is not None
        assert actual.logical_content_ids == expected.content_ids


def test_resident_recovery_is_opt_in_fail_closed_and_clock_isolated():
    default = ResidentCandidateIndex()
    default.publish_member(
        "cpu", "default", 0, "default-key", 1, ResidentValue()
    )
    default_plans = default.plans("cpu", 1, lambda _candidate: True)
    default_summary = default.state_summary()

    assert default_plans is not None
    assert tuple(plan.expert for plan in default_plans) == (
        "lru",
        "reuse_prefix",
    )
    assert default.recovery_plan("cpu", 1, lambda _candidate: True) is None
    assert "recovery_event_sequence" not in default_summary
    assert "recovery_queue_entries" not in default_summary["tiers"]["cpu"]
    with pytest.raises(RuntimeError, match="disabled"):
        default.update_recovery_metadata(
            "cpu", "default", ResidentRecoveryMetadata(fallback_cost=0.5)
        )
    with pytest.raises(ValueError, match="unknown resident expert"):
        default.plan("cpu", "not-an-expert", 1, lambda _candidate: True)
    assert default.plans("cpu", 1, lambda _candidate: True) == default_plans
    assert default.state_summary() == default_summary

    index = ResidentCandidateIndex(enable_expected_recovery=True)
    for content_id in ("known", "unknown"):
        index.publish_member(
            "cpu", content_id, 0, f"{content_id}-key", 1, ResidentValue()
        )
    lru_value_state = {
        name: (tuple(queue._heap), dict(queue._positions))
        for name, queue in (
            ("lru", index._lru_heaps["cpu"]),
            ("value", index._value_heaps["cpu"]),
        )
    }
    base_clocks = (
        index.event_sequence,
        index._residency_epoch_sequence,
        {
            content_id: (group.version, group.lru_event)
            for content_id, group in index._groups["cpu"].items()
        },
    )

    index.update_recovery_metadata(
        "cpu",
        "known",
        ResidentRecoveryMetadata(fallback_source="cpu", fallback_cost=0.2),
    )
    assert index.recovery_plan("cpu", 1, lambda _candidate: True) is None
    index.update_recovery_metadata(
        "cpu",
        "unknown",
        ResidentRecoveryMetadata(fallback_source="cpu", fallback_cost=0.8),
    )
    plan = index.recovery_plan("cpu", 1, lambda _candidate: True)

    assert plan is not None
    assert plan.logical_content_ids == ("known",)
    binary_plans = index.plans("cpu", 1, lambda _candidate: True)
    assert binary_plans is not None
    assert tuple(item.expert for item in binary_plans) == (
        "lru",
        "reuse_prefix",
    )
    assert index.recovery_event_sequence == 2
    assert {
        name: (tuple(queue._heap), dict(queue._positions))
        for name, queue in (
            ("lru", index._lru_heaps["cpu"]),
            ("value", index._value_heaps["cpu"]),
        )
    } == lru_value_state
    assert (
        index.event_sequence,
        index._residency_epoch_sequence,
        {
            content_id: (group.version, group.lru_event)
            for content_id, group in index._groups["cpu"].items()
        },
    ) == base_clocks
