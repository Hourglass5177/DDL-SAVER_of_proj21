"""Unit tests for request-level victim selection without a vLLM runtime."""

from __future__ import annotations

import pytest

from src.integration.vllm.preemption import (
    InstrumentedRequestPreemptionHook,
    RequestPreemptionCandidate,
    create_request_preemption_policy,
)


def _candidate(
    request_id: str,
    position: int,
    *,
    priority: int = 0,
    arrival_time: float | None = None,
    computed_tokens: int = 0,
    allocated_blocks: int = 1,
    num_preemptions: int = 0,
    remaining_tokens: int = 0,
) -> RequestPreemptionCandidate:
    return RequestPreemptionCandidate(
        request_id=request_id,
        position=position,
        priority=priority,
        arrival_time=float(position if arrival_time is None else arrival_time),
        computed_tokens=computed_tokens,
        total_tokens=computed_tokens + 1,
        allocated_blocks=allocated_blocks,
        num_preemptions=num_preemptions,
        remaining_tokens=remaining_tokens,
    )


def _select(policy, candidates, requester_id, scheduling_policy):
    return policy.select_victim(
        candidates,
        requester_id,
        scheduling_policy,
        free_blocks=0,
        block_size=1,
    )


def test_native_policy_preserves_fcfs_tail_selection() -> None:
    policy = create_request_preemption_policy("native")
    candidates = (_candidate("first", 0), _candidate("last", 1))

    assert _select(policy, candidates, "first", "fcfs") == "last"


def test_native_policy_preserves_priority_selection() -> None:
    policy = create_request_preemption_policy("native")
    candidates = (
        _candidate("high", 0, priority=0),
        _candidate("low-old", 1, priority=2, arrival_time=1.0),
        _candidate("low-new", 2, priority=2, arrival_time=2.0),
    )

    assert _select(policy, candidates, "high", "priority") == "low-new"


def test_native_priority_keeps_first_candidate_on_an_exact_tie() -> None:
    policy = create_request_preemption_policy("native")
    candidates = (
        _candidate("first", 0, priority=2, arrival_time=1.0),
        _candidate("second", 1, priority=2, arrival_time=1.0),
    )

    assert _select(policy, candidates, "first", "priority") == "first"


def test_min_recompute_rejects_cheap_victim_that_cannot_cover_shortfall() -> None:
    policy = create_request_preemption_policy("min-recompute")
    candidates = (
        _candidate(
            "long",
            0,
            computed_tokens=1_000,
            allocated_blocks=10,
            remaining_tokens=4,
        ),
        _candidate("cheap", 1, computed_tokens=120, allocated_blocks=4),
        _candidate("small", 2, computed_tokens=80, allocated_blocks=1),
    )

    assert _select(policy, candidates, "long", "fcfs") == "cheap"


def test_min_recompute_selects_cheapest_victim_with_enough_projected_relief() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate(
            "requester",
            0,
            computed_tokens=2_000,
            allocated_blocks=100,
            remaining_tokens=80,
        ),
        _candidate("too-small", 1, computed_tokens=100, allocated_blocks=20),
        _candidate("enough-cheap", 2, computed_tokens=600, allocated_blocks=90),
        _candidate("enough-costly", 3, computed_tokens=900, allocated_blocks=100),
    )

    assert _select(policy, candidates, "requester", "fcfs") == "enough-cheap"


def test_min_recompute_plans_global_cover_instead_of_greedy_first_victim() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate(
            "requester",
            0,
            computed_tokens=2_000,
            allocated_blocks=1,
            remaining_tokens=100,
        ),
        _candidate("ratio-cheap", 1, computed_tokens=100, allocated_blocks=40),
        _candidate("remainder", 2, computed_tokens=300, allocated_blocks=60),
        _candidate("global-best", 3, computed_tokens=350, allocated_blocks=100),
    )

    assert policy.plan_victims(
        candidates,
        "requester",
        "fcfs",
        free_blocks=0,
        block_size=1,
    ) == ("global-best",)
    assert _select(policy, candidates, "requester", "fcfs") == "global-best"


def test_min_recompute_plans_lowest_total_cost_multi_victim_cover() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate(
            "requester",
            0,
            computed_tokens=2_000,
            allocated_blocks=1,
            remaining_tokens=100,
        ),
        _candidate("small", 1, computed_tokens=100, allocated_blocks=40),
        _candidate("medium", 2, computed_tokens=180, allocated_blocks=60),
        _candidate("costly", 3, computed_tokens=500, allocated_blocks=90),
    )

    assert policy.plan_victims(
        candidates,
        "requester",
        "fcfs",
        free_blocks=0,
        block_size=1,
    ) == ("medium", "small")


def test_min_recompute_protects_repeatedly_preempted_requests() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate(
            "already-preempted",
            0,
            computed_tokens=1,
            num_preemptions=1,
        ),
        _candidate("fresh", 1, computed_tokens=20),
        _candidate("requester", 2, computed_tokens=100),
    )

    assert (
        _select(policy, candidates, "requester", "fcfs")
        == "fresh"
    )


def test_min_recompute_does_not_preempt_requester_while_alternative_exists() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate("requester", 0, computed_tokens=1),
        _candidate("alternative", 1, computed_tokens=100),
    )

    assert (
        _select(policy, candidates, "requester", "fcfs")
        == "alternative"
    )


def test_min_recompute_respects_priority_boundary() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate("high-cheap", 0, priority=0, computed_tokens=1),
        _candidate("low-costly", 1, priority=5, computed_tokens=500),
    )

    assert (
        _select(policy, candidates, "high-cheap", "priority")
        == "low-costly"
    )


def test_min_recompute_does_not_cross_priority_to_protect_requester() -> None:
    policy = create_request_preemption_policy("min_recompute")
    candidates = (
        _candidate("high", 0, priority=0, computed_tokens=1),
        _candidate("low-requester", 1, priority=5, computed_tokens=500),
    )

    assert (
        _select(policy, candidates, "low-requester", "priority")
        == "low-requester"
    )


def test_request_preemption_policy_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="native or min_recompute"):
        create_request_preemption_policy("unknown")


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def test_instrumented_hook_records_candidate_and_applied_victim() -> None:
    metrics = _Metrics()
    hook = InstrumentedRequestPreemptionHook(
        create_request_preemption_policy("min_recompute"),
        metrics,
    )
    candidates = (
        _candidate("requester", 0, computed_tokens=100, allocated_blocks=4),
        _candidate("victim", 1, computed_tokens=20, allocated_blocks=2),
    )

    token, selected = hook.select_victim(
        candidates, "requester", "fcfs", free_blocks=0, block_size=1
    )
    assert selected == "victim"
    hook.close_selection(token, "victim", None)

    event, fields = metrics.events[0]
    assert event == "request_preemption_decision"
    assert fields["policy"] == "min_recompute"
    assert fields["reason"] == "min_projected_recompute_set"
    assert fields["selected_request_id"] == "victim"
    assert fields["applied_request_id"] == "victim"
    assert fields["applied_computed_tokens"] == 20
    assert fields["applied_allocated_blocks"] == 2
    assert fields["applied_tokens_per_block"] == 10.0
    assert fields["applied_num_preemptions"] == 0
    assert fields["projected_shortfall_blocks"] == 1
    assert fields["applied_projected_relief_blocks"] == 2
    assert fields["planned_request_ids"] == ("victim",)
    assert fields["planned_victim_count"] == 1
    assert fields["planned_computed_tokens"] == 20
    assert fields["planned_projected_relief_blocks"] == 2
    assert fields["planned_covers_shortfall"] is True
    assert fields["fallback"] is False
    assert len(fields["candidates"]) == 2


def test_instrumented_hook_records_policy_exception_fallback() -> None:
    class BrokenPolicy:
        name = "broken"

        def select_victim(
            self,
            candidates,
            requester_id,
            scheduling_policy,
            free_blocks,
            block_size,
        ):
            del candidates, requester_id, scheduling_policy, free_blocks, block_size
            raise RuntimeError("selection failed")

    metrics = _Metrics()
    hook = InstrumentedRequestPreemptionHook(BrokenPolicy(), metrics)
    candidates = (_candidate("native-tail", 0),)

    token, selected = hook.select_victim(
        candidates, "native-tail", "fcfs", free_blocks=0, block_size=1
    )
    assert selected is None
    hook.close_selection(token, "native-tail", "empty_selection")

    _event, fields = metrics.events[0]
    assert fields["fallback"] is True
    assert fields["fallback_reason"] == "policy_exception"
    assert fields["applied_request_id"] == "native-tail"
    assert fields["policy_error"] == "RuntimeError: selection failed"
