"""Focused tests for request-level victim-set preemption planning."""

from __future__ import annotations

from types import SimpleNamespace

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
    releasable_blocks: int = 1,
    num_preemptions: int = 0,
) -> RequestPreemptionCandidate:
    return RequestPreemptionCandidate(
        request_id=request_id,
        position=position,
        priority=priority,
        arrival_time=float(position if arrival_time is None else arrival_time),
        computed_tokens=computed_tokens,
        releasable_blocks=releasable_blocks,
        num_preemptions=num_preemptions,
    )


def _policy():
    return create_request_preemption_policy("preemption")


def _select(
    candidates: tuple[RequestPreemptionCandidate, ...],
    requester_id: str,
    *,
    scheduling_policy: str = "fcfs",
    shortfall_blocks: int = 1,
) -> str | None:
    return _policy().select_victim(
        candidates,
        requester_id,
        scheduling_policy,
        shortfall_blocks,
    )


def test_native_policy_preserves_fcfs_tail_selection() -> None:
    candidates = (_candidate("first", 0), _candidate("tail", 1))
    assert create_request_preemption_policy("native").select_victim(
        candidates, "first", "fcfs", 1
    ) == "tail"


def test_preemption_preserves_priority_cohort_and_excludes_requester() -> None:
    candidates = (
        _candidate("high-cheap", 0, priority=0, computed_tokens=1),
        _candidate("requester", 1, priority=5, computed_tokens=2),
        _candidate("alternative", 2, priority=5, computed_tokens=100),
    )
    assert _select(
        candidates,
        "requester",
        scheduling_policy="priority",
    ) == "alternative"


def test_preemption_keeps_requester_when_only_native_priority_victim() -> None:
    candidates = (
        _candidate("high", 0, priority=0, computed_tokens=1),
        _candidate("requester", 1, priority=5, computed_tokens=100),
    )
    assert _select(
        candidates,
        "requester",
        scheduling_policy="priority",
    ) == "requester"


def test_preemption_prefers_cheapest_single_covering_victim() -> None:
    candidates = (
        _candidate("requester", 0, computed_tokens=1_000, releasable_blocks=20),
        _candidate("expensive", 1, computed_tokens=30, releasable_blocks=8),
        _candidate("cheaper", 2, computed_tokens=11, releasable_blocks=8),
    )
    assert _select(candidates, "requester", shortfall_blocks=8) == "cheaper"


def test_preemption_plans_global_cover_instead_of_greedy_single_victim() -> None:
    candidates = (
        _candidate("requester", 0, computed_tokens=1_000, releasable_blocks=20),
        _candidate("single", 1, computed_tokens=30, releasable_blocks=8),
        _candidate("part-a", 2, computed_tokens=6, releasable_blocks=4),
        _candidate("part-b", 3, computed_tokens=7, releasable_blocks=4),
    )
    assert _policy().plan_victims(
        candidates, "requester", "fcfs", 8
    ) == ("part-a", "part-b")


def test_preemption_plans_lowest_total_cost_multi_victim_cover() -> None:
    candidates = (
        _candidate("requester", 0, computed_tokens=1_000, releasable_blocks=20),
        _candidate("large", 1, computed_tokens=20, releasable_blocks=5),
        _candidate("cheap-a", 2, computed_tokens=5, releasable_blocks=4),
        _candidate("cheap-b", 3, computed_tokens=5, releasable_blocks=4),
    )
    assert _policy().plan_victims(
        candidates, "requester", "fcfs", 8
    ) == ("cheap-b", "cheap-a")


def test_preemption_protects_repeatedly_preempted_requests() -> None:
    candidates = (
        _candidate("requester", 0, releasable_blocks=20),
        _candidate(
            "repeated", 1, computed_tokens=1, releasable_blocks=8,
            num_preemptions=2,
        ),
        _candidate(
            "fresh", 2, computed_tokens=20, releasable_blocks=8,
            num_preemptions=0,
        ),
    )
    assert _select(candidates, "requester", shortfall_blocks=8) == "fresh"


def test_preemption_returns_maximum_relief_when_cohort_cannot_cover() -> None:
    candidates = (
        _candidate("requester", 0, releasable_blocks=20),
        _candidate("small", 1, computed_tokens=1, releasable_blocks=3),
        _candidate("large", 2, computed_tokens=100, releasable_blocks=4),
    )
    assert _policy().plan_victims(
        candidates, "requester", "fcfs", 8
    ) == ("large", "small")


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def test_instrumentation_records_applied_multi_victim_plan() -> None:
    metrics = _Metrics()
    hook = InstrumentedRequestPreemptionHook(_policy(), metrics)
    candidates = (
        _candidate("requester", 0, computed_tokens=100, releasable_blocks=10),
        _candidate("victim-a", 1, computed_tokens=5, releasable_blocks=2),
        _candidate("victim-b", 2, computed_tokens=7, releasable_blocks=2),
    )

    token, selected = hook.select_victim(
        candidates,
        "requester",
        "fcfs",
        shortfall_blocks=4,
    )
    assert selected == "victim-a"
    assert metrics.events == []

    hook.close_selection(token, "victim-a")
    event, fields = metrics.events[0]
    assert event == "request_preemption_applied"
    assert fields["policy"] == "preemption"
    assert fields["shortfall_blocks"] == 4
    assert fields["planned_victim_count"] == 2
    assert fields["planned_computed_tokens"] == 12
    assert fields["planned_releasable_blocks"] == 4
    assert fields["planned_covers_shortfall"] is True
    assert fields["applied_releasable_blocks"] == 2
    assert fields["fallback"] is False
    assert "candidates" not in fields
    assert "selected_request_id" not in fields


def test_instrumentation_turns_policy_exception_into_native_fallback() -> None:
    class _Broken:
        name = "preemption"

        def select_victim(self, *_args):
            raise RuntimeError("broken")

    metrics = _Metrics()
    hook = InstrumentedRequestPreemptionHook(_Broken(), metrics)
    candidates = (_candidate("native-tail", 0),)
    token, selected = hook.select_victim(
        candidates, "requester", "fcfs", shortfall_blocks=1
    )
    assert selected is None
    hook.close_selection(token, "native-tail")
    assert metrics.events[0][1]["fallback"] is True
    assert metrics.events[0][1]["policy_exception"] is True


def test_connector_and_manager_expose_same_request_preemption_hook() -> None:
    pytest.importorskip("vllm")
    from src.integration.vllm.offloading.connector import (
        SAVEROffloadingConnector,
    )
    from src.integration.vllm.offloading.manager import (
        SAVERTieringOffloadingManager,
    )

    marker = object()
    manager = SAVERTieringOffloadingManager.__new__(
        SAVERTieringOffloadingManager
    )
    manager._request_preemption_hook = marker
    connector = SAVEROffloadingConnector.__new__(SAVEROffloadingConnector)
    connector.connector_scheduler = SimpleNamespace(manager=manager)

    assert manager.get_request_preemption_hook() is marker
    assert connector.get_request_preemption_hook() is marker


def test_request_preemption_policy_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="native or preemption"):
        create_request_preemption_policy("unknown")
