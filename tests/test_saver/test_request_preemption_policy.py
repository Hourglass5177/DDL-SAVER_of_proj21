"""Focused tests for native, preemption, and opt-in victim-set selection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.integration.vllm.offloading.connector import SAVEROffloadingConnector
from src.integration.vllm.offloading.manager import SAVERTieringOffloadingManager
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
    cpu_backed_prefix_blocks: int = 0,
    cpu_backed_prefix_ratio: float = 0.0,
) -> RequestPreemptionCandidate:
    return RequestPreemptionCandidate(
        request_id=request_id,
        position=position,
        priority=priority,
        arrival_time=float(position if arrival_time is None else arrival_time),
        computed_tokens=computed_tokens,
        releasable_blocks=releasable_blocks,
        num_preemptions=num_preemptions,
        cpu_backed_prefix_blocks=cpu_backed_prefix_blocks,
        cpu_backed_prefix_ratio=cpu_backed_prefix_ratio,
    )


def _select(
    candidates: tuple[RequestPreemptionCandidate, ...],
    requester_id: str,
    *,
    scheduling_policy: str = "fcfs",
    shortfall_blocks: int = 1,
) -> str | None:
    return create_request_preemption_policy("preemption").select_victim(
        candidates,
        requester_id,
        scheduling_policy,
        shortfall_blocks,
    )


def _select_preemption_set(
    candidates: tuple[RequestPreemptionCandidate, ...],
    requester_id: str,
    *,
    scheduling_policy: str = "fcfs",
    shortfall_blocks: int = 1,
) -> str | None:
    return create_request_preemption_policy("preemption_set").select_victim(
        candidates,
        requester_id,
        scheduling_policy,
        shortfall_blocks,
    )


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


def test_preemption_keeps_requester_when_it_is_the_only_native_priority_victim() -> None:
    candidates = (
        _candidate("high", 0, priority=0, computed_tokens=1),
        _candidate("requester", 1, priority=5, computed_tokens=100),
    )

    assert _select(
        candidates,
        "requester",
        scheduling_policy="priority",
    ) == "requester"


def test_preemption_prefers_one_victim_that_covers_the_shortfall() -> None:
    candidates = (
        _candidate("requester", 0, computed_tokens=1_000, releasable_blocks=20),
        _candidate("cheapest", 1, computed_tokens=10, releasable_blocks=3),
        _candidate("one-victim", 2, computed_tokens=11, releasable_blocks=8),
    )

    assert _select(candidates, "requester", shortfall_blocks=8) == "one-victim"


@pytest.mark.parametrize(
    ("candidates", "expected"),
    (
        (
            (
                _candidate("requester", 0, computed_tokens=100),
                _candidate("three-victims", 1, computed_tokens=9, releasable_blocks=3),
                _candidate("two-victims", 2, computed_tokens=10, releasable_blocks=4),
            ),
            "two-victims",
        ),
        (
            (
                _candidate("requester", 0, computed_tokens=100),
                _candidate("excess-two", 1, computed_tokens=10, releasable_blocks=5),
                _candidate("exact", 2, computed_tokens=10, releasable_blocks=4),
            ),
            "excess-two",
        ),
        (
            (
                _candidate("requester", 0, computed_tokens=100),
                _candidate("native-first", 1, computed_tokens=10, releasable_blocks=4),
                _candidate("native-tail", 2, computed_tokens=10, releasable_blocks=4),
            ),
            "native-tail",
        ),
    ),
)
def test_preemption_uses_max_relief_then_computation_and_native_order(
    candidates: tuple[RequestPreemptionCandidate, ...],
    expected: str,
) -> None:
    assert _select(candidates, "requester", shortfall_blocks=8) == expected


def test_native_policy_keeps_the_current_native_order() -> None:
    candidates = (_candidate("head", 0), _candidate("tail", 1))
    assert create_request_preemption_policy("native").select_victim(
        candidates, "requester", "fcfs", 1
    ) == "tail"


def test_preemption_set_prioritizes_cpu_backed_prefix_over_recompute_cost() -> None:
    candidates = (
        _candidate("requester", 0, releasable_blocks=8),
        _candidate(
            "cpu-rich",
            1,
            computed_tokens=100,
            releasable_blocks=4,
            cpu_backed_prefix_blocks=12,
            cpu_backed_prefix_ratio=0.75,
        ),
        _candidate(
            "cpu-empty",
            2,
            computed_tokens=1,
            releasable_blocks=4,
        ),
    )
    assert _select_preemption_set(candidates, "requester", shortfall_blocks=4) == (
        "cpu-rich"
    )


def test_preemption_set_uses_backed_ratio_after_equal_ready_blocks() -> None:
    candidates = (
        _candidate("requester", 0, releasable_blocks=8),
        _candidate(
            "wide",
            1,
            computed_tokens=1,
            releasable_blocks=4,
            cpu_backed_prefix_blocks=8,
            cpu_backed_prefix_ratio=0.25,
        ),
        _candidate(
            "dense",
            2,
            computed_tokens=100,
            releasable_blocks=4,
            cpu_backed_prefix_blocks=8,
            cpu_backed_prefix_ratio=0.8,
        ),
    )
    assert _select_preemption_set(candidates, "requester", shortfall_blocks=4) == (
        "dense"
    )


def test_preemption_set_keeps_priority_cohort_and_prefers_a_covering_plan() -> None:
    candidates = (
        _candidate("requester", 0, priority=3, releasable_blocks=8),
        _candidate(
            "low-priority",
            1,
            priority=1,
            releasable_blocks=8,
            cpu_backed_prefix_blocks=20,
        ),
        _candidate(
            "part-a",
            2,
            priority=3,
            releasable_blocks=4,
            cpu_backed_prefix_blocks=4,
        ),
        _candidate(
            "part-b",
            3,
            priority=3,
            releasable_blocks=4,
            cpu_backed_prefix_blocks=3,
        ),
    )
    policy = create_request_preemption_policy("preemption_set")
    assert policy.plan_victims(
        candidates, "requester", "priority", 8
    ) == ("part-a", "part-b")


def test_hook_enriches_preemption_set_candidates_from_cpu_ready_provider() -> None:
    metrics = _Metrics()
    calls: list[str] = []

    def provider(request_id: str) -> tuple[int, int]:
        calls.append(request_id)
        return {"requester": (0, 8), "cpu": (8, 8), "ssd": (0, 8)}[
            request_id
        ]

    hook = InstrumentedRequestPreemptionHook(
        create_request_preemption_policy("preemption_set"),
        metrics,
        provider,
    )
    candidates = (
        _candidate("requester", 0, releasable_blocks=8),
        _candidate("ssd", 1, computed_tokens=1, releasable_blocks=4),
        _candidate("cpu", 2, computed_tokens=50, releasable_blocks=4),
    )
    token, selected = hook.select_victim(
        candidates, "requester", "fcfs", shortfall_blocks=4
    )
    assert selected == "cpu"
    assert calls == ["requester", "ssd", "cpu"]
    hook.close_selection(token, "cpu")
    assert metrics.events[0][1]["planned_covers_shortfall"] is True


class _Metrics:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append((event, fields))


def test_instrumentation_records_only_after_applied_without_candidate_details() -> None:
    metrics = _Metrics()
    hook = InstrumentedRequestPreemptionHook(
        create_request_preemption_policy("preemption"),
        metrics,
    )
    candidates = (
        _candidate("requester", 0, computed_tokens=100, releasable_blocks=2),
        _candidate("victim", 1, computed_tokens=20, releasable_blocks=4),
    )

    token, selected = hook.select_victim(
        candidates,
        "requester",
        "fcfs",
        shortfall_blocks=3,
    )
    assert selected == "victim"
    assert metrics.events == []

    hook.close_selection(token, "victim")

    event, fields = metrics.events[0]
    assert event == "request_preemption_applied"
    assert fields["policy"] == "preemption"
    assert fields["shortfall_blocks"] == 3
    assert fields["selected_releasable_blocks"] == 4
    assert fields["applied_releasable_blocks"] == 4
    assert fields["selected_relief_excess_blocks"] == 1
    assert "candidates" not in fields
    assert "selected_request_id" not in fields
    assert "applied_request_id" not in fields


def test_connector_and_manager_expose_the_same_request_preemption_hook() -> None:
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
    with pytest.raises(
        ValueError, match="native, preemption or preemption_set"
    ):
        create_request_preemption_policy("unknown")
