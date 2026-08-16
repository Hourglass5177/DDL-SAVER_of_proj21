"""Request-level victim selection without scheduler side effects."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class RequestPreemptionCandidate:
    request_id: str
    position: int
    priority: int
    arrival_time: float
    computed_tokens: int
    releasable_blocks: int


class RequestPreemptionPolicy(Protocol):
    name: str

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> str | None: ...


@dataclass(frozen=True)
class _Selection:
    candidates: tuple[RequestPreemptionCandidate, ...]
    selected_request_id: str | None
    scheduling_policy: str
    shortfall_blocks: int


def _priority_cohort(
    candidates: Sequence[RequestPreemptionCandidate],
    scheduling_policy: str,
) -> tuple[RequestPreemptionCandidate, ...]:
    if scheduling_policy.lower() != "priority" or not candidates:
        return tuple(candidates)
    native_priority = max(candidate.priority for candidate in candidates)
    return tuple(
        candidate
        for candidate in candidates
        if candidate.priority == native_priority
    )


def _native_order_key(
    candidate: RequestPreemptionCandidate,
    scheduling_policy: str,
) -> tuple[float | int, ...]:
    if scheduling_policy.lower() == "priority":
        return (-candidate.arrival_time, candidate.position)
    return (-candidate.position,)


class NativeRequestPreemptionPolicy:
    name = "native"

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> str | None:
        del requester_id, shortfall_blocks
        if not candidates:
            return None
        cohort = _priority_cohort(candidates, scheduling_policy)
        return min(
            cohort,
            key=lambda candidate: _native_order_key(
                candidate, scheduling_policy
            ),
        ).request_id


class SQLRequestPreemptionPolicy:
    """Prefer the least completed work using current physical relief only."""

    name = "sql"

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> str | None:
        eligible = tuple(
            candidate
            for candidate in _priority_cohort(candidates, scheduling_policy)
            if candidate.releasable_blocks > 0
        )
        alternatives = tuple(
            candidate
            for candidate in eligible
            if candidate.request_id != requester_id
        )
        if alternatives:
            eligible = alternatives
        if not eligible:
            return None

        covering = tuple(
            candidate
            for candidate in eligible
            if candidate.releasable_blocks >= shortfall_blocks
        )
        if covering:
            return min(
                covering,
                key=lambda candidate: (
                    candidate.computed_tokens,
                    candidate.releasable_blocks - shortfall_blocks,
                    *_native_order_key(candidate, scheduling_policy),
                ),
            ).request_id
        return min(
            eligible,
            key=lambda candidate: (
                -candidate.releasable_blocks,
                candidate.computed_tokens,
                *_native_order_key(candidate, scheduling_policy),
            ),
        ).request_id


class InstrumentedRequestPreemptionHook:
    """Record one compact event only after the scheduler applies a victim."""

    def __init__(self, policy: RequestPreemptionPolicy, metrics: Any) -> None:
        self.policy = policy
        self.metrics = metrics

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> tuple[_Selection, str | None]:
        snapshot = tuple(candidates)
        selected_request_id = self.policy.select_victim(
            snapshot,
            requester_id,
            scheduling_policy,
            shortfall_blocks,
        )
        return (
            _Selection(
                candidates=snapshot,
                selected_request_id=selected_request_id,
                scheduling_policy=scheduling_policy,
                shortfall_blocks=shortfall_blocks,
            ),
            selected_request_id,
        )

    def close_selection(
        self,
        token: object,
        applied_request_id: str,
    ) -> None:
        selection: _Selection = token  # type: ignore[assignment]
        selected = next(
            (
                candidate
                for candidate in selection.candidates
                if candidate.request_id == selection.selected_request_id
            ),
            None,
        )
        applied = next(
            candidate
            for candidate in selection.candidates
            if candidate.request_id == applied_request_id
        )
        shortfall = selection.shortfall_blocks
        selected_victims_needed = (
            (shortfall + selected.releasable_blocks - 1)
            // selected.releasable_blocks
            if selected is not None and selected.releasable_blocks > 0
            else 0
        )
        self.metrics.record(
            "request_preemption_applied",
            success=True,
            policy=self.policy.name,
            scheduling_policy=selection.scheduling_policy,
            candidate_count=len(selection.candidates),
            shortfall_blocks=shortfall,
            selected_computed_tokens=(
                selected.computed_tokens if selected is not None else 0
            ),
            selected_releasable_blocks=(
                selected.releasable_blocks if selected is not None else 0
            ),
            selected_victims_needed=selected_victims_needed,
            selected_relief_excess_blocks=(
                selected_victims_needed * selected.releasable_blocks
                - shortfall
                if selected is not None and selected_victims_needed > 0
                else 0
            ),
            applied_releasable_blocks=applied.releasable_blocks,
            fallback=selection.selected_request_id != applied_request_id,
        )


def create_request_preemption_policy(name: str) -> RequestPreemptionPolicy:
    normalized = str(name).strip().lower()
    if normalized == "native":
        return NativeRequestPreemptionPolicy()
    if normalized == "sql":
        return SQLRequestPreemptionPolicy()
    raise ValueError("request_preemption_policy must be native or sql")


__all__ = [
    "InstrumentedRequestPreemptionHook",
    "NativeRequestPreemptionPolicy",
    "RequestPreemptionCandidate",
    "RequestPreemptionPolicy",
    "SQLRequestPreemptionPolicy",
    "create_request_preemption_policy",
]
