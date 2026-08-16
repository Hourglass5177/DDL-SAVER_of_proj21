"""Request-level victim-set planning without scheduler side effects."""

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
    num_preemptions: int = 0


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
    planned_request_ids: tuple[str, ...]
    selected_request_id: str | None
    scheduling_policy: str
    shortfall_blocks: int
    policy_error: str | None = None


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


@dataclass(frozen=True)
class _CoverState:
    computed_tokens: int
    releasable_blocks: int
    victims: tuple[RequestPreemptionCandidate, ...]


def _cover_state_key(state: _CoverState) -> tuple[object, ...]:
    return (
        state.computed_tokens,
        len(state.victims),
        state.releasable_blocks,
        tuple(-candidate.position for candidate in state.victims),
    )


def _minimum_recompute_cover(
    candidates: Sequence[RequestPreemptionCandidate],
    shortfall_blocks: int,
) -> tuple[RequestPreemptionCandidate, ...]:
    """Find the minimum-token victim set covering the physical shortfall."""

    target = max(1, shortfall_blocks)
    states: dict[int, _CoverState] = {0: _CoverState(0, 0, ())}
    for candidate in candidates:
        relief = max(0, candidate.releasable_blocks)
        if relief == 0:
            continue
        additions: dict[int, _CoverState] = {}
        for covered, state in tuple(states.items()):
            new_state = _CoverState(
                computed_tokens=(
                    state.computed_tokens + max(0, candidate.computed_tokens)
                ),
                releasable_blocks=state.releasable_blocks + relief,
                victims=(*state.victims, candidate),
            )
            new_covered = min(target, covered + relief)
            current = additions.get(new_covered, states.get(new_covered))
            if current is None or _cover_state_key(new_state) < _cover_state_key(
                current
            ):
                additions[new_covered] = new_state
        for covered, state in additions.items():
            current = states.get(covered)
            if current is None or _cover_state_key(state) < _cover_state_key(
                current
            ):
                states[covered] = state

    selected = states.get(target)
    if selected is None:
        selected = states[max(states)]
    return tuple(
        sorted(
            selected.victims,
            key=lambda candidate: (
                -candidate.releasable_blocks,
                candidate.computed_tokens,
                -candidate.position,
            ),
        )
    )


class PreemptionRequestPreemptionPolicy:
    """Plan the lowest-recomputation victim set for the exact shortfall."""

    name = "preemption"

    def plan_victims(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> tuple[str, ...]:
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
            return ()

        min_preemptions = min(
            candidate.num_preemptions for candidate in eligible
        )
        least_preempted = tuple(
            candidate
            for candidate in eligible
            if candidate.num_preemptions == min_preemptions
        )
        if least_preempted:
            eligible = least_preempted

        plan = _minimum_recompute_cover(eligible, shortfall_blocks)
        return tuple(candidate.request_id for candidate in plan)

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> str | None:
        plan = self.plan_victims(
            candidates,
            requester_id,
            scheduling_policy,
            shortfall_blocks,
        )
        return plan[0] if plan else None


class InstrumentedRequestPreemptionHook:
    """Record compact victim-plan telemetry after Scheduler application."""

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
        policy_error = None
        try:
            plan_victims = getattr(self.policy, "plan_victims", None)
            if callable(plan_victims):
                planned_request_ids = tuple(
                    plan_victims(
                        snapshot,
                        requester_id,
                        scheduling_policy,
                        shortfall_blocks,
                    )
                )
                selected_request_id = (
                    planned_request_ids[0] if planned_request_ids else None
                )
            else:
                selected_request_id = self.policy.select_victim(
                    snapshot,
                    requester_id,
                    scheduling_policy,
                    shortfall_blocks,
                )
                planned_request_ids = (
                    (selected_request_id,)
                    if selected_request_id is not None
                    else ()
                )
        except Exception as exc:
            planned_request_ids = ()
            selected_request_id = None
            policy_error = f"{type(exc).__name__}: {exc}"
        selection = _Selection(
            candidates=snapshot,
            planned_request_ids=planned_request_ids,
            selected_request_id=selected_request_id,
            scheduling_policy=scheduling_policy,
            shortfall_blocks=max(1, shortfall_blocks),
            policy_error=policy_error,
        )
        return selection, selected_request_id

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
            (
                candidate
                for candidate in selection.candidates
                if candidate.request_id == applied_request_id
            ),
            None,
        )
        planned = tuple(
            candidate
            for request_id in selection.planned_request_ids
            for candidate in selection.candidates
            if candidate.request_id == request_id
        )
        shortfall = selection.shortfall_blocks
        planned_relief = sum(
            candidate.releasable_blocks for candidate in planned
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
            selected_num_preemptions=(
                selected.num_preemptions if selected is not None else 0
            ),
            selected_relief_excess_blocks=(
                max(0, selected.releasable_blocks - shortfall)
                if selected is not None
                else 0
            ),
            planned_victim_count=len(planned),
            planned_computed_tokens=sum(
                candidate.computed_tokens for candidate in planned
            ),
            planned_releasable_blocks=planned_relief,
            planned_relief_excess_blocks=max(0, planned_relief - shortfall),
            planned_covers_shortfall=planned_relief >= shortfall,
            applied_releasable_blocks=(
                applied.releasable_blocks if applied is not None else 0
            ),
            fallback=selection.selected_request_id != applied_request_id,
            policy_exception=selection.policy_error is not None,
        )


def create_request_preemption_policy(name: str) -> RequestPreemptionPolicy:
    normalized = str(name).strip().lower()
    if normalized == "native":
        return NativeRequestPreemptionPolicy()
    if normalized == "preemption":
        return PreemptionRequestPreemptionPolicy()
    raise ValueError(
        "request_preemption_policy must be native or preemption"
    )


__all__ = [
    "InstrumentedRequestPreemptionHook",
    "NativeRequestPreemptionPolicy",
    "PreemptionRequestPreemptionPolicy",
    "RequestPreemptionCandidate",
    "RequestPreemptionPolicy",
    "create_request_preemption_policy",
]
