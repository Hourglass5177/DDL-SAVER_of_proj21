"""Request-level victim selection and opt-in victim-set planning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    cpu_backed_prefix_blocks: int = 0
    cpu_backed_prefix_ratio: float = 0.0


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


class PreemptionRequestPreemptionPolicy:
    """Prefer the least completed work using current physical relief only."""

    name = "preemption"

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


@dataclass(frozen=True)
class _CoverState:
    computed_tokens: int
    releasable_blocks: int
    cpu_backed_prefix_blocks: int
    cpu_backed_prefix_ratio: float
    num_preemptions: int
    victims: tuple[RequestPreemptionCandidate, ...]


def _cover_state_key(
    state: _CoverState,
    scheduling_policy: str,
) -> tuple[object, ...]:
    return (
        -state.cpu_backed_prefix_blocks,
        -state.cpu_backed_prefix_ratio,
        state.num_preemptions,
        state.computed_tokens,
        state.releasable_blocks,
        len(state.victims),
        tuple(
            _native_order_key(candidate, scheduling_policy)
            for candidate in state.victims
        ),
    )


def _minimum_recompute_cover(
    candidates: Sequence[RequestPreemptionCandidate],
    shortfall_blocks: int,
    scheduling_policy: str,
) -> tuple[RequestPreemptionCandidate, ...]:
    """Find a physical-covering victim set with the requested tie-breaks."""

    target = max(1, shortfall_blocks)
    states: dict[int, _CoverState] = {
        0: _CoverState(0, 0, 0, 0.0, 0, ())
    }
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
                cpu_backed_prefix_blocks=(
                    state.cpu_backed_prefix_blocks
                    + max(0, candidate.cpu_backed_prefix_blocks)
                ),
                cpu_backed_prefix_ratio=(
                    state.cpu_backed_prefix_ratio
                    + max(0.0, candidate.cpu_backed_prefix_ratio)
                ),
                num_preemptions=(
                    state.num_preemptions + max(0, candidate.num_preemptions)
                ),
                victims=(*state.victims, candidate),
            )
            new_covered = min(target, covered + relief)
            current = additions.get(new_covered, states.get(new_covered))
            if current is None or _cover_state_key(
                new_state, scheduling_policy
            ) < _cover_state_key(current, scheduling_policy):
                additions[new_covered] = new_state
        for covered, state in additions.items():
            current = states.get(covered)
            if current is None or _cover_state_key(
                state, scheduling_policy
            ) < _cover_state_key(current, scheduling_policy):
                states[covered] = state

    selected = states.get(target)
    if selected is None:
        selected = states[max(states)]
    return tuple(
        sorted(
            selected.victims,
            key=lambda candidate: (
                -candidate.cpu_backed_prefix_blocks,
                -candidate.cpu_backed_prefix_ratio,
                candidate.num_preemptions,
                candidate.computed_tokens,
                max(0, candidate.releasable_blocks - shortfall_blocks),
                *_native_order_key(candidate, scheduling_policy),
            ),
        )
    )


class PreemptionSetRequestPreemptionPolicy:
    """Opt-in planning that prefers recoverable CPU-backed victim prefixes."""

    name = "preemption_set"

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

        plan = _minimum_recompute_cover(
            eligible,
            shortfall_blocks,
            scheduling_policy,
        )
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

    def __init__(
        self,
        policy: RequestPreemptionPolicy,
        metrics: Any,
        cpu_backed_prefix_provider: Callable[[str], tuple[int, int]] | None = None,
    ) -> None:
        self.policy = policy
        self.metrics = metrics
        self._cpu_backed_prefix_provider = cpu_backed_prefix_provider

    def set_cpu_backed_prefix_provider(
        self,
        provider: Callable[[str], tuple[int, int]] | None,
    ) -> None:
        self._cpu_backed_prefix_provider = provider

    def _snapshot_candidates(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
    ) -> tuple[RequestPreemptionCandidate, ...]:
        snapshot = tuple(candidates)
        if self.policy.name != "preemption_set":
            return snapshot
        provider = self._cpu_backed_prefix_provider
        if provider is None:
            return snapshot
        enriched: list[RequestPreemptionCandidate] = []
        for candidate in snapshot:
            ready_blocks, total_blocks = provider(candidate.request_id)
            ratio = (
                float(ready_blocks) / float(total_blocks)
                if total_blocks > 0
                else 0.0
            )
            enriched.append(
                RequestPreemptionCandidate(
                    request_id=candidate.request_id,
                    position=candidate.position,
                    priority=candidate.priority,
                    arrival_time=candidate.arrival_time,
                    computed_tokens=candidate.computed_tokens,
                    releasable_blocks=candidate.releasable_blocks,
                    num_preemptions=getattr(candidate, "num_preemptions", 0),
                    cpu_backed_prefix_blocks=max(0, int(ready_blocks)),
                    cpu_backed_prefix_ratio=ratio,
                )
            )
        return tuple(enriched)

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        shortfall_blocks: int,
    ) -> tuple[_Selection, str | None]:
        snapshot = self._snapshot_candidates(candidates)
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
        return (
            _Selection(
                candidates=snapshot,
                planned_request_ids=planned_request_ids,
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
        selected_victims_needed = (
            (shortfall + selected.releasable_blocks - 1)
            // selected.releasable_blocks
            if selected is not None and selected.releasable_blocks > 0
            else 0
        )
        planned_relief = sum(candidate.releasable_blocks for candidate in planned)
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
            selected_num_preemptions=(
                getattr(selected, "num_preemptions", 0)
                if selected is not None
                else 0
            ),
            selected_relief_excess_blocks=(
                selected_victims_needed * selected.releasable_blocks - shortfall
                if selected is not None and selected_victims_needed > 0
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
        )


def create_request_preemption_policy(name: str) -> RequestPreemptionPolicy:
    normalized = str(name).strip().lower()
    if normalized == "native":
        return NativeRequestPreemptionPolicy()
    if normalized == "preemption":
        return PreemptionRequestPreemptionPolicy()
    if normalized == "preemption_set":
        return PreemptionSetRequestPreemptionPolicy()
    raise ValueError(
        "request_preemption_policy must be native, preemption or preemption_set"
    )


__all__ = [
    "InstrumentedRequestPreemptionHook",
    "NativeRequestPreemptionPolicy",
    "PreemptionRequestPreemptionPolicy",
    "PreemptionSetRequestPreemptionPolicy",
    "RequestPreemptionCandidate",
    "RequestPreemptionPolicy",
    "create_request_preemption_policy",
]
