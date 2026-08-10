"""Request-level preemption policies for vLLM's KV-pressure path.

The policies in this module only plan victims.  vLLM remains responsible
for rolling back the current scheduling transaction, releasing KV blocks and
moving the request through its lifecycle.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class RequestPreemptionCandidate:
    """Read-only request facts exposed to a victim-selection policy."""

    request_id: str
    position: int
    priority: int
    arrival_time: float
    computed_tokens: int
    total_tokens: int
    allocated_blocks: int
    num_preemptions: int
    remaining_tokens: int = 0


class RequestPreemptionPolicy(Protocol):
    """Pure victim selector; implementations must not mutate scheduler state."""

    name: str

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        free_blocks: int,
        block_size: int,
    ) -> str | None: ...


@dataclass(frozen=True)
class _RequestPreemptionDecision:
    started_at: float
    candidates: tuple[RequestPreemptionCandidate, ...]
    requester_id: str
    scheduling_policy: str
    free_blocks: int
    block_size: int
    projected_shortfall_blocks: int
    planned_request_ids: tuple[str, ...]
    selected_request_id: str | None
    reason: str
    policy_error: str | None = None


class InstrumentedRequestPreemptionHook:
    """Add telemetry around a pure policy without owning preemption effects."""

    def __init__(self, policy: RequestPreemptionPolicy, metrics: Any) -> None:
        self.policy = policy
        self.metrics = metrics

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        free_blocks: int,
        block_size: int,
    ) -> tuple[_RequestPreemptionDecision, str | None]:
        started_at = time.perf_counter()
        candidate_snapshot = tuple(candidates)
        policy_error = None
        try:
            plan_victims = getattr(self.policy, "plan_victims", None)
            if callable(plan_victims):
                planned_request_ids = tuple(
                    plan_victims(
                        candidate_snapshot,
                        requester_id,
                        scheduling_policy,
                        free_blocks,
                        block_size,
                    )
                )
                selected_request_id = (
                    planned_request_ids[0] if planned_request_ids else None
                )
            else:
                selected_request_id = self.policy.select_victim(
                    candidate_snapshot,
                    requester_id,
                    scheduling_policy,
                    free_blocks,
                    block_size,
                )
                planned_request_ids = (
                    (selected_request_id,)
                    if selected_request_id is not None
                    else ()
                )
        except Exception as exc:  # The scheduler must retain its native fallback.
            selected_request_id = None
            planned_request_ids = ()
            policy_error = f"{type(exc).__name__}: {exc}"
        reason = (
            "native_lowest_priority"
            if self.policy.name == "native"
            and scheduling_policy.lower() == "priority"
            else (
                "native_fcfs_tail"
                if self.policy.name == "native"
                else "min_projected_recompute_set"
            )
        )
        projected_shortfall_blocks = _projected_shortfall_blocks(
            candidate_snapshot,
            free_blocks,
            block_size,
        )
        decision = _RequestPreemptionDecision(
            started_at=started_at,
            candidates=candidate_snapshot,
            requester_id=requester_id,
            scheduling_policy=scheduling_policy,
            free_blocks=max(0, free_blocks),
            block_size=max(1, block_size),
            projected_shortfall_blocks=projected_shortfall_blocks,
            planned_request_ids=planned_request_ids,
            selected_request_id=selected_request_id,
            reason=reason,
            policy_error=policy_error,
        )
        return decision, selected_request_id

    def close_selection(
        self,
        token: object,
        applied_request_id: str,
        fallback_reason: str | None,
    ) -> None:
        decision: _RequestPreemptionDecision = token  # type: ignore[assignment]
        if decision.policy_error is not None:
            fallback_reason = "policy_exception"
        selected = next(
            (
                candidate
                for candidate in decision.candidates
                if candidate.request_id == decision.selected_request_id
            ),
            None,
        )
        applied = next(
            (
                candidate
                for candidate in decision.candidates
                if candidate.request_id == applied_request_id
            ),
            None,
        )
        planned = tuple(
            candidate
            for request_id in decision.planned_request_ids
            for candidate in decision.candidates
            if candidate.request_id == request_id
        )
        self.metrics.record(
            "request_preemption_decision",
            success=True,
            latency_s=time.perf_counter() - decision.started_at,
            policy=self.policy.name,
            scheduling_policy=decision.scheduling_policy,
            request_id=decision.requester_id,
            candidate_count=len(decision.candidates),
            candidate_blocks=sum(
                candidate.allocated_blocks for candidate in decision.candidates
            ),
            candidates=[
                {
                    "request_id": candidate.request_id,
                    "position": candidate.position,
                    "priority": candidate.priority,
                    "arrival_time": candidate.arrival_time,
                    "computed_tokens": candidate.computed_tokens,
                    "total_tokens": candidate.total_tokens,
                    "allocated_blocks": candidate.allocated_blocks,
                    "num_preemptions": candidate.num_preemptions,
                    "remaining_tokens": candidate.remaining_tokens,
                    "projected_relief_blocks": _projected_relief_blocks(
                        candidate, decision.block_size
                    ),
                }
                for candidate in decision.candidates
            ],
            selected_request_id=decision.selected_request_id,
            selected_computed_tokens=(
                selected.computed_tokens if selected is not None else None
            ),
            selected_allocated_blocks=(
                selected.allocated_blocks if selected is not None else None
            ),
            selected_num_preemptions=(
                selected.num_preemptions if selected is not None else None
            ),
            selected_remaining_tokens=(
                selected.remaining_tokens if selected is not None else None
            ),
            selected_projected_relief_blocks=(
                _projected_relief_blocks(selected, decision.block_size)
                if selected is not None
                else None
            ),
            selected_tokens_per_block=(
                selected.computed_tokens / max(1, selected.allocated_blocks)
                if selected is not None
                else None
            ),
            planned_request_ids=decision.planned_request_ids,
            planned_victim_count=len(planned),
            planned_computed_tokens=sum(
                candidate.computed_tokens for candidate in planned
            ),
            planned_projected_relief_blocks=sum(
                _projected_relief_blocks(candidate, decision.block_size)
                for candidate in planned
            ),
            planned_covers_shortfall=(
                sum(
                    _projected_relief_blocks(candidate, decision.block_size)
                    for candidate in planned
                )
                >= decision.projected_shortfall_blocks
            ),
            applied_request_id=applied_request_id,
            applied_computed_tokens=(
                applied.computed_tokens if applied is not None else None
            ),
            applied_allocated_blocks=(
                applied.allocated_blocks if applied is not None else 0
            ),
            applied_num_preemptions=(
                applied.num_preemptions if applied is not None else None
            ),
            applied_remaining_tokens=(
                applied.remaining_tokens if applied is not None else None
            ),
            applied_projected_relief_blocks=(
                _projected_relief_blocks(applied, decision.block_size)
                if applied is not None
                else None
            ),
            applied_tokens_per_block=(
                applied.computed_tokens / max(1, applied.allocated_blocks)
                if applied is not None
                else None
            ),
            blocks=(applied.allocated_blocks if applied is not None else 0),
            fallback=fallback_reason is not None,
            fallback_reason=fallback_reason,
            reason=decision.reason,
            policy_error=decision.policy_error,
            free_blocks=decision.free_blocks,
            block_size=decision.block_size,
            projected_shortfall_blocks=decision.projected_shortfall_blocks,
        )


def _projected_relief_blocks(
    candidate: RequestPreemptionCandidate,
    block_size: int,
) -> int:
    """Estimate current blocks plus deferred decode growth for one victim."""

    future_blocks = math.ceil(
        max(0, candidate.remaining_tokens) / max(1, block_size)
    )
    return max(0, candidate.allocated_blocks) + future_blocks


def _projected_shortfall_blocks(
    candidates: Sequence[RequestPreemptionCandidate],
    free_blocks: int,
    block_size: int,
) -> int:
    """Estimate headroom needed for the current running set to finish."""

    current_capacity = max(0, free_blocks) + sum(
        max(0, candidate.allocated_blocks) for candidate in candidates
    )
    projected_demand = sum(
        _projected_relief_blocks(candidate, block_size)
        for candidate in candidates
    )
    # This hook is called only after allocation failed, so at least one block
    # must be reclaimed even if rounding makes projected demand equal capacity.
    return max(1, projected_demand - current_capacity)


def _priority_cohort(
    candidates: Sequence[RequestPreemptionCandidate],
    scheduling_policy: str,
) -> Sequence[RequestPreemptionCandidate]:
    """Preserve vLLM priority isolation before applying a cost policy."""

    if scheduling_policy.lower() != "priority" or not candidates:
        return candidates
    lowest_priority = max(candidate.priority for candidate in candidates)
    return tuple(
        candidate
        for candidate in candidates
        if candidate.priority == lowest_priority
    )


class NativeRequestPreemptionPolicy:
    """Reproduce vLLM's native FCFS and priority victim ordering."""

    name = "native"

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        free_blocks: int,
        block_size: int,
    ) -> str | None:
        del requester_id, free_blocks, block_size
        if not candidates:
            return None
        if scheduling_policy.lower() == "priority":
            return max(
                candidates,
                key=lambda candidate: (
                    candidate.priority,
                    candidate.arrival_time,
                ),
            ).request_id
        return max(candidates, key=lambda candidate: candidate.position).request_id


class MinRecomputeRequestPreemptionPolicy:
    """Minimize recomputation while reclaiming enough projected headroom.

    Priority scheduling remains a hard boundary: the policy first restricts
    candidates to vLLM's lowest-priority cohort.  Within that cohort it avoids
    repeatedly selecting an already-preempted request. It solves a minimum-cost
    covering problem over the remaining candidates instead of greedily choosing
    one request at a time. The Scheduler still applies only the first planned
    victim and retains ownership of every preemption side effect.
    """

    name = "min_recompute"

    def plan_victims(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        free_blocks: int,
        block_size: int,
    ) -> tuple[str, ...]:
        priority_candidates = tuple(
            _priority_cohort(candidates, scheduling_policy)
        )
        eligible = priority_candidates
        if not eligible:
            return ()
        alternatives = tuple(
            candidate
            for candidate in eligible
            if candidate.request_id != requester_id
        )
        if alternatives:
            eligible = alternatives

        min_preemptions = min(
            candidate.num_preemptions for candidate in eligible
        )
        protected = tuple(
            candidate
            for candidate in eligible
            if candidate.num_preemptions == min_preemptions
        )
        if protected:
            eligible = protected

        shortfall = _projected_shortfall_blocks(
            candidates,
            free_blocks,
            block_size,
        )
        plan = _minimum_recompute_cover(eligible, shortfall, block_size)
        return tuple(candidate.request_id for candidate in plan)

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
        free_blocks: int,
        block_size: int,
    ) -> str | None:
        plan = self.plan_victims(
            candidates,
            requester_id,
            scheduling_policy,
            free_blocks,
            block_size,
        )
        return plan[0] if plan else None


@dataclass(frozen=True)
class _CoverState:
    computed_tokens: int
    projected_relief_blocks: int
    victims: tuple[RequestPreemptionCandidate, ...]


def _cover_state_key(state: _CoverState) -> tuple[object, ...]:
    """Order equal-relief plans by recomputation cost and stable tie-breaks."""

    return (
        state.computed_tokens,
        len(state.victims),
        state.projected_relief_blocks,
        tuple(-candidate.position for candidate in state.victims),
    )


def _minimum_recompute_cover(
    candidates: Sequence[RequestPreemptionCandidate],
    shortfall: int,
    block_size: int,
) -> tuple[RequestPreemptionCandidate, ...]:
    """Find the lowest-token victim set that covers ``shortfall``.

    Relief is capped at the target in the dynamic-programming key, so the
    number of states is bounded by ``shortfall + 1`` rather than ``2**n``.
    If the eligible cohort cannot cover the target, the maximum-relief plan is
    returned and the next scheduler iteration may expand the eligible cohort.
    """

    target = max(1, shortfall)
    states: dict[int, _CoverState] = {
        0: _CoverState(0, 0, ()),
    }
    for candidate in candidates:
        relief = max(0, _projected_relief_blocks(candidate, block_size))
        if relief == 0:
            continue
        additions: dict[int, _CoverState] = {}
        for covered, state in tuple(states.items()):
            new_state = _CoverState(
                computed_tokens=(
                    state.computed_tokens + max(0, candidate.computed_tokens)
                ),
                projected_relief_blocks=(
                    state.projected_relief_blocks + relief
                ),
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
                -_projected_relief_blocks(candidate, block_size),
                candidate.computed_tokens,
                -candidate.position,
            ),
        )
    )


def create_request_preemption_policy(name: str) -> RequestPreemptionPolicy:
    normalized = str(name).strip().lower().replace("-", "_")
    if normalized == "native":
        return NativeRequestPreemptionPolicy()
    if normalized == "min_recompute":
        return MinRecomputeRequestPreemptionPolicy()
    raise ValueError(
        "request_preemption_policy must be native or min_recompute"
    )


__all__ = [
    "InstrumentedRequestPreemptionHook",
    "MinRecomputeRequestPreemptionPolicy",
    "NativeRequestPreemptionPolicy",
    "RequestPreemptionCandidate",
    "RequestPreemptionPolicy",
    "create_request_preemption_policy",
]
