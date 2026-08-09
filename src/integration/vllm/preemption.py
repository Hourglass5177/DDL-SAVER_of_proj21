"""Request-level preemption policies for vLLM's KV-pressure path.

The policies in this module only choose a victim.  vLLM remains responsible
for rolling back the current scheduling transaction, releasing KV blocks and
moving the request through its lifecycle.
"""

from __future__ import annotations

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


class RequestPreemptionPolicy(Protocol):
    """Pure victim selector; implementations must not mutate scheduler state."""

    name: str

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
    ) -> str | None: ...


@dataclass(frozen=True)
class _RequestPreemptionDecision:
    started_at: float
    candidates: tuple[RequestPreemptionCandidate, ...]
    requester_id: str
    scheduling_policy: str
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
    ) -> tuple[_RequestPreemptionDecision, str | None]:
        started_at = time.perf_counter()
        candidate_snapshot = tuple(candidates)
        policy_error = None
        try:
            selected_request_id = self.policy.select_victim(
                candidate_snapshot,
                requester_id,
                scheduling_policy,
            )
        except Exception as exc:  # The scheduler must retain its native fallback.
            selected_request_id = None
            policy_error = f"{type(exc).__name__}: {exc}"
        reason = (
            "native_lowest_priority"
            if self.policy.name == "native"
            and scheduling_policy.lower() == "priority"
            else (
                "native_fcfs_tail"
                if self.policy.name == "native"
                else "min_recompute_cost"
            )
        )
        decision = _RequestPreemptionDecision(
            started_at=started_at,
            candidates=candidate_snapshot,
            requester_id=requester_id,
            scheduling_policy=scheduling_policy,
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
            selected_tokens_per_block=(
                selected.computed_tokens / max(1, selected.allocated_blocks)
                if selected is not None
                else None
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
        )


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
    ) -> str | None:
        del requester_id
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
    """Prefer the request with the lowest estimated recomputation cost.

    Priority scheduling remains a hard boundary: the policy first restricts
    candidates to vLLM's lowest-priority cohort.  Within that cohort it avoids
    repeatedly selecting an already-preempted request, minimizes computed
    tokens per allocated block, and uses the native tail order as the final
    deterministic tie-break.
    """

    name = "min_recompute"

    def select_victim(
        self,
        candidates: Sequence[RequestPreemptionCandidate],
        requester_id: str,
        scheduling_policy: str,
    ) -> str | None:
        eligible = _priority_cohort(candidates, scheduling_policy)
        if not eligible:
            return None
        alternatives = tuple(
            candidate
            for candidate in eligible
            if candidate.request_id != requester_id
        )
        if alternatives:
            eligible = alternatives

        def cost(candidate: RequestPreemptionCandidate) -> tuple[float, ...]:
            blocks = max(1, candidate.allocated_blocks)
            return (
                float(candidate.num_preemptions),
                candidate.computed_tokens / blocks,
                float(candidate.computed_tokens),
                float(-candidate.allocated_blocks),
                float(-candidate.position),
            )

        return min(eligible, key=cost).request_id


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
