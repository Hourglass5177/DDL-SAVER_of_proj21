"""Deterministic two-expert regret arbitration for complete tier plans.

The engine owns logical policy state only.  Callers generate legal complete
plans, execute them, and report exact terminal application.  No allocator slot
or physical block identifier enters this module.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


REGRET2_POLICY_ID = "tiered-two-expert-regret2.v1"
REGRET2_EXPERTS = ("lru", "reuse_prefix")
REGRET2_ETA = 0.5
REGRET2_DECAY = 63.0 / 64.0
REGRET2_PENDING_CAPACITY = 4096


@dataclass(frozen=True)
class Regret2Plan:
    """One expert's complete logical eviction plan."""

    expert: str
    logical_content_ids: tuple[bytes, ...]
    release_units: tuple[int, ...]

    @property
    def total_release_units(self) -> int:
        return sum(self.release_units)

    @property
    def complete(self) -> bool:
        return bool(
            self.logical_content_ids
            and len(self.logical_content_ids) == len(self.release_units)
            and len(set(self.logical_content_ids))
            == len(self.logical_content_ids)
            and all(units > 0 for units in self.release_units)
        )


@dataclass(frozen=True)
class Regret2Decision:
    token: int
    tier: str
    expert: str
    plan: Regret2Plan
    disagreement: bool


@dataclass(frozen=True)
class Regret2Commit:
    clean: bool
    published_decisions: int
    feedback_updates: int


@dataclass
class _TierState:
    scores: list[float] = field(default_factory=lambda: [0.0, 0.0])
    currents: list[float] = field(default_factory=lambda: [0.0, 0.0])
    selections: list[int] = field(default_factory=lambda: [0, 0])
    feedback_updates: int = 0


@dataclass(frozen=True)
class _SelectedDecision:
    request_id: str
    tier: str
    plans: tuple[Regret2Plan, Regret2Plan]
    selected_expert: int


@dataclass
class _AppliedDecision:
    tier: str
    plans: tuple[Regret2Plan, Regret2Plan]
    remaining: tuple[set[bytes], set[bytes]]


@dataclass(frozen=True)
class _CandidateRef:
    token: int
    expert: int
    penalty: float


class Regret2Engine:
    """Per-tier full-information regret with deterministic smooth WRR."""

    policy_id = REGRET2_POLICY_ID
    eta = REGRET2_ETA
    decay = REGRET2_DECAY

    def __init__(self, *, pending_capacity: int = REGRET2_PENDING_CAPACITY) -> None:
        self._pending_capacity = int(pending_capacity)
        self._tiers = {
            tier: _TierState() for tier in ("gpu", "cpu", "ssd")
        }
        self._next_token = 0
        self._selected: OrderedDict[int, _SelectedDecision] = OrderedDict()
        self._selected_by_request: dict[str, set[int]] = {}
        self._applied_by_request: dict[str, list[tuple[int, _AppliedDecision]]] = {}
        self._open: OrderedDict[int, _AppliedDecision] = OrderedDict()
        self._candidate_index: dict[bytes, list[_CandidateRef]] = {}
        self._feedback_by_request: dict[str, dict[str, list[float]]] = {}
        self._terminal_requests: OrderedDict[str, bool] = OrderedDict()
        self._arbitrations = 0
        self._disagreements = 0
        self._applied = 0
        self._clean_commits = 0
        self._aborts = 0

    @staticmethod
    def _same_units(plans: tuple[Regret2Plan, Regret2Plan]) -> bool:
        return bool(
            all(plan.complete for plan in plans)
            and plans[0].total_release_units
            == plans[1].total_release_units
        )

    def _weights(self, tier: str) -> tuple[float, float]:
        scores = self._tiers[tier].scores
        best = max(scores)
        return (
            math.exp(self.eta * (scores[0] - best)),
            math.exp(self.eta * (scores[1] - best)),
        )

    def _smooth_weighted_choice(self, tier: str) -> int:
        state = self._tiers[tier]
        weights = self._weights(tier)
        state.currents[0] += weights[0]
        state.currents[1] += weights[1]
        selected = 0 if state.currents[0] >= state.currents[1] else 1
        state.currents[selected] -= weights[0] + weights[1]
        state.selections[selected] += 1
        return selected

    def select(
        self,
        tier: str,
        request_id: str,
        plans: tuple[Regret2Plan, Regret2Plan],
    ) -> Regret2Decision | None:
        tier = str(tier).lower()
        if tier not in self._tiers or not self._same_units(plans):
            return None
        if tuple(plan.expert for plan in plans) != REGRET2_EXPERTS:
            return None
        if frozenset(plans[0].logical_content_ids) == frozenset(
            plans[1].logical_content_ids
        ):
            return None
        selected_expert = self._smooth_weighted_choice(tier)
        self._next_token += 1
        token = self._next_token
        selected = _SelectedDecision(
            str(request_id), tier, plans, selected_expert
        )
        self._selected[token] = selected
        self._selected_by_request.setdefault(str(request_id), set()).add(token)
        while len(self._selected) > self._pending_capacity:
            expired, decision = self._selected.popitem(last=False)
            request_tokens = self._selected_by_request.get(decision.request_id)
            if request_tokens is not None:
                request_tokens.discard(expired)
                if not request_tokens:
                    self._selected_by_request.pop(decision.request_id, None)
        disagreement = plans[0].logical_content_ids != plans[1].logical_content_ids
        self._arbitrations += 1
        self._disagreements += int(disagreement)
        return Regret2Decision(
            token,
            tier,
            plans[selected_expert].expert,
            plans[selected_expert],
            disagreement,
        )

    def _drop_selected(self, token: int) -> _SelectedDecision | None:
        selected = self._selected.pop(int(token), None)
        if selected is None:
            return None
        request_tokens = self._selected_by_request.get(selected.request_id)
        if request_tokens is not None:
            request_tokens.discard(int(token))
            if not request_tokens:
                self._selected_by_request.pop(selected.request_id, None)
        return selected

    def discard(self, token: int | None) -> bool:
        return token is not None and self._drop_selected(token) is not None

    def close_applied(
        self,
        token: int,
        logical_content_ids: tuple[bytes, ...],
        release_units: tuple[int, ...],
    ) -> bool:
        selected = self._selected.get(int(token))
        if selected is None:
            return False
        chosen = selected.plans[selected.selected_expert]
        if (
            chosen.logical_content_ids != tuple(logical_content_ids)
            or chosen.release_units != tuple(release_units)
        ):
            return False
        self._drop_selected(token)
        applied = _AppliedDecision(
            selected.tier,
            selected.plans,
            (
                set(selected.plans[0].logical_content_ids),
                set(selected.plans[1].logical_content_ids),
            ),
        )
        terminal = self._terminal_requests.get(selected.request_id)
        if terminal is True:
            self._publish(int(token), applied)
        elif terminal is None:
            self._applied_by_request.setdefault(selected.request_id, []).append(
                (int(token), applied)
            )
        self._applied += 1
        return True

    def _remove_open(self, token: int) -> None:
        decision = self._open.pop(token, None)
        if decision is None:
            return
        for expert, plan in enumerate(decision.plans):
            for content_id in plan.logical_content_ids:
                refs = self._candidate_index.get(content_id)
                if refs is None:
                    continue
                kept = [
                    ref
                    for ref in refs
                    if ref.token != token or ref.expert != expert
                ]
                if kept:
                    self._candidate_index[content_id] = kept
                else:
                    self._candidate_index.pop(content_id, None)

    def _publish(self, token: int, decision: _AppliedDecision) -> None:
        self._open[token] = decision
        for expert, plan in enumerate(decision.plans):
            total = float(plan.total_release_units)
            for content_id, units in zip(
                plan.logical_content_ids, plan.release_units
            ):
                self._candidate_index.setdefault(content_id, []).append(
                    _CandidateRef(token, expert, units / total)
                )
        while len(self._open) > self._pending_capacity:
            expired = next(iter(self._open))
            self._remove_open(expired)

    def observe_recall(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
    ) -> int:
        refs = self._candidate_index.pop(logical_content_id, ())
        source_depth = {
            "cpu_primary": 1,
            "ssd_promotion": 2,
            "recompute": 3,
        }.get(str(source), 0)
        tier_depth = {"gpu": 0, "cpu": 1, "ssd": 2}
        retained: list[_CandidateRef] = []
        staged = 0
        for ref in refs:
            decision = self._open.get(ref.token)
            if (
                decision is None
                or logical_content_id not in decision.remaining[ref.expert]
            ):
                continue
            if source_depth <= tier_depth[decision.tier]:
                retained.append(ref)
                continue
            decision.remaining[ref.expert].remove(logical_content_id)
            tier_feedback = self._feedback_by_request.setdefault(
                str(request_id), {}
            ).setdefault(decision.tier, [0.0, 0.0])
            tier_feedback[ref.expert] += ref.penalty
            staged += 1
            if not decision.remaining[0] and not decision.remaining[1]:
                self._remove_open(ref.token)
        retained = [
            ref
            for ref in retained
            if (
                (decision := self._open.get(ref.token)) is not None
                and logical_content_id in decision.remaining[ref.expert]
            )
        ]
        if retained:
            self._candidate_index[logical_content_id] = retained
        return staged

    def finish_request(
        self, request_id: str, *, commit_allowed: bool
    ) -> Regret2Commit:
        request_id = str(request_id)
        prior = self._terminal_requests.get(request_id)
        if prior is not None:
            return Regret2Commit(prior, 0, 0)
        self._terminal_requests[request_id] = bool(commit_allowed)
        while len(self._terminal_requests) > self._pending_capacity:
            self._terminal_requests.popitem(last=False)

        feedback = self._feedback_by_request.pop(request_id, {})
        published = 0
        updates = 0
        if commit_allowed:
            for tier, state in self._tiers.items():
                losses = feedback.get(tier, (0.0, 0.0))
                state.scores[0] = state.scores[0] * self.decay - losses[0]
                state.scores[1] = state.scores[1] * self.decay - losses[1]
                if losses[0] or losses[1]:
                    state.feedback_updates += 1
                    updates += 1
            for token, decision in self._applied_by_request.pop(request_id, ()):
                self._publish(token, decision)
                published += 1
            self._clean_commits += 1
        else:
            self._applied_by_request.pop(request_id, None)
            for token in tuple(self._selected_by_request.get(request_id, ())):
                self._drop_selected(token)
            self._aborts += 1
        return Regret2Commit(bool(commit_allowed), published, updates)

    def reset(self) -> None:
        self.__init__(pending_capacity=self._pending_capacity)

    def state_summary(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "eta": self.eta,
            "decay": self.decay,
            "experts": REGRET2_EXPERTS,
            "tiers": {
                tier: {
                    "scores": tuple(state.scores),
                    "weights": self._weights(tier),
                    "currents": tuple(state.currents),
                    "selections": tuple(state.selections),
                    "feedback_updates": state.feedback_updates,
                }
                for tier, state in self._tiers.items()
            },
            "arbitrations": self._arbitrations,
            "disagreements": self._disagreements,
            "applied": self._applied,
            "clean_commits": self._clean_commits,
            "aborts": self._aborts,
            "selected_pending": len(self._selected),
            "applied_pending_clean": sum(
                len(decisions) for decisions in self._applied_by_request.values()
            ),
            "open_decisions": len(self._open),
            "candidate_index_entries": len(self._candidate_index),
        }


__all__ = [
    "REGRET2_DECAY",
    "REGRET2_ETA",
    "REGRET2_EXPERTS",
    "REGRET2_POLICY_ID",
    "Regret2Commit",
    "Regret2Decision",
    "Regret2Engine",
    "Regret2Plan",
]
