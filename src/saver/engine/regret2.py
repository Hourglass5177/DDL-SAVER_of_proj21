"""Transactional two-expert regret arbitration for complete tier plans.

The engine owns only logical policy state.  Callers construct two legal plans,
apply one plan, and report complete physical accesses.  LRU and reuse-prefix
remain independent per tier and are mixed with deterministic smooth WRR.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


REGRET2_POLICY_ID = "tiered-two-expert-regret2.v3"
REGRET2_EXPERTS = ("lru", "reuse_prefix")
REGRET2_ETA = 0.5
REGRET2_DECAY = 15.0 / 16.0
REGRET2_PENDING_CAPACITY = 4096
REGRET2_LOSS_SEMANTICS = "continuous_prefix_v1"
_TIERS = ("gpu", "cpu", "ssd")
_BASE_PAIR = "base_v2_reuse_over_lru"
_SOURCE_TIER = {
    "gpu": "gpu",
    "gpu_primary": "gpu",
    "cpu": "cpu",
    "cpu_primary": "cpu",
    "ssd": "ssd",
    "ssd_promotion": "ssd",
}


@dataclass(frozen=True)
class Regret2Plan:
    """One expert's complete logical eviction plan."""

    expert: str
    logical_content_ids: tuple[bytes, ...]
    release_units: tuple[int, ...]
    residency_epochs: tuple[int | None, ...] = ()
    fallback_sources: tuple[str | None, ...] = ()
    fallback_costs: tuple[float | None, ...] = ()

    @property
    def total_release_units(self) -> int:
        return sum(self.release_units)

    @property
    def complete(self) -> bool:
        count = len(self.logical_content_ids)
        return bool(
            count
            and count == len(self.release_units)
            and len(set(self.logical_content_ids)) == count
            and all(units > 0 for units in self.release_units)
            and all(
                not values or len(values) == count
                for values in (
                    self.residency_epochs,
                    self.fallback_sources,
                    self.fallback_costs,
                )
            )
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
class _Advantage:
    primary: float = 0.0
    cost: float = 0.0


@dataclass
class _TierState:
    currents: list[float] = field(default_factory=lambda: [0.0, 0.0])
    selections: list[int] = field(default_factory=lambda: [0, 0])
    feedback_updates: int = 0
    clean_feedback_count: int = 0
    advantage: _Advantage = field(default_factory=_Advantage)


@dataclass(frozen=True)
class _SelectedDecision:
    request_id: str
    tier: str
    plans: tuple[Regret2Plan, Regret2Plan]
    selected_expert: int


@dataclass(frozen=True)
class _Candidate:
    experts: tuple[int, ...]
    shares: tuple[float | None, float | None]
    epochs: tuple[int | None, int | None]
    fallback_sources: tuple[str | None, str | None]
    fallback_costs: tuple[float | None, float | None]


@dataclass
class _Action:
    request_id: str
    tier: str
    plans: tuple[Regret2Plan, Regret2Plan]
    selected_expert: int
    candidates: dict[bytes, _Candidate]
    remaining: set[bytes]
    applied_sequence: int
    committed: bool = False


@dataclass
class _FeedbackEvent:
    request_id: str
    token: int
    logical_content_id: bytes
    tier: str
    losses: tuple[float, float]
    recompute: tuple[bool, bool]
    logical_position: int | None
    prefix_scope_blocks: int | None
    source: str
    observed_sequence: int


class Regret2Engine:
    """Per-tier continuous-prefix regret with delayed clean feedback."""

    policy_id = REGRET2_POLICY_ID
    eta = REGRET2_ETA
    decay = REGRET2_DECAY

    def __init__(
        self,
        *,
        pending_capacity: int = REGRET2_PENDING_CAPACITY,
        block_tokens: int = 1,
    ) -> None:
        self._pending_capacity = int(pending_capacity)
        self._block_tokens = max(1, int(block_tokens))
        self._tiers = {tier: _TierState() for tier in _TIERS}
        self._next_token = 0
        self._sequence = 0
        self._selected: OrderedDict[int, _SelectedDecision] = OrderedDict()
        self._selected_by_request: dict[str, set[int]] = {}
        self._actions: OrderedDict[int, _Action] = OrderedDict()
        self._actions_by_request: dict[str, set[int]] = {}
        self._candidate_index: dict[bytes, list[int]] = {}
        self._feedback_by_request: dict[str, list[_FeedbackEvent]] = {}
        self._events_by_action: dict[int, list[_FeedbackEvent]] = {}
        self._terminal_requests: OrderedDict[str, bool] = OrderedDict()
        self._aged_requests: set[str] = set()
        self._arbitrations = 0
        self._disagreements = 0
        self._applied = 0
        self._clean_commits = 0
        self._aborts = 0
        self._attribution_events = 0
        self._feedback_delays: list[int] = []
        self._continuous_prefix_loss = 0.0
        self._recovery_cost_loss = 0.0
        self._physical_miss_loss = 0.0
        self._capacity_evictions = 0
        self._applied_loss_semantic_counts = {
            REGRET2_LOSS_SEMANTICS: 0,
        }

    @property
    def cost_feedback_enabled(self) -> bool:
        return True

    @property
    def loss_semantics(self) -> str:
        return REGRET2_LOSS_SEMANTICS

    @property
    def loss_components(self) -> tuple[float, float]:
        return self._physical_miss_loss, self._recovery_cost_loss

    @property
    def applied_loss_semantic_counts(self) -> dict[str, int]:
        return dict(self._applied_loss_semantic_counts)

    @staticmethod
    def _plan_value(values: tuple[Any, ...], index: int) -> Any | None:
        return values[index] if values else None

    @staticmethod
    def _normalized_plans(
        plans: tuple[Regret2Plan, ...],
    ) -> tuple[Regret2Plan, Regret2Plan] | None:
        if len(plans) != 2 or not all(plan.complete for plan in plans):
            return None
        by_expert = {plan.expert: plan for plan in plans}
        if set(by_expert) != set(REGRET2_EXPERTS):
            return None
        normalized = (by_expert["lru"], by_expert["reuse_prefix"])
        if normalized[0].total_release_units != normalized[1].total_release_units:
            return None
        return normalized

    def _weights(self, tier: str) -> tuple[float, float]:
        advantage = self._tiers[tier].advantage
        signal = max(
            -1.0,
            min(1.0, advantage.primary + 0.2 * advantage.cost),
        )
        return (
            math.exp(-self.eta * signal),
            math.exp(self.eta * signal),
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

    def _drop_selected(self, token: int) -> _SelectedDecision | None:
        selected = self._selected.pop(int(token), None)
        if selected is None:
            return None
        tokens = self._selected_by_request.get(selected.request_id)
        if tokens is not None:
            tokens.discard(int(token))
            if not tokens:
                self._selected_by_request.pop(selected.request_id, None)
        return selected

    def _trim_pending(self) -> None:
        while len(self._selected) + len(self._actions) >= self._pending_capacity:
            if self._actions:
                self._remove_action(next(iter(self._actions)))
            elif self._selected:
                self._drop_selected(next(iter(self._selected)))
            else:
                break
            self._capacity_evictions += 1

    def select(
        self,
        tier: str,
        request_id: str,
        live_plans: tuple[Regret2Plan, ...],
    ) -> Regret2Decision | None:
        tier = str(tier).lower()
        plans = self._normalized_plans(live_plans)
        if tier not in self._tiers or plans is None:
            return None
        if frozenset(plans[0].logical_content_ids) == frozenset(
            plans[1].logical_content_ids
        ):
            return None
        self._trim_pending()
        selected_expert = self._smooth_weighted_choice(tier)
        self._next_token += 1
        token = self._next_token
        request_id = str(request_id)
        self._selected[token] = _SelectedDecision(
            request_id,
            tier,
            plans,
            selected_expert,
        )
        self._selected_by_request.setdefault(request_id, set()).add(token)
        self._arbitrations += 1
        self._disagreements += 1
        chosen = plans[selected_expert]
        return Regret2Decision(
            token,
            tier,
            chosen.expert,
            chosen,
            True,
        )

    def discard(self, token: int | None) -> bool:
        return token is not None and self._drop_selected(token) is not None

    def _action_candidates(
        self, plans: tuple[Regret2Plan, Regret2Plan]
    ) -> dict[bytes, _Candidate]:
        staged: dict[bytes, dict[str, list[Any]]] = {}
        for expert, plan in enumerate(plans):
            total = float(plan.total_release_units)
            for index, (content_id, units) in enumerate(
                zip(plan.logical_content_ids, plan.release_units)
            ):
                content_id = bytes(content_id)
                values = staged.setdefault(
                    content_id,
                    {
                        "shares": [None, None],
                        "epochs": [None, None],
                        "sources": [None, None],
                        "costs": [None, None],
                    },
                )
                values["shares"][expert] = units / total
                values["epochs"][expert] = self._plan_value(
                    plan.residency_epochs, index
                )
                values["sources"][expert] = self._plan_value(
                    plan.fallback_sources, index
                )
                values["costs"][expert] = self._plan_value(
                    plan.fallback_costs, index
                )
        return {
            content_id: _Candidate(
                tuple(
                    expert
                    for expert, share in enumerate(values["shares"])
                    if share is not None
                ),
                tuple(values["shares"]),
                tuple(values["epochs"]),
                tuple(values["sources"]),
                tuple(values["costs"]),
            )
            for content_id, values in staged.items()
        }

    def _index_candidate(self, token: int, content_id: bytes) -> None:
        tokens = self._candidate_index.setdefault(content_id, [])
        if token not in tokens:
            tokens.append(token)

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
        self._drop_selected(int(token))
        terminal = self._terminal_requests.get(selected.request_id)
        if terminal is False:
            return False
        candidates = self._action_candidates(selected.plans)
        action = _Action(
            selected.request_id,
            selected.tier,
            selected.plans,
            selected.selected_expert,
            candidates,
            set(candidates),
            self._sequence,
            committed=terminal is True,
        )
        self._actions[int(token)] = action
        self._actions_by_request.setdefault(selected.request_id, set()).add(
            int(token)
        )
        for content_id in action.remaining:
            self._index_candidate(int(token), content_id)
        self._applied += 1
        return True

    def _remove_event(self, event: _FeedbackEvent) -> None:
        request_events = self._feedback_by_request.get(event.request_id)
        if request_events is not None:
            kept = [candidate for candidate in request_events if candidate is not event]
            if kept:
                self._feedback_by_request[event.request_id] = kept
            else:
                self._feedback_by_request.pop(event.request_id, None)
        action_events = self._events_by_action.get(event.token)
        if action_events is not None:
            kept = [candidate for candidate in action_events if candidate is not event]
            if kept:
                self._events_by_action[event.token] = kept
            else:
                self._events_by_action.pop(event.token, None)

    def _remove_action(self, token: int) -> None:
        action = self._actions.pop(int(token), None)
        if action is None:
            return
        for content_id in action.remaining:
            tokens = self._candidate_index.get(content_id)
            if tokens is None:
                continue
            kept = [candidate for candidate in tokens if candidate != int(token)]
            if kept:
                self._candidate_index[content_id] = kept
            else:
                self._candidate_index.pop(content_id, None)
        for event in tuple(self._events_by_action.get(int(token), ())):
            self._remove_event(event)
        request_tokens = self._actions_by_request.get(action.request_id)
        if request_tokens is not None:
            request_tokens.discard(int(token))
            if not request_tokens:
                self._actions_by_request.pop(action.request_id, None)

    def _event_attribution(
        self,
        action: _Action,
        candidate: _Candidate,
        *,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str | None,
    ) -> tuple[tuple[float, float], tuple[bool, bool]] | None:
        losses = [0.0, 0.0]
        recompute = [False, False]
        selected_evicted = action.selected_expert in candidate.experts
        observed_tier = (
            str(access_tier).lower()
            if access_tier is not None
            else _SOURCE_TIER.get(str(source).lower())
        )
        if not selected_evicted and observed_tier != action.tier:
            return None
        attributed = False
        for expert in candidate.experts:
            expected_epoch = candidate.epochs[expert]
            if expected_epoch is not None and expected_epoch != epoch:
                continue
            expert_source = (
                str(source).lower()
                if selected_evicted
                else candidate.fallback_sources[expert]
            )
            expert_cost = cost if selected_evicted else candidate.fallback_costs[expert]
            if expert_source is None:
                continue
            share = candidate.shares[expert]
            if share is None:
                continue
            normalized_source = str(expert_source).lower()
            recompute[expert] = normalized_source == "recompute"
            if expert_cost is not None:
                losses[expert] = float(expert_cost) * float(share)
            attributed = True
        if not attributed:
            return None
        return (tuple(losses), tuple(recompute))

    def observe_access(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
        cost: float | None,
        epoch: int | None = None,
        access_tier: str | None = None,
        logical_position: int | None = None,
    ) -> int:
        request_id = str(request_id)
        content_id = bytes(logical_content_id)
        tokens = tuple(self._candidate_index.pop(content_id, ()))
        staged = 0
        for token in tokens:
            action = self._actions.get(token)
            if action is None or content_id not in action.remaining:
                continue
            if action.request_id == request_id:
                self._index_candidate(token, content_id)
                continue
            attribution = self._event_attribution(
                action,
                action.candidates[content_id],
                source=source,
                cost=cost,
                epoch=epoch,
                access_tier=access_tier,
            )
            action.remaining.discard(content_id)
            if attribution is None:
                if not action.remaining and not self._events_by_action.get(token):
                    self._remove_action(token)
                continue
            self._sequence += 1
            losses, recompute = attribution
            event = _FeedbackEvent(
                request_id,
                token,
                content_id,
                action.tier,
                losses,
                recompute,
                logical_position,
                None,
                str(source),
                self._sequence,
            )
            self._feedback_by_request.setdefault(request_id, []).append(event)
            self._events_by_action.setdefault(token, []).append(event)
            staged += 1
        return staged

    def observe_recall(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
        cost: float | None = None,
        epoch: int | None = None,
        access_tier: str | None = None,
    ) -> int:
        return self.observe_access(
            request_id,
            logical_content_id,
            source=source,
            cost=(1.0 if source == "recompute" else 0.0) if cost is None else cost,
            epoch=epoch,
            access_tier=access_tier,
        )

    def tracks(self, logical_content_id: bytes) -> bool:
        return bytes(logical_content_id) in self._candidate_index

    def _age_request(self, request_id: str) -> None:
        if request_id in self._aged_requests:
            return
        self._aged_requests.add(request_id)
        for state in self._tiers.values():
            state.advantage.primary *= self.decay
            state.advantage.cost *= self.decay
            state.clean_feedback_count += 1

    def _feedback_ready(self, request_id: str) -> bool:
        events = self._feedback_by_request.get(request_id, ())
        return all(
            (action := self._actions.get(event.token)) is not None
            and action.committed
            for event in events
        )

    def _commit_feedback(
        self, request_id: str, prefix_scope_blocks: int | None
    ) -> int:
        events = tuple(self._feedback_by_request.get(request_id, ()))
        if not events or not self._feedback_ready(request_id):
            return 0
        by_tier: dict[str, list[_FeedbackEvent]] = {}
        for event in events:
            by_tier.setdefault(event.tier, []).append(
                _FeedbackEvent(
                    event.request_id,
                    event.token,
                    event.logical_content_id,
                    event.tier,
                    event.losses,
                    event.recompute,
                    event.logical_position,
                    prefix_scope_blocks,
                    event.source,
                    event.observed_sequence,
                )
            )
        updates = 0
        for tier, tier_events in by_tier.items():
            costs = [0.0, 0.0]
            first_cuts: list[int | None] = [None, None]
            for event in tier_events:
                for expert in (0, 1):
                    costs[expert] += event.losses[expert]
                    if not event.recompute[expert] or event.logical_position is None:
                        continue
                    current = first_cuts[expert]
                    if current is None or event.logical_position < current:
                        first_cuts[expert] = event.logical_position
            primary_losses = [0.0, 0.0]
            if prefix_scope_blocks is not None:
                for expert, cut in enumerate(first_cuts):
                    if cut is not None:
                        primary_losses[expert] = float(
                            max(0, prefix_scope_blocks - cut)
                            * self._block_tokens
                        )
            state = self._tiers[tier]
            scope_tokens = float(
                (prefix_scope_blocks or 0) * self._block_tokens
            )
            primary_delta = (
                0.0
                if scope_tokens == 0.0
                else max(
                    -1.0,
                    min(
                        1.0,
                        (primary_losses[0] - primary_losses[1])
                        / scope_tokens,
                    ),
                )
            )
            action_count = len({event.token for event in tier_events})
            cost_delta = max(
                -1.0,
                min(1.0, (costs[0] - costs[1]) / action_count),
            )
            update_rate = 1.0 - self.decay
            state.advantage.primary += update_rate * primary_delta
            state.advantage.cost += update_rate * cost_delta
            state.feedback_updates += 1
            self._continuous_prefix_loss += sum(primary_losses)
            self._physical_miss_loss += sum(primary_losses)
            self._recovery_cost_loss += sum(costs)
            self._applied_loss_semantic_counts[REGRET2_LOSS_SEMANTICS] += len(
                tier_events
            )
            updates += 1
        for event in events:
            self._attribution_events += 1
            action = self._actions.get(event.token)
            if action is not None:
                self._feedback_delays.append(
                    event.observed_sequence - action.applied_sequence
                )
            self._remove_event(event)
        for token in tuple(self._actions):
            action = self._actions[token]
            if not action.remaining and not self._events_by_action.get(token):
                self._remove_action(token)
        return updates

    def _drain_ready_feedback(self) -> int:
        updates = 0
        for request_id in tuple(self._feedback_by_request):
            if self._terminal_requests.get(request_id) is not True:
                continue
            events = self._feedback_by_request.get(request_id, ())
            scope = next(
                (
                    event.prefix_scope_blocks
                    for event in events
                    if event.prefix_scope_blocks is not None
                ),
                None,
            )
            updates += self._commit_feedback(request_id, scope)
        return updates

    def _abort_feedback(self, request_id: str) -> None:
        for event in tuple(self._feedback_by_request.get(request_id, ())):
            action = self._actions.get(event.token)
            if action is not None:
                action.remaining.add(event.logical_content_id)
                self._index_candidate(event.token, event.logical_content_id)
            self._remove_event(event)

    def finish_request(
        self,
        request_id: str,
        *,
        commit_allowed: bool,
        prefix_scope_blocks: int | None = None,
    ) -> Regret2Commit:
        request_id = str(request_id)
        prior = self._terminal_requests.get(request_id)
        if prior is not None:
            return Regret2Commit(prior, 0, 0)
        self._terminal_requests[request_id] = bool(commit_allowed)
        published = 0
        updates = 0
        if commit_allowed:
            self._age_request(request_id)
            for token in tuple(self._actions_by_request.get(request_id, ())):
                action = self._actions.get(token)
                if action is not None and not action.committed:
                    action.committed = True
                    published += 1
            for event in self._feedback_by_request.get(request_id, ()):
                event.prefix_scope_blocks = prefix_scope_blocks
            updates += self._drain_ready_feedback()
            self._clean_commits += 1
        else:
            for token in tuple(self._actions_by_request.get(request_id, ())):
                self._remove_action(token)
            for token in tuple(self._selected_by_request.get(request_id, ())):
                self._drop_selected(token)
            self._abort_feedback(request_id)
            self._aborts += 1
        while len(self._terminal_requests) > self._pending_capacity:
            expired, _clean = self._terminal_requests.popitem(last=False)
            self._aged_requests.discard(expired)
        return Regret2Commit(bool(commit_allowed), published, updates)

    def reset(self) -> None:
        next_token = self._next_token
        self.__init__(
            pending_capacity=self._pending_capacity,
            block_tokens=self._block_tokens,
        )
        self._next_token = next_token

    def state_summary(self) -> dict[str, Any]:
        tiers: dict[str, dict[str, Any]] = {}
        for tier, state in self._tiers.items():
            weights = self._weights(tier)
            tiers[tier] = {
                "weights": weights,
                "currents": tuple(state.currents),
                "selections": tuple(state.selections),
                "weights_by_expert": dict(zip(REGRET2_EXPERTS, weights)),
                "currents_by_expert": dict(
                    zip(REGRET2_EXPERTS, state.currents)
                ),
                "selections_by_expert": dict(
                    zip(REGRET2_EXPERTS, state.selections)
                ),
                "clean_feedback_count": state.clean_feedback_count,
                "feedback_updates": state.feedback_updates,
                "paired_advantage_budget": {
                    _BASE_PAIR: {
                        "normalized_prefix": state.advantage.primary,
                        "normalized_recovery_cost": state.advantage.cost,
                    }
                },
                "paired_advantage_updates": {
                    _BASE_PAIR: state.feedback_updates,
                },
            }
        delay_count = len(self._feedback_delays)
        return {
            "policy_id": self.policy_id,
            "eta": self.eta,
            "decay": self.decay,
            "experts": REGRET2_EXPERTS,
            "online_roster": REGRET2_EXPERTS,
            "selection_semantics": "smooth_wrr",
            "loss_semantics": REGRET2_LOSS_SEMANTICS,
            "configured_loss_semantics": REGRET2_LOSS_SEMANTICS,
            "feedback_semantics": "transactional-continuous-prefix",
            "tiers": tiers,
            "selection_tiers": tiers,
            "arbitrations": self._arbitrations,
            "disagreements": self._disagreements,
            "applied": self._applied,
            "clean_commits": self._clean_commits,
            "aborts": self._aborts,
            "selected_pending": len(self._selected),
            "provisional_actions": sum(
                not action.committed for action in self._actions.values()
            ),
            "committed_actions": sum(
                action.committed for action in self._actions.values()
            ),
            "open_decisions": len(self._actions),
            "candidate_index_entries": sum(
                len(tokens) for tokens in self._candidate_index.values()
            ),
            "pending_feedback": sum(
                len(events) for events in self._feedback_by_request.values()
            ),
            "capacity_evictions": self._capacity_evictions,
            "attribution_events": self._attribution_events,
            "feedback_delay": {
                "count": delay_count,
                "mean": (
                    sum(self._feedback_delays) / delay_count
                    if delay_count
                    else None
                ),
                "maximum": max(self._feedback_delays, default=None),
            },
            "loss_components": {
                "physical_miss_loss": self._physical_miss_loss,
                "recovery_cost_loss": self._recovery_cost_loss,
            },
            "applied_loss_semantic_counts": dict(
                self._applied_loss_semantic_counts
            ),
            "continuous_prefix_loss_tokens": self._continuous_prefix_loss,
        }


__all__ = [
    "REGRET2_DECAY",
    "REGRET2_ETA",
    "REGRET2_EXPERTS",
    "REGRET2_LOSS_SEMANTICS",
    "REGRET2_PENDING_CAPACITY",
    "REGRET2_POLICY_ID",
    "Regret2Commit",
    "Regret2Decision",
    "Regret2Engine",
    "Regret2Plan",
]
