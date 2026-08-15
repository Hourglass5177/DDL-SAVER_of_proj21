"""Transactional two/three-expert regret arbitration for complete tier plans.

The engine owns logical policy state only.  Callers generate legal complete
plans, execute them, and report exact terminal application.  No allocator slot
or physical block identifier enters this module.  The default online roster
uses the formal LRU/reuse experts; feedback-v2 may opt into a third expert and
may submit any two/three-expert subset of that fixed roster.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

REGRET2_POLICY_ID = "tiered-two-expert-regret2.v2"
REGRET2_EXPERTS = ("lru", "reuse_prefix")
REGRET2_ETA = 0.5
REGRET2_DECAY = 63.0 / 64.0
REGRET2_PENDING_CAPACITY = 4096
REGRET2_THIRD_EXPERT = "expected_recovery_cost"
REGRET2_THIRD_EXPERT_PRIOR_MAX = 8.0
_PAIRED_TAKEOVER_THRESHOLD = 1.0
_BASE_V2_REUSE_OVER_LRU = "base_v2_reuse_over_lru"
_ERC_ACTIVE_OVER_LRU = "erc_active_over_lru"
_ERC_ACTIVE_OVER_REUSE = "erc_active_over_reuse"
_FORMAL_EXPERT_RANK = {
    expert: rank
    for rank, expert in enumerate((*REGRET2_EXPERTS, REGRET2_THIRD_EXPERT))
}

_UNSET_COST = object()
_SELECTION_SEMANTICS = ("v2", "legacy_v1", "legacy_only")
_LOSS_SEMANTICS = ("recovery_cost_v2", "physical_hit_cost_v3")
_SOURCE_TIER = {
    "gpu": "gpu",
    "gpu_primary": "gpu",
    "cpu": "cpu",
    "cpu_primary": "cpu",
    "ssd": "ssd",
    "ssd_promotion": "ssd",
}
_PHYSICAL_SOURCES = frozenset(_SOURCE_TIER)
_SOURCE_DEPTH = {
    "gpu": 0,
    "gpu_primary": 0,
    "cpu": 1,
    "cpu_primary": 1,
    "ssd": 2,
    "ssd_promotion": 2,
    "recompute": 3,
}
_TIER_DEPTH = {"gpu": 0, "cpu": 1, "ssd": 2}


@dataclass(frozen=True)
class Regret2Plan:
    """One expert's complete logical eviction plan and causal snapshots.

    Snapshot tuples are positional with ``logical_content_ids``.  Empty tuples
    preserve the v1 construction API.  A fallback cost of ``None`` is missing,
    rather than a zero-cost counterfactual.
    """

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
        item_count = len(self.logical_content_ids)
        return bool(
            self.logical_content_ids
            and item_count == len(self.release_units)
            and len(set(self.logical_content_ids)) == item_count
            and all(units > 0 for units in self.release_units)
            and all(
                not values or len(values) == item_count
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
class _TierState:
    scores: list[float]
    currents: list[float]
    selections: list[int]
    clean_feedback_counts: list[int]
    feedback_updates: int = 0
    subset_currents: dict[tuple[int, ...], list[float]] = field(
        default_factory=dict
    )
    third_gate_currents: list[float] = field(
        default_factory=lambda: [1.0, 0.0]
    )


@dataclass(frozen=True)
class _SelectedDecision:
    request_id: str
    tier: str
    plans: tuple[Regret2Plan, ...]
    participants: tuple[int, ...]
    selected_expert: int


@dataclass(frozen=True)
class _ActionCandidate:
    experts: tuple[int, ...]
    shares: tuple[float | None, ...]
    epochs: tuple[int | None, ...]
    fallback_sources: tuple[str | None, ...]
    fallback_costs: tuple[float | None, ...]


@dataclass
class _AppliedDecision:
    request_id: str
    tier: str
    plans: tuple[Regret2Plan, ...]
    participants: tuple[int, ...]
    selected_expert: int
    loss_semantics: str
    candidates: dict[bytes, _ActionCandidate]
    remaining: set[bytes]
    applied_seq: int
    committed: bool = False
    pending_events: int = 0


@dataclass
class _AttributionEvent:
    request_id: str
    token: int
    logical_content_id: bytes
    active_losses: tuple[float, ...] | None
    baseline_v2_losses: tuple[float, ...] | None
    physical_miss_losses: tuple[float, ...] | None
    recovery_cost_losses: tuple[float, ...] | None
    legacy_losses: tuple[float, ...] | None
    source: str
    mode: str
    observed_seq: int
    clean: bool = False


@dataclass
class _LegacyAppliedDecision:
    tier: str
    plans: tuple[Regret2Plan, ...]
    remaining: tuple[set[bytes], ...]
    applied_seq: int


@dataclass(frozen=True)
class _LegacyCandidateRef:
    token: int
    expert: int
    share: float


@dataclass(frozen=True)
class _LegacyFeedbackEvent:
    source: str
    share: float
    delay: int


@dataclass
class _LegacyFeedback:
    losses_by_tier: dict[str, list[float]]
    events: list[_LegacyFeedbackEvent]


@dataclass(frozen=True)
class _LossAttribution:
    losses: tuple[float, ...]
    source: str
    mode: str
    physical_miss_losses: tuple[float, ...]
    recovery_cost_losses: tuple[float, ...]


class Regret2Engine:
    """Per-tier regret with transactional causal feedback."""

    policy_id = REGRET2_POLICY_ID
    eta = REGRET2_ETA
    decay = REGRET2_DECAY

    def __init__(
        self,
        *,
        pending_capacity: int = REGRET2_PENDING_CAPACITY,
        selection_semantics: str = "v2",
        loss_semantics: str = "recovery_cost_v2",
        experts: tuple[str, ...] = REGRET2_EXPERTS,
        third_expert_prior: float = 0.0,
    ) -> None:
        selection_semantics = str(selection_semantics)
        if selection_semantics not in _SELECTION_SEMANTICS:
            raise ValueError(
                "selection_semantics must be v2, legacy_v1 or legacy_only"
            )
        loss_semantics = str(loss_semantics)
        if loss_semantics not in _LOSS_SEMANTICS:
            raise ValueError(
                "loss_semantics must be recovery_cost_v2 or "
                "physical_hit_cost_v3"
            )
        if (
            loss_semantics == "physical_hit_cost_v3"
            and selection_semantics != "v2"
        ):
            raise ValueError(
                "physical_hit_cost_v3 loss semantics require v2 selection "
                "semantics"
            )
        if isinstance(experts, (str, bytes)):
            raise TypeError("experts must be a collection of expert names")
        experts = tuple(experts)
        if (
            len(experts) not in {2, 3}
            or any(not isinstance(expert, str) or not expert for expert in experts)
            or len(set(experts)) != len(experts)
        ):
            raise ValueError("experts must contain two or three unique names")
        if selection_semantics != "v2" and experts != REGRET2_EXPERTS:
            raise ValueError(
                "custom or three-expert rosters require v2 selection semantics"
            )
        if isinstance(third_expert_prior, bool) or not isinstance(
            third_expert_prior, (int, float)
        ):
            raise TypeError("third_expert_prior must be numeric")
        third_expert_prior = float(third_expert_prior)
        if (
            not math.isfinite(third_expert_prior)
            or not 0.0
            <= third_expert_prior
            <= REGRET2_THIRD_EXPERT_PRIOR_MAX
        ):
            raise ValueError("third_expert_prior must be in [0, 8]")
        self._pending_capacity = int(pending_capacity)
        self._selection_semantics = selection_semantics
        self._loss_semantics = loss_semantics
        self._experts = experts
        self._third_expert_prior = third_expert_prior
        self._expert_indices = {
            expert: index for index, expert in enumerate(self._experts)
        }
        self._all_experts = tuple(range(len(self._experts)))
        expert_count = len(self._experts)
        self._tiers = {
            tier: _TierState(
                [0.0] * expert_count,
                [0.0] * expert_count,
                [0] * expert_count,
                [0] * expert_count,
            )
            for tier in ("gpu", "cpu", "ssd")
        }
        self._selection_tiers = self._tiers
        if selection_semantics in {"legacy_v1", "legacy_only"}:
            self._selection_tiers = {
                tier: _TierState(
                    [0.0] * expert_count,
                    [0.0] * expert_count,
                    [0] * expert_count,
                    [0] * expert_count,
                )
                for tier in ("gpu", "cpu", "ssd")
            }
        self._next_token = 0
        self._sequence = 0
        self._selected: OrderedDict[int, _SelectedDecision] = OrderedDict()
        self._selected_by_request: dict[str, set[int]] = {}
        self._actions: OrderedDict[int, _AppliedDecision] = OrderedDict()
        self._actions_by_request: dict[str, set[int]] = {}
        self._candidate_index: dict[bytes, list[int]] = {}
        self._feedback_by_request: dict[str, list[_AttributionEvent]] = {}
        self._events_by_action: dict[int, list[_AttributionEvent]] = {}
        self._legacy_clean_requests: OrderedDict[str, None] = OrderedDict()
        self._legacy_pending_losses: dict[str, dict[str, list[float]]] = {}
        self._legacy_applied_by_request: dict[
            str, list[tuple[int, _LegacyAppliedDecision]]
        ] = {}
        self._legacy_open: OrderedDict[int, _LegacyAppliedDecision] = OrderedDict()
        self._legacy_candidate_index: dict[
            bytes, list[_LegacyCandidateRef]
        ] = {}
        self._legacy_feedback_by_request: dict[str, _LegacyFeedback] = {}
        self._terminal_requests: OrderedDict[str, bool] = OrderedDict()
        self._arbitrations = 0
        self._disagreements = 0
        self._applied = 0
        self._clean_commits = 0
        self._aborts = 0
        self._attribution_events = 0
        self._attribution_modes = {
            "factual": 0,
            "counterfactual": 0,
            "overlap": 0,
            "legacy": 0,
        }
        self._attribution_sources: dict[str, int] = {}
        self._censors = {
            "missing_cost": 0,
            "missing_source": 0,
            "epoch_mismatch": 0,
            "capacity": 0,
            "reset": 0,
        }
        self._baseline_v2_censors = {
            "missing_cost": 0,
            "missing_source": 0,
            "epoch_mismatch": 0,
        }
        self._terminal_capacity_evictions = 0
        self._feedback_aborts_rearmed = 0
        self._feedback_delays: list[int] = []
        self._cost_emas: dict[str, float] = {}
        self._physical_miss_loss = 0.0
        self._recovery_cost_loss = 0.0
        self._applied_loss_semantic_counts = {
            "recovery_cost_v2": 0,
            "physical_hit_cost_v3": 0,
        }
        paired_initial = {}
        if self._uses_paired_advantage():
            paired_initial = {
                _BASE_V2_REUSE_OVER_LRU: 0.0,
                **(
                    {
                        _ERC_ACTIVE_OVER_LRU: -self._third_expert_prior,
                        _ERC_ACTIVE_OVER_REUSE: -self._third_expert_prior,
                    }
                    if REGRET2_THIRD_EXPERT in self._expert_indices
                    else {}
                ),
            }
        self._paired_advantages = {
            tier: dict(paired_initial) for tier in self._tiers
        }
        self._paired_advantage_updates = {
            tier: dict.fromkeys(paired_initial, 0) for tier in self._tiers
        }

    @property
    def cost_feedback_enabled(self) -> bool:
        return self._selection_semantics != "legacy_only"

    @property
    def loss_semantics(self) -> str:
        return self._loss_semantics

    @property
    def loss_components(self) -> tuple[float, float]:
        return self._physical_miss_loss, self._recovery_cost_loss

    @property
    def applied_loss_semantic_counts(self) -> dict[str, int]:
        return dict(self._applied_loss_semantic_counts)

    def expected_recovery_can_take_over(self, tier: str) -> bool:
        if (
            self._selection_semantics != "v2"
            or not self._uses_optional_recovery_expert()
        ):
            return False
        budgets = self._paired_advantages.get(tier.lower())
        if budgets is None:
            return False
        active_budget = (
            _ERC_ACTIVE_OVER_REUSE
            if budgets[_BASE_V2_REUSE_OVER_LRU] > _PAIRED_TAKEOVER_THRESHOLD
            else _ERC_ACTIVE_OVER_LRU
        )
        return budgets[active_budget] > _PAIRED_TAKEOVER_THRESHOLD

    def _uses_optional_recovery_expert(self) -> bool:
        return len(self._experts) == 3 and frozenset(self._experts) == {
            *REGRET2_EXPERTS,
            REGRET2_THIRD_EXPERT,
        }

    def _uses_paired_advantage(self) -> bool:
        return self._selection_semantics == "v2" and frozenset(
            self._experts
        ) in {
            frozenset(REGRET2_EXPERTS),
            frozenset((*REGRET2_EXPERTS, REGRET2_THIRD_EXPERT)),
        }

    def _normalized_plans(
        self, plans: tuple[Regret2Plan, ...]
    ) -> tuple[tuple[Regret2Plan, ...], tuple[int, ...]] | None:
        plans = tuple(plans)
        if len(plans) not in {2, 3} or len(plans) > len(self._experts):
            return None
        if not all(isinstance(plan, Regret2Plan) and plan.complete for plan in plans):
            return None
        by_expert = {plan.expert: plan for plan in plans}
        if (
            len(by_expert) != len(plans)
            or any(expert not in self._expert_indices for expert in by_expert)
            or any(
                plan.total_release_units != plans[0].total_release_units
                for plan in plans[1:]
            )
        ):
            return None
        normalized = tuple(
            by_expert[expert] for expert in self._experts if expert in by_expert
        )
        participants = tuple(
            self._expert_indices[plan.expert] for plan in normalized
        )
        return normalized, participants

    def _same_units(self, plans: tuple[Regret2Plan, ...]) -> bool:
        return self._normalized_plans(plans) is not None

    def _weights(
        self,
        tier: str,
        tiers: dict[str, _TierState] | None = None,
        participants: tuple[int, ...] | None = None,
    ) -> tuple[float, ...]:
        states = self._selection_tiers if tiers is None else tiers
        state = states[tier]
        scores = state.scores
        selected = self._all_experts if participants is None else participants
        effective_scores = tuple(
            scores[expert] - self._effective_prior_penalty(state, expert)
            for expert in selected
        )
        best = max(effective_scores)
        return tuple(
            math.exp(self.eta * (score - best)) for score in effective_scores
        )

    def _effective_prior_penalty(
        self, state: _TierState, expert: int
    ) -> float:
        if (
            self._selection_semantics != "v2"
            or len(self._experts) != 3
            or self._experts[expert] != REGRET2_THIRD_EXPERT
        ):
            return 0.0
        return self._third_expert_prior * self.decay ** (
            state.clean_feedback_counts[expert]
        )

    @staticmethod
    def _advance_smooth_currents(
        currents: list[float],
        weights: tuple[float, ...],
        tie_breakers: tuple[int, ...],
    ) -> int:
        for position, weight in enumerate(weights):
            currents[position] += weight
        selected_position = max(
            range(len(weights)),
            key=lambda position: (
                currents[position],
                -tie_breakers[position],
            ),
        )
        currents[selected_position] -= sum(weights)
        return selected_position

    def _smooth_weighted_choice(
        self, tier: str, participants: tuple[int, ...]
    ) -> int:
        state = self._selection_tiers[tier]
        paired_selection = self._uses_paired_advantage()
        lru = (
            self._expert_indices[REGRET2_EXPERTS[0]]
            if paired_selection
            else None
        )
        if lru is not None and lru in participants:
            budgets = self._paired_advantages[tier]
            reuse = self._expert_indices[REGRET2_EXPERTS[1]]
            selected = lru
            if (
                reuse in participants
                and budgets[_BASE_V2_REUSE_OVER_LRU]
                > _PAIRED_TAKEOVER_THRESHOLD
            ):
                selected = reuse
            third = self._expert_indices.get(REGRET2_THIRD_EXPERT)
            if third is not None and third in participants:
                third_budget = budgets[
                    _ERC_ACTIVE_OVER_REUSE
                    if selected == reuse
                    else _ERC_ACTIVE_OVER_LRU
                ]
                if third_budget > _PAIRED_TAKEOVER_THRESHOLD:
                    selected = third
        else:
            weights = self._weights(tier, participants=participants)
            currents = (
                state.currents
                if participants == self._all_experts
                else state.subset_currents.setdefault(
                    participants, [0.0] * len(participants)
                )
            )
            selected_position = self._advance_smooth_currents(
                currents,
                weights,
                tuple(
                    _FORMAL_EXPERT_RANK[self._experts[expert]]
                    for expert in participants
                )
                if paired_selection
                else participants,
            )
            selected = participants[selected_position]
        state.selections[selected] += 1
        return selected

    def select(
        self,
        tier: str,
        request_id: str,
        plans: tuple[Regret2Plan, ...],
    ) -> Regret2Decision | None:
        tier = str(tier).lower()
        normalized = self._normalized_plans(plans)
        if tier not in self._tiers or normalized is None:
            return None
        plans, participants = normalized
        first_content_ids = frozenset(plans[0].logical_content_ids)
        if all(
            frozenset(plan.logical_content_ids) == first_content_ids
            for plan in plans[1:]
        ):
            return None
        if len(self._selected) + len(self._actions) >= self._pending_capacity:
            expired = next(
                (
                    token
                    for token, action in self._actions.items()
                    if action.committed and action.pending_events == 0
                ),
                None,
            )
            self._censors["capacity"] += 1
            if expired is None:
                return None
            self._remove_action(expired)

        selected_expert = self._smooth_weighted_choice(tier, participants)
        self._next_token += 1
        token = self._next_token
        request_id = str(request_id)
        selected = _SelectedDecision(
            request_id,
            tier,
            plans,
            participants,
            selected_expert,
        )
        self._selected[token] = selected
        self._selected_by_request.setdefault(request_id, set()).add(token)
        disagreement = any(
            frozenset(plan.logical_content_ids) != first_content_ids
            for plan in plans[1:]
        )
        self._arbitrations += 1
        self._disagreements += int(disagreement)
        chosen = next(
            plan
            for plan in plans
            if self._expert_indices[plan.expert] == selected_expert
        )
        return Regret2Decision(
            token,
            tier,
            chosen.expert,
            chosen,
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

    @staticmethod
    def _plan_value(values: tuple[Any, ...], index: int) -> Any | None:
        return values[index] if values else None

    def _action_candidates(
        self, plans: tuple[Regret2Plan, ...]
    ) -> dict[bytes, _ActionCandidate]:
        expert_count = len(self._experts)
        staged: dict[bytes, dict[str, list[Any]]] = {}
        for plan in plans:
            expert = self._expert_indices[plan.expert]
            total = float(plan.total_release_units)
            for index, (content_id, units) in enumerate(
                zip(plan.logical_content_ids, plan.release_units)
            ):
                values = staged.setdefault(
                    content_id,
                    {
                        "shares": [None] * expert_count,
                        "epochs": [None] * expert_count,
                        "fallback_sources": [None] * expert_count,
                        "fallback_costs": [None] * expert_count,
                    },
                )
                values["shares"][expert] = units / total
                values["epochs"][expert] = self._plan_value(
                    plan.residency_epochs, index
                )
                values["fallback_sources"][expert] = self._plan_value(
                    plan.fallback_sources, index
                )
                values["fallback_costs"][expert] = self._plan_value(
                    plan.fallback_costs, index
                )
        return {
            content_id: _ActionCandidate(
                tuple(
                    expert
                    for expert, share in enumerate(values["shares"])
                    if share is not None
                ),
                tuple(values["shares"]),
                tuple(values["epochs"]),
                tuple(values["fallback_sources"]),
                tuple(values["fallback_costs"]),
            )
            for content_id, values in staged.items()
        }

    def _index_candidate(self, token: int, logical_content_id: bytes) -> None:
        refs = self._candidate_index.setdefault(logical_content_id, [])
        action = self._actions.get(token)
        if action is not None:
            for prior_token in tuple(refs):
                prior = self._actions.get(prior_token)
                if prior is None or prior.tier != action.tier:
                    continue
                if prior_token > token:
                    action.remaining.discard(logical_content_id)
                    self._maybe_remove_action(token)
                    return
                prior.remaining.discard(logical_content_id)
                self._maybe_remove_action(prior_token)
            refs = self._candidate_index.setdefault(logical_content_id, [])
        if token not in refs:
            refs.append(token)

    def _unindex_candidate(self, token: int, logical_content_id: bytes) -> None:
        refs = self._candidate_index.get(logical_content_id)
        if refs is None:
            return
        kept = [candidate_token for candidate_token in refs if candidate_token != token]
        if kept:
            self._candidate_index[logical_content_id] = kept
        else:
            self._candidate_index.pop(logical_content_id, None)

    def close_applied(
        self,
        token: int,
        logical_content_ids: tuple[bytes, ...],
        release_units: tuple[int, ...],
    ) -> bool:
        selected = self._selected.get(int(token))
        if selected is None:
            return False
        chosen = next(
            plan
            for plan in selected.plans
            if self._expert_indices[plan.expert] == selected.selected_expert
        )
        if (
            chosen.logical_content_ids != tuple(logical_content_ids)
            or chosen.release_units != tuple(release_units)
        ):
            return False

        self._drop_selected(token)
        self._sequence += 1
        terminal = self._terminal_requests.get(selected.request_id)
        self._applied += 1
        if terminal is False:
            return True
        if self._selection_semantics == "legacy_only":
            action = _LegacyAppliedDecision(
                selected.tier,
                selected.plans,
                tuple(set(plan.logical_content_ids) for plan in selected.plans),
                self._sequence,
            )
            if terminal is True:
                self._publish_legacy_action(int(token), action)
            else:
                self._legacy_applied_by_request.setdefault(
                    selected.request_id, []
                ).append((int(token), action))
            return True
        candidates = self._action_candidates(selected.plans)
        action = _AppliedDecision(
            selected.request_id,
            selected.tier,
            selected.plans,
            selected.participants,
            selected.selected_expert,
            (
                "recovery_cost_v2"
                if self._loss_semantics == "physical_hit_cost_v3"
                and self._uses_optional_recovery_expert()
                and frozenset(selected.participants)
                == frozenset(
                    self._expert_indices[expert]
                    for expert in REGRET2_EXPERTS
                )
                else self._loss_semantics
            ),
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
        return True

    def _remove_legacy_action(self, token: int) -> None:
        action = self._legacy_open.pop(int(token), None)
        if action is None:
            return
        for plan in action.plans:
            expert = self._expert_indices[plan.expert]
            for content_id in plan.logical_content_ids:
                refs = self._legacy_candidate_index.get(content_id)
                if refs is None:
                    continue
                kept = [
                    ref
                    for ref in refs
                    if ref.token != int(token) or ref.expert != expert
                ]
                if kept:
                    self._legacy_candidate_index[content_id] = kept
                else:
                    self._legacy_candidate_index.pop(content_id, None)

    def _publish_legacy_action(
        self, token: int, action: _LegacyAppliedDecision
    ) -> None:
        self._legacy_open[int(token)] = action
        for plan in action.plans:
            expert = self._expert_indices[plan.expert]
            total = float(plan.total_release_units)
            for content_id, units in zip(
                plan.logical_content_ids, plan.release_units
            ):
                self._legacy_candidate_index.setdefault(content_id, []).append(
                    _LegacyCandidateRef(int(token), expert, units / total)
                )
        while len(self._legacy_open) > self._pending_capacity:
            self._remove_legacy_action(next(iter(self._legacy_open)))

    def _remove_event_from_request(self, event: _AttributionEvent) -> None:
        events = self._feedback_by_request.get(event.request_id)
        if events is None:
            return
        kept = [candidate for candidate in events if candidate is not event]
        if kept:
            self._feedback_by_request[event.request_id] = kept
        else:
            self._feedback_by_request.pop(event.request_id, None)

    def _remove_event_from_action(self, event: _AttributionEvent) -> None:
        events = self._events_by_action.get(event.token)
        if events is None:
            return
        kept = [candidate for candidate in events if candidate is not event]
        if kept:
            self._events_by_action[event.token] = kept
        else:
            self._events_by_action.pop(event.token, None)

    def _remove_action(self, token: int) -> None:
        action = self._actions.pop(int(token), None)
        if action is None:
            return
        for content_id in tuple(action.remaining):
            self._unindex_candidate(int(token), content_id)
        for event in tuple(self._events_by_action.pop(int(token), ())):
            self._remove_event_from_request(event)
        request_tokens = self._actions_by_request.get(action.request_id)
        if request_tokens is not None:
            request_tokens.discard(int(token))
            if not request_tokens:
                self._actions_by_request.pop(action.request_id, None)

    def _maybe_remove_action(self, token: int) -> None:
        action = self._actions.get(int(token))
        if (
            action is not None
            and action.committed
            and not action.remaining
            and action.pending_events == 0
        ):
            self._remove_action(int(token))

    @staticmethod
    def _epoch_matches(
        candidate: _ActionCandidate, epoch: int | None
    ) -> bool:
        return all(
            expected is None or expected == epoch
            for expert, expected in enumerate(candidate.epochs)
            if expert in candidate.experts
        )

    def _recovery_cost_v2_losses(
        self,
        action: _AppliedDecision,
        candidate: _ActionCandidate,
        *,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str | None,
    ) -> _LossAttribution | str | None:
        if not self._epoch_matches(candidate, epoch):
            return "epoch_mismatch"

        losses = [0.0] * len(self._experts)
        selected_in_plan = action.selected_expert in candidate.experts
        if selected_in_plan:
            if cost is None:
                return "missing_cost"
            for expert in candidate.experts:
                share = candidate.shares[expert]
                assert share is not None
                losses[expert] = float(cost) * share
            mode = "overlap" if len(candidate.experts) > 1 else "factual"
            loss_tuple = tuple(losses)
            return _LossAttribution(
                loss_tuple,
                str(source),
                mode,
                (0.0,) * len(self._experts),
                loss_tuple,
            )

        observed_tier = (
            str(access_tier).lower()
            if access_tier is not None
            else _SOURCE_TIER.get(str(source))
        )
        if observed_tier != action.tier:
            return None
        fallback_sources = {
            candidate.fallback_sources[expert]
            for expert in candidate.experts
        }
        if None in fallback_sources:
            return "missing_source"
        fallback_costs = {
            candidate.fallback_costs[expert]
            for expert in candidate.experts
        }
        if None in fallback_costs:
            return "missing_cost"
        for expert in candidate.experts:
            fallback_cost = candidate.fallback_costs[expert]
            share = candidate.shares[expert]
            assert fallback_cost is not None
            assert share is not None
            losses[expert] = float(fallback_cost) * share
        loss_tuple = tuple(losses)
        return _LossAttribution(
            loss_tuple,
            str(next(iter(fallback_sources))),
            "counterfactual",
            (0.0,) * len(self._experts),
            loss_tuple,
        )

    @staticmethod
    def _v3_source_loss(
        source: str | None,
        cost: float | None,
        *,
        share: float,
        action_lambda: float,
    ) -> tuple[float, float, float] | str:
        if source is None:
            return "missing_source"
        normalized_source = str(source).lower()
        if normalized_source == "recompute":
            return share, share, 0.0
        if normalized_source not in _PHYSICAL_SOURCES:
            return "missing_source"
        recovery_cost_loss = (
            0.0 if cost is None else share * action_lambda * float(cost)
        )
        return recovery_cost_loss, 0.0, recovery_cost_loss

    def _physical_hit_cost_v3_losses(
        self,
        action: _AppliedDecision,
        candidate: _ActionCandidate,
        *,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str | None,
    ) -> _LossAttribution | str | None:
        if not self._epoch_matches(candidate, epoch):
            return "epoch_mismatch"
        normalized_source = str(source).lower()
        if normalized_source != "recompute" and normalized_source not in (
            _PHYSICAL_SOURCES
        ):
            return "missing_source"

        losses = [0.0] * len(self._experts)
        physical_miss_losses = [0.0] * len(self._experts)
        recovery_cost_losses = [0.0] * len(self._experts)
        # Candidate shares already sum to one across every complete action.
        # Scaling the tier-cost term by total_release_units a second time made
        # the recovery signal vanish for the large evictions that dominate
        # long-context traces.  Keep a bounded five-percent action-level cost
        # budget and let ``share`` distribute it among candidates.
        action_lambda = 0.05
        selected_in_plan = action.selected_expert in candidate.experts
        if selected_in_plan:
            sources = (normalized_source,) * len(candidate.experts)
            costs = (cost,) * len(candidate.experts)
            mode = "overlap" if len(candidate.experts) > 1 else "factual"
        else:
            observed_tier = (
                str(access_tier).lower()
                if access_tier is not None
                else _SOURCE_TIER.get(normalized_source)
            )
            if observed_tier != action.tier:
                return None
            sources = tuple(
                candidate.fallback_sources[expert]
                for expert in candidate.experts
            )
            costs = tuple(
                candidate.fallback_costs[expert]
                for expert in candidate.experts
            )
            mode = "counterfactual"

        normalized_sources: list[str] = []
        for position, expert in enumerate(candidate.experts):
            share = candidate.shares[expert]
            assert share is not None
            expert_source = sources[position]
            result = self._v3_source_loss(
                expert_source,
                costs[position],
                share=share,
                action_lambda=action_lambda,
            )
            if isinstance(result, str):
                return result
            loss, physical_miss_loss, recovery_cost_loss = result
            losses[expert] = loss
            physical_miss_losses[expert] = physical_miss_loss
            recovery_cost_losses[expert] = recovery_cost_loss
            assert expert_source is not None
            normalized_sources.append(str(expert_source).lower())

        distinct_sources = tuple(dict.fromkeys(normalized_sources))
        attributed_source = (
            distinct_sources[0]
            if len(distinct_sources) == 1
            else "mixed:" + ",".join(distinct_sources)
        )
        return _LossAttribution(
            tuple(losses),
            attributed_source,
            mode,
            tuple(physical_miss_losses),
            tuple(recovery_cost_losses),
        )

    def _losses(
        self,
        action: _AppliedDecision,
        candidate: _ActionCandidate,
        *,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str | None,
    ) -> _LossAttribution | str | None:
        loss_function = (
            self._physical_hit_cost_v3_losses
            if action.loss_semantics == "physical_hit_cost_v3"
            else self._recovery_cost_v2_losses
        )
        return loss_function(
            action,
            candidate,
            source=source,
            cost=cost,
            epoch=epoch,
            access_tier=access_tier,
        )

    def _legacy_losses(
        self,
        action: _AppliedDecision,
        candidate: _ActionCandidate,
        *,
        source: str,
    ) -> tuple[tuple[float, ...], str, str] | None:
        if _SOURCE_DEPTH.get(str(source), 0) <= _TIER_DEPTH[action.tier]:
            return None
        losses = [0.0] * len(self._experts)
        for expert in candidate.experts:
            share = candidate.shares[expert]
            assert share is not None
            losses[expert] = share
        return tuple(losses), str(source), "legacy"

    def _stage_access(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
        cost: float | None,
        epoch: int | None,
        access_tier: str | None,
        legacy: bool,
    ) -> int:
        logical_content_id = bytes(logical_content_id)
        tokens = tuple(self._candidate_index.pop(logical_content_id, ()))
        staged = 0
        for token in tokens:
            action = self._actions.get(token)
            if action is None or logical_content_id not in action.remaining:
                continue
            if action.request_id == str(request_id):
                self._index_candidate(token, logical_content_id)
                continue
            candidate = action.candidates[logical_content_id]
            legacy_result = None
            baseline_v2_result = None
            if legacy:
                legacy_attribution = self._legacy_losses(
                    action, candidate, source=source
                )
                if self._selection_semantics in {"legacy_v1", "legacy_only"}:
                    legacy_result = legacy_attribution
                    result = None
                elif legacy_attribution is None:
                    result = None
                else:
                    losses, attributed_source, mode = legacy_attribution
                    result = _LossAttribution(
                        losses,
                        attributed_source,
                        mode,
                        (0.0,) * len(self._experts),
                        losses,
                    )
            else:
                result = (
                    None
                    if self._selection_semantics == "legacy_only"
                    else self._losses(
                        action,
                        candidate,
                        source=source,
                        cost=cost,
                        epoch=epoch,
                        access_tier=access_tier,
                    )
                )
                if self._uses_paired_advantage():
                    if action.loss_semantics == "recovery_cost_v2":
                        baseline_v2_result = (
                            result
                            if isinstance(result, _LossAttribution)
                            else None
                        )
                    elif action.loss_semantics == "physical_hit_cost_v3":
                        baseline_v2_result = self._recovery_cost_v2_losses(
                            action,
                            candidate,
                            source=source,
                            cost=cost,
                            epoch=epoch,
                            access_tier=access_tier,
                        )
                if self._selection_semantics in {"legacy_v1", "legacy_only"}:
                    legacy_result = self._legacy_losses(
                        action, candidate, source=source
                    )

            if isinstance(result, str):
                self._censors[result] += 1
                result = None
                active_censored = True
            else:
                active_censored = False
            if isinstance(baseline_v2_result, str):
                self._baseline_v2_censors[baseline_v2_result] += 1
                baseline_v2_result = None
                baseline_v2_censored = True
            else:
                baseline_v2_censored = False

            if (
                result is None
                and baseline_v2_result is None
                and legacy_result is None
                and not active_censored
                and not baseline_v2_censored
            ):
                self._index_candidate(token, logical_content_id)
                continue

            action.remaining.remove(logical_content_id)
            if (
                result is None
                and baseline_v2_result is None
                and legacy_result is None
            ):
                self._maybe_remove_action(token)
                continue

            attribution = result or legacy_result or baseline_v2_result
            assert attribution is not None
            if result is not None:
                attributed_source = result.source
                mode = result.mode
            elif baseline_v2_result is not None:
                attributed_source = baseline_v2_result.source
                mode = baseline_v2_result.mode
            else:
                _, attributed_source, mode = attribution
            self._sequence += 1
            event = _AttributionEvent(
                str(request_id),
                token,
                logical_content_id,
                result.losses if result is not None else None,
                (
                    baseline_v2_result.losses
                    if baseline_v2_result is not None
                    else None
                ),
                (
                    result.physical_miss_losses
                    if result is not None
                    else None
                ),
                (
                    result.recovery_cost_losses
                    if result is not None
                    else None
                ),
                legacy_result[0] if legacy_result is not None else None,
                attributed_source,
                mode,
                self._sequence,
            )
            self._feedback_by_request.setdefault(str(request_id), []).append(event)
            self._events_by_action.setdefault(token, []).append(event)
            action.pending_events += 1
            staged += 1
        return staged

    def observe_access(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
        cost: float | None,
        epoch: int | None = None,
        access_tier: str | None = None,
    ) -> int:
        """Stage one complete-access attribution under feedback-v2 semantics."""

        return self._stage_access(
            str(request_id),
            logical_content_id,
            source=str(source),
            cost=cost,
            epoch=epoch,
            access_tier=access_tier,
            legacy=False,
        )

    def tracks(self, logical_content_id: bytes) -> bool:
        if self._selection_semantics == "legacy_only":
            return bytes(logical_content_id) in self._legacy_candidate_index
        return bytes(logical_content_id) in self._candidate_index

    def _observe_legacy_recall(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
    ) -> int:
        logical_content_id = bytes(logical_content_id)
        refs = self._legacy_candidate_index.pop(logical_content_id, ())
        source_depth = {
            "cpu_primary": 1,
            "ssd_promotion": 2,
            "recompute": 3,
        }.get(str(source), 0)
        retained: list[_LegacyCandidateRef] = []
        staged = 0
        for ref in refs:
            action = self._legacy_open.get(ref.token)
            if (
                action is None
                or logical_content_id not in action.remaining[ref.expert]
            ):
                continue
            if source_depth <= _TIER_DEPTH[action.tier]:
                retained.append(ref)
                continue
            action.remaining[ref.expert].remove(logical_content_id)
            feedback = self._legacy_feedback_by_request.setdefault(
                str(request_id), _LegacyFeedback({}, [])
            )
            losses = feedback.losses_by_tier.setdefault(
                action.tier, [0.0] * len(self._experts)
            )
            losses[ref.expert] += ref.share
            self._sequence += 1
            feedback.events.append(
                _LegacyFeedbackEvent(
                    str(source), ref.share, self._sequence - action.applied_seq
                )
            )
            staged += 1
            if not any(action.remaining):
                self._remove_legacy_action(ref.token)
        retained = [
            ref
            for ref in retained
            if (
                (action := self._legacy_open.get(ref.token)) is not None
                and logical_content_id in action.remaining[ref.expert]
            )
        ]
        if retained:
            self._legacy_candidate_index[logical_content_id] = retained
        return staged

    def observe_recall(
        self,
        request_id: str,
        logical_content_id: bytes,
        *,
        source: str,
        cost: float | None | object = _UNSET_COST,
        epoch: int | None = None,
        access_tier: str | None = None,
    ) -> int:
        """Compatibility entry point; explicit ``cost`` selects v2 semantics."""

        if cost is _UNSET_COST:
            if self._selection_semantics == "legacy_only":
                return self._observe_legacy_recall(
                    str(request_id),
                    logical_content_id,
                    source=str(source),
                )
            return self._stage_access(
                str(request_id),
                logical_content_id,
                source=str(source),
                cost=None,
                epoch=epoch,
                access_tier=access_tier,
                legacy=True,
            )
        return self.observe_access(
            str(request_id),
            logical_content_id,
            source=str(source),
            cost=cost if cost is None else float(cost),
            epoch=epoch,
            access_tier=access_tier,
        )

    def _commit_events(self, events: tuple[_AttributionEvent, ...]) -> int:
        if not events:
            return 0
        committed: list[tuple[_AttributionEvent, _AppliedDecision]] = []
        for event in events:
            action = self._actions.get(event.token)
            if action is None or not action.committed or not event.clean:
                return 0
            committed.append((event, action))

        active_losses_by_tier = [
            [0.0] * len(self._experts) for _tier in self._tiers
        ]
        active_participants_by_tier: list[set[int]] = [
            set() for _tier in self._tiers
        ]
        feedback_tier_updates = [False] * len(self._tiers)
        active_tier_updates = [False] * len(self._tiers)
        paired_deltas = [
            dict.fromkeys(self._paired_advantages[tier], 0.0)
            for tier in self._tiers
        ]
        paired_updates = [set[str]() for _tier in self._tiers]
        paired_selection = self._uses_paired_advantage()
        pair_specs: dict[str, tuple[int, int, str]] = {}
        if paired_selection:
            lru = self._expert_indices[REGRET2_EXPERTS[0]]
            reuse = self._expert_indices[REGRET2_EXPERTS[1]]
            pair_specs[_BASE_V2_REUSE_OVER_LRU] = (
                lru,
                reuse,
                "baseline_v2",
            )
            erc = self._expert_indices.get(REGRET2_THIRD_EXPERT)
            if erc is not None:
                pair_specs[_ERC_ACTIVE_OVER_LRU] = (lru, erc, "active")
                pair_specs[_ERC_ACTIVE_OVER_REUSE] = (
                    reuse,
                    erc,
                    "active",
                )
        for event, action in committed:
            tier_index = _TIER_DEPTH[action.tier]
            if event.active_losses is not None:
                active_participants_by_tier[tier_index].update(
                    action.participants
                )
                for expert, loss in enumerate(event.active_losses):
                    active_losses_by_tier[tier_index][expert] += loss
                active_tier_updates[tier_index] = True
                feedback_tier_updates[tier_index] = True
            if paired_selection:
                candidate_experts = action.candidates[
                    event.logical_content_id
                ].experts
                for pair_name in paired_deltas[tier_index]:
                    first, second, channel = pair_specs[pair_name]
                    if not {first, second}.issubset(action.participants):
                        continue
                    losses = (
                        event.baseline_v2_losses
                        if channel == "baseline_v2"
                        else event.active_losses
                    )
                    if losses is None or not (
                        first in candidate_experts
                        or second in candidate_experts
                    ):
                        continue
                    paired_deltas[tier_index][pair_name] += (
                        losses[first] - losses[second]
                    )
                    paired_updates[tier_index].add(pair_name)
            if event.legacy_losses is not None:
                feedback_tier_updates[tier_index] = True
                totals = self._legacy_pending_losses.setdefault(
                    event.request_id, {}
                ).setdefault(
                    action.tier, [0.0] * len(self._experts)
                )
                for expert, loss in enumerate(event.legacy_losses):
                    totals[expert] += loss

        for tier, state in self._tiers.items():
            tier_index = _TIER_DEPTH[tier]
            if active_tier_updates[tier_index]:
                for expert in active_participants_by_tier[tier_index]:
                    loss = active_losses_by_tier[tier_index][expert]
                    state.scores[expert] = (
                        state.scores[expert] * self.decay - loss
                    )
                    state.clean_feedback_counts[expert] += 1
                state.feedback_updates += 1
            for pair_name in paired_updates[tier_index]:
                self._paired_advantages[tier][pair_name] = (
                    self.decay
                    * self._paired_advantages[tier][pair_name]
                    + paired_deltas[tier_index][pair_name]
                )
                self._paired_advantage_updates[tier][pair_name] += 1
        updates = sum(feedback_tier_updates)

        for event, action in committed:
            losses = event.active_losses or event.legacy_losses
            if losses is not None:
                self._attribution_events += 1
                self._applied_loss_semantic_counts[action.loss_semantics] += 1
                self._attribution_modes[event.mode] += 1
                self._attribution_sources[event.source] = (
                    self._attribution_sources.get(event.source, 0) + 1
                )
                self._feedback_delays.append(
                    event.observed_seq - action.applied_seq
                )
                event_cost = max(losses)
                prior_cost = self._cost_emas.get(event.source)
                self._cost_emas[event.source] = (
                    event_cost
                    if prior_cost is None
                    else 0.8 * prior_cost + 0.2 * event_cost
                )
                if event.physical_miss_losses is not None:
                    self._physical_miss_loss += sum(
                        event.physical_miss_losses
                    )
                if event.recovery_cost_losses is not None:
                    self._recovery_cost_loss += sum(
                        event.recovery_cost_losses
                    )
            action.pending_events -= 1
            self._remove_event_from_request(event)
            self._remove_event_from_action(event)
            self._maybe_remove_action(event.token)
        return updates

    def _drain_legacy_requests(self) -> None:
        while self._legacy_clean_requests:
            request_id = next(iter(self._legacy_clean_requests))
            if request_id in self._feedback_by_request:
                return
            losses_by_tier = self._legacy_pending_losses.pop(request_id, {})
            for tier, state in self._selection_tiers.items():
                losses = losses_by_tier.get(
                    tier, [0.0] * len(self._experts)
                )
                for expert, loss in enumerate(losses):
                    state.scores[expert] = (
                        state.scores[expert] * self.decay - loss
                    )
                if any(losses):
                    state.feedback_updates += 1
            self._legacy_clean_requests.pop(request_id)

    def _commit_action(self, token: int) -> tuple[int, int]:
        action = self._actions.get(int(token))
        if action is None or action.committed:
            return 0, 0
        action.committed = True
        clean_requests: list[str] = []
        for event in self._events_by_action.get(int(token), ()):
            if event.clean and event.request_id not in clean_requests:
                clean_requests.append(event.request_id)
        updates = sum(
            self._commit_events(
                tuple(self._feedback_by_request.get(request_id, ()))
            )
            for request_id in clean_requests
        )
        self._maybe_remove_action(int(token))
        return 1, updates

    def _abort_feedback(self, request_id: str) -> None:
        events = tuple(self._feedback_by_request.pop(request_id, ()))
        self._feedback_aborts_rearmed += len(events)
        for event in events:
            action = self._actions.get(event.token)
            self._remove_event_from_action(event)
            if action is None:
                continue
            action.pending_events -= 1
            action.remaining.add(event.logical_content_id)
            self._index_candidate(event.token, event.logical_content_id)

    def _clean_feedback(self, request_id: str) -> int:
        events = tuple(self._feedback_by_request.get(request_id, ()))
        for event in events:
            event.clean = True
        return self._commit_events(events)

    def _finish_legacy_request(
        self, request_id: str, *, commit_allowed: bool
    ) -> Regret2Commit:
        feedback = self._legacy_feedback_by_request.pop(
            request_id, _LegacyFeedback({}, [])
        )
        published = 0
        updates = 0
        if commit_allowed:
            for tier, state in self._selection_tiers.items():
                losses = feedback.losses_by_tier.get(
                    tier, [0.0] * len(self._experts)
                )
                for expert, loss in enumerate(losses):
                    state.scores[expert] = (
                        state.scores[expert] * self.decay - loss
                    )
                if any(losses):
                    state.feedback_updates += 1
                    updates += 1
            for event in feedback.events:
                self._attribution_events += 1
                self._attribution_modes["legacy"] += 1
                self._attribution_sources[event.source] = (
                    self._attribution_sources.get(event.source, 0) + 1
                )
                self._feedback_delays.append(event.delay)
                prior_cost = self._cost_emas.get(event.source)
                self._cost_emas[event.source] = (
                    event.share
                    if prior_cost is None
                    else 0.8 * prior_cost + 0.2 * event.share
                )
            for token, action in self._legacy_applied_by_request.pop(
                request_id, ()
            ):
                self._publish_legacy_action(token, action)
                published += 1
            self._clean_commits += 1
        else:
            self._legacy_applied_by_request.pop(request_id, None)
            for token in tuple(self._selected_by_request.get(request_id, ())):
                self._drop_selected(token)
            self._aborts += 1
        return Regret2Commit(bool(commit_allowed), published, updates)

    def _trim_terminal_requests(self) -> None:
        while len(self._terminal_requests) > self._pending_capacity:
            expired = next(
                (
                    request_id
                    for request_id in self._terminal_requests
                    if request_id not in self._selected_by_request
                    and request_id not in self._actions_by_request
                    and request_id not in self._feedback_by_request
                    and request_id not in self._legacy_clean_requests
                    and request_id not in self._legacy_applied_by_request
                    and request_id not in self._legacy_feedback_by_request
                ),
                None,
            )
            if expired is None:
                return
            self._terminal_requests.pop(expired, None)
            self._terminal_capacity_evictions += 1

    def finish_request(
        self, request_id: str, *, commit_allowed: bool
    ) -> Regret2Commit:
        request_id = str(request_id)
        prior = self._terminal_requests.get(request_id)
        if prior is not None:
            return Regret2Commit(prior, 0, 0)
        self._terminal_requests[request_id] = bool(commit_allowed)

        if self._selection_semantics == "legacy_only":
            result = self._finish_legacy_request(
                request_id, commit_allowed=bool(commit_allowed)
            )
            self._trim_terminal_requests()
            return result

        published = 0
        updates = 0
        if commit_allowed:
            if self._selection_semantics in {"legacy_v1", "legacy_only"}:
                self._legacy_clean_requests[request_id] = None
            for token in tuple(self._actions_by_request.get(request_id, ())):
                action_published, action_updates = self._commit_action(token)
                published += action_published
                updates += action_updates
            updates += self._clean_feedback(request_id)
            self._drain_legacy_requests()
            self._clean_commits += 1
        else:
            clean_feedback_requests: list[str] = []
            for token in tuple(self._actions_by_request.get(request_id, ())):
                for event in self._events_by_action.get(token, ()):
                    if (
                        event.clean
                        and event.request_id not in clean_feedback_requests
                    ):
                        clean_feedback_requests.append(event.request_id)
                self._remove_action(token)
            for feedback_request_id in clean_feedback_requests:
                updates += self._commit_events(
                    tuple(
                        self._feedback_by_request.get(feedback_request_id, ())
                    )
                )
            self._abort_feedback(request_id)
            for token in tuple(self._selected_by_request.get(request_id, ())):
                self._drop_selected(token)
            self._drain_legacy_requests()
            self._aborts += 1
        self._trim_terminal_requests()
        return Regret2Commit(bool(commit_allowed), published, updates)

    def reset(self) -> None:
        if self._selection_semantics == "legacy_only":
            pending_actions = sum(
                len(actions)
                for actions in self._legacy_applied_by_request.values()
            ) + len(self._legacy_open)
            pending_feedback = sum(
                len(feedback.events)
                for feedback in self._legacy_feedback_by_request.values()
            )
        else:
            pending_actions = len(self._actions)
            pending_feedback = sum(
                len(events) for events in self._feedback_by_request.values()
            )
        reset_censors = (
            self._censors["reset"]
            + len(self._selected)
            + pending_actions
            + pending_feedback
        )
        pending_capacity = self._pending_capacity
        selection_semantics = self._selection_semantics
        loss_semantics = self._loss_semantics
        experts = self._experts
        third_expert_prior = self._third_expert_prior
        # Tokens may outlive reset in asynchronous GPU/SSD callbacks.  Keep
        # the allocator monotonic so a stale callback can never close a new
        # decision that happens to reuse the same integer token.
        next_token = self._next_token
        self.__init__(
            pending_capacity=pending_capacity,
            selection_semantics=selection_semantics,
            loss_semantics=loss_semantics,
            experts=experts,
            third_expert_prior=third_expert_prior,
        )
        self._next_token = next_token
        self._censors["reset"] = reset_censors

    def _tier_summary(
        self, tiers: dict[str, _TierState]
    ) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for tier, state in tiers.items():
            weights = self._weights(tier, tiers)
            third_expert = self._expert_indices.get(REGRET2_THIRD_EXPERT)
            effective_third_expert_penalty = (
                self._effective_prior_penalty(state, third_expert)
                if third_expert is not None
                else 0.0
            )
            smooth_currents = (
                (self._all_experts, state.currents),
                *tuple(sorted(state.subset_currents.items())),
            )
            summary[tier] = {
                "scores": tuple(state.scores),
                "weights": weights,
                "currents": tuple(state.currents),
                "selections": tuple(state.selections),
                "clean_feedback_counts": tuple(state.clean_feedback_counts),
                "scores_by_expert": dict(zip(self._experts, state.scores)),
                "weights_by_expert": dict(zip(self._experts, weights)),
                "currents_by_expert": dict(zip(self._experts, state.currents)),
                "selections_by_expert": dict(
                    zip(self._experts, state.selections)
                ),
                "clean_feedback_counts_by_expert": dict(
                    zip(self._experts, state.clean_feedback_counts)
                ),
                "third_expert_effective_penalty": (
                    effective_third_expert_penalty
                ),
                "third_gate_currents": tuple(state.third_gate_currents),
                "smooth_currents_by_participants": tuple(
                    {
                        "experts": tuple(
                            self._experts[expert] for expert in participants
                        ),
                        "currents_by_expert": {
                            self._experts[expert]: currents[position]
                            for position, expert in enumerate(participants)
                        },
                    }
                    for participants, currents in smooth_currents
                ),
                "feedback_updates": state.feedback_updates,
                "paired_advantage_budget": dict(
                    self._paired_advantages[tier]
                ),
                "paired_advantage_updates": dict(
                    self._paired_advantage_updates[tier]
                ),
            }
        return summary

    def state_summary(self) -> dict[str, Any]:
        if self._selection_semantics == "legacy_only":
            provisional_actions = sum(
                len(actions)
                for actions in self._legacy_applied_by_request.values()
            )
            committed_actions = len(self._legacy_open)
            open_decisions = len(self._legacy_open)
            candidate_index = self._legacy_candidate_index
            pending_feedback = sum(
                len(feedback.events)
                for feedback in self._legacy_feedback_by_request.values()
            )
        else:
            provisional_actions = sum(
                not action.committed for action in self._actions.values()
            )
            committed_actions = len(self._actions) - provisional_actions
            open_decisions = len(self._actions)
            candidate_index = self._candidate_index
            pending_feedback = sum(
                len(events) for events in self._feedback_by_request.values()
            )
        delay_count = len(self._feedback_delays)
        selection_tiers = self._tier_summary(self._selection_tiers)
        feedback_tiers = self._tier_summary(self._tiers)
        applied_semantics = tuple(
            semantics
            for semantics, count in self._applied_loss_semantic_counts.items()
            if count
        )
        effective_loss_semantics = (
            self._loss_semantics
            if not applied_semantics
            else applied_semantics[0]
            if len(applied_semantics) == 1
            else "mixed"
        )
        return {
            "policy_id": self.policy_id,
            "eta": self.eta,
            "decay": self.decay,
            "third_expert_prior": self._third_expert_prior,
            "paired_advantage_rule": {
                "enabled": self._uses_paired_advantage(),
                "requires_lru_participant": True,
                "update": "decay*B+sum(loss_first-loss_second)",
                "takeover_threshold": _PAIRED_TAKEOVER_THRESHOLD,
                "strict_takeover": True,
                "sleeping_experts": True,
            },
            "experts": self._experts,
            "online_roster": self._experts,
            "feedback_semantics": (
                "transactional-mixed"
                if effective_loss_semantics == "mixed"
                else
                "transactional-physical-hit-cost-v3"
                if effective_loss_semantics == "physical_hit_cost_v3"
                else "transactional-cost-aware-v2"
            ),
            "selection_semantics": self._selection_semantics,
            "loss_semantics": effective_loss_semantics,
            "configured_loss_semantics": self._loss_semantics,
            "applied_loss_semantic_counts": dict(
                self._applied_loss_semantic_counts
            ),
            "physical_miss_loss": self._physical_miss_loss,
            "recovery_cost_loss": self._recovery_cost_loss,
            "experts_by_tier": {
                tier: self._experts for tier in self._tiers
            },
            "pending_capacity": self._pending_capacity,
            "tiers": selection_tiers,
            "selection_tiers": selection_tiers,
            "feedback_tiers": feedback_tiers,
            "arbitrations": self._arbitrations,
            "disagreements": self._disagreements,
            "applied": self._applied,
            "clean_commits": self._clean_commits,
            "aborts": self._aborts,
            "attribution_events": self._attribution_events,
            "attribution_modes": dict(self._attribution_modes),
            "attribution_sources": dict(self._attribution_sources),
            "feedback_aborts_rearmed": self._feedback_aborts_rearmed,
            "feedback_delay": {
                "count": delay_count,
                "mean": (
                    sum(self._feedback_delays) / delay_count
                    if delay_count
                    else None
                ),
                "max": max(self._feedback_delays) if delay_count else None,
            },
            "normalized_cost_emas": dict(self._cost_emas),
            "censors": dict(self._censors),
            **(
                {"baseline_v2_censors": dict(self._baseline_v2_censors)}
                if self._loss_semantics == "physical_hit_cost_v3"
                and self._uses_optional_recovery_expert()
                else {}
            ),
            "censored_attributions": sum(self._censors.values()),
            "capacity_censors": self._censors["capacity"],
            "reset_censors": self._censors["reset"],
            "terminal_capacity_evictions": self._terminal_capacity_evictions,
            "selected_pending": len(self._selected),
            "applied_pending_clean": provisional_actions,
            "provisional_actions": provisional_actions,
            "committed_actions": committed_actions,
            "open_decisions": open_decisions,
            "candidate_index_entries": len(candidate_index),
            "candidate_refs": sum(
                len(refs) for refs in candidate_index.values()
            ),
            "feedback_pending": pending_feedback,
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
