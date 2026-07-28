"""SAVER online policy engine for coordinated store/load/evict decisions."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable

from src.saver.storage.base import Tier

from .admission import AdmissionDecision, AdmissionSignals, SAVERAdmissionPolicy


@dataclass(frozen=True)
class PolicySignals:
    key: str = ""
    token_start: int = 0
    token_count: int = 0
    access_count: int = 0
    reuse_count: int = 0
    request_seen_count: int = 0
    recency_steps: int = 0
    is_complete: bool = False
    active_request_count: int = 0
    shared_prefix_degree: int = 0
    dependent_count: int = 0
    ref_count: int = 0
    cpu_resident: bool = False
    ssd_resident: bool = False
    ssd_backing_state: str = "unavailable"
    ghost_hit: bool = False
    cpu_pressure: float | None = None
    gpu_pressure: float | None = None
    ssd_pressure: float | None = None
    recompute_cost_us: float | None = None
    load_cost_us: float | None = None
    pending_ssd_jobs: int | None = None
    pending_ssd_read_jobs: int | None = None
    pending_ssd_write_jobs: int | None = None
    pending_ssd_write_bytes: int | None = None
    max_pending_ssd_write_jobs: int | None = None
    max_pending_ssd_write_bytes: int | None = None
    ssd_store_cost_us: float | None = None
    apc_tokens: int | None = None
    last_action: str = ""
    last_action_success: bool | None = None


@dataclass(frozen=True)
class SAVERDecision:
    action: str
    admit: bool
    target_tier: Tier | None
    score: float
    reason: str
    metadata: dict = field(default_factory=dict)
    backing_tier: Tier | None = None


@dataclass
class _ActionOutcomeStats:
    successes: int = 0
    failures: int = 0
    resource_skips: int = 0
    decayed_successes: float = 0.0
    decayed_failures: float = 0.0
    decayed_resource_skips: float = 0.0

    @property
    def samples(self) -> int:
        return self.successes + self.failures + self.resource_skips

    @property
    def adverse_rate(self) -> float:
        if self.samples <= 0:
            return 0.0
        return (self.failures + self.resource_skips) / self.samples

    @property
    def decayed_samples(self) -> float:
        return (
            self.decayed_successes
            + self.decayed_failures
            + self.decayed_resource_skips
        )

    @property
    def decayed_adverse_rate(self) -> float:
        if self.decayed_samples <= 0.0:
            return 0.0
        return (
            self.decayed_failures + self.decayed_resource_skips
        ) / self.decayed_samples

    def observe(
        self,
        *,
        success: bool,
        resource_skipped: bool,
        decay: float,
    ) -> None:
        self.decayed_successes *= decay
        self.decayed_failures *= decay
        self.decayed_resource_skips *= decay
        if resource_skipped:
            self.resource_skips += 1
            self.decayed_resource_skips += 1.0
        elif success:
            self.successes += 1
            self.decayed_successes += 1.0
        else:
            self.failures += 1
            self.decayed_failures += 1.0


class SAVERPolicyEngine:
    """Small online learner that keeps SAVER decisions coordinated.

    This is intentionally lightweight. It provides the stable policy API for
    v2 while leaving room for later FTRL/EG replacement using the same methods.
    """

    def __init__(
        self,
        admission: SAVERAdmissionPolicy | None = None,
        *,
        max_key_history: int = 64_000,
        outcome_min_samples: int = 4,
        failure_cost_scale: float = 1.0,
        outcome_decay: float = 0.95,
        failure_prior_rate: float = 0.25,
        reuse_half_life_steps: float = 64.0,
    ) -> None:
        if max_key_history <= 0:
            raise ValueError("max_key_history must be positive")
        if outcome_min_samples <= 0:
            raise ValueError("outcome_min_samples must be positive")
        if not math.isfinite(failure_cost_scale) or failure_cost_scale < 0.0:
            raise ValueError("failure_cost_scale must be finite and non-negative")
        if not math.isfinite(outcome_decay) or not 0.0 < outcome_decay <= 1.0:
            raise ValueError("outcome_decay must be finite and in (0, 1]")
        if (
            not math.isfinite(failure_prior_rate)
            or not 0.0 <= failure_prior_rate <= 1.0
        ):
            raise ValueError("failure_prior_rate must be finite and in [0, 1]")
        if (
            not math.isfinite(reuse_half_life_steps)
            or reuse_half_life_steps <= 0.0
        ):
            raise ValueError("reuse_half_life_steps must be finite and positive")
        self.admission = admission or SAVERAdmissionPolicy()
        self.max_key_history = int(max_key_history)
        self.outcome_min_samples = int(outcome_min_samples)
        self.failure_cost_scale = float(failure_cost_scale)
        self.outcome_decay = float(outcome_decay)
        self.failure_prior_rate = float(failure_prior_rate)
        self.reuse_half_life_steps = float(reuse_half_life_steps)
        self._reuse_hits: OrderedDict[str, int] = OrderedDict()
        self._ghost_hits: OrderedDict[str, float] = OrderedDict()
        self._action_outcomes = {
            "load": _ActionOutcomeStats(),
            "store": _ActionOutcomeStats(),
        }
        self._action_weights = {
            "load": 1.0,
            "recompute": 1.0,
            "keep_cpu": 1.0,
            "demote_ssd": 1.0,
            "drop": 1.0,
        }

    def decide_store(self, signals: PolicySignals) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission_signals = self._to_admission(signals, reuse_probability)
        admission = self.admission.decide_store(admission_signals)
        return self._decision(
            "store",
            admission,
            reuse_probability,
            reuse_probability,
            signals,
            admission_signals,
        )

    def decide_load(self, signals: PolicySignals, *, saved_tokens: int) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission_signals = self._to_admission(
            signals,
            reuse_probability,
            saved_tokens=saved_tokens,
        )
        admission = self.admission.decide_load(admission_signals)
        utility = self.admission.load_utility_us(admission_signals)
        score = (
            utility
            if utility is not None
            else self._weighted_margin("load", "recompute", signals)
        )
        return self._decision(
            "load",
            admission,
            score,
            reuse_probability,
            signals,
            admission_signals,
        )

    def decide_backing(
        self, signals: PolicySignals, *, saved_tokens: int
    ) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission_signals = self._to_admission(
            signals,
            reuse_probability,
            saved_tokens=saved_tokens,
        )
        admission = self.admission.decide_backing(admission_signals)
        utility = self.admission.backing_utility_us(admission_signals)
        return self._decision(
            "backing",
            admission,
            (
                utility
                if utility is not None
                else self._weighted_margin("demote_ssd", "drop", signals)
            ),
            reuse_probability,
            signals,
            admission_signals,
        )

    def rank_eviction_candidates(self, candidates: Iterable[PolicySignals]) -> list[PolicySignals]:
        return sorted(candidates, key=self.eviction_score, reverse=True)

    def eviction_score(self, signals: PolicySignals) -> float:
        reuse = self.predict_reuse(signals)
        age = math.log1p(max(0, signals.recency_steps))
        pressure = max(signals.cpu_pressure or 0.0, signals.gpu_pressure or 0.0)
        size_penalty = math.log1p(max(1, signals.token_count))
        sharing_bonus = math.log1p(max(0, signals.shared_prefix_degree))
        return age + pressure + 0.2 * size_penalty - 2.0 * reuse - 0.5 * sharing_bonus

    def record_feedback(
        self,
        key: str,
        *,
        reused: bool = False,
        ghost_hit: bool = False,
        ghost_feedback_weight: float = 1.0,
    ) -> None:
        if reused:
            self._increment_key_counter(self._reuse_hits, key)
            self._update_weight("load", reward=1.0)
            self._update_weight("keep_cpu", reward=0.5)
        if ghost_hit:
            weight = (
                float(ghost_feedback_weight)
                if isinstance(ghost_feedback_weight, (int, float))
                and not isinstance(ghost_feedback_weight, bool)
                and math.isfinite(float(ghost_feedback_weight))
                else 0.0
            )
            weight = max(0.0, min(1.0, weight))
            if weight > 0.0:
                self._increment_key_counter(
                    self._ghost_hits,
                    key,
                    amount=weight,
                )
                # GhostTracker has already decided whether this physical
                # recall carries usable blame.  Do not manufacture a policy
                # update for zero-weight recalls, and preserve the strength
                # of partial feedback instead of treating it as a full hit.
                self._update_weight("drop", reward=-1.0 * weight)
                self._update_weight("demote_ssd", reward=0.5 * weight)

    def record_action_outcome(
        self,
        action: str,
        *,
        success: bool,
        resource_skipped: bool = False,
    ) -> None:
        """Learn reliability from a completed physical store/load action.

        Resource skips are kept separate from physical failures, but both
        increase the expected cost after enough observations.  The learned
        penalty can only make a known-cost admission more conservative; it
        never turns missing cost evidence into a fabricated zero.
        """
        if action not in self._action_outcomes:
            raise ValueError("action must be load or store")
        stats = self._action_outcomes[action]
        stats.observe(
            success=success,
            resource_skipped=resource_skipped,
            decay=self.outcome_decay,
        )
        if resource_skipped:
            reward = -0.25
        elif success:
            reward = 0.25
        else:
            reward = -1.0
        if action == "load":
            self._update_weight("load", reward=reward)
            self._update_weight("recompute", reward=-reward)
        else:
            self._update_weight("demote_ssd", reward=reward)
            self._update_weight("drop", reward=-reward)

    def action_outcomes(self) -> dict[str, dict[str, float | int]]:
        return {
            action: {
                "successes": stats.successes,
                "failures": stats.failures,
                "resource_skips": stats.resource_skips,
                "samples": stats.samples,
                "adverse_rate": stats.adverse_rate,
            }
            for action, stats in self._action_outcomes.items()
        }

    def reset_key_history(self) -> None:
        """Drop content-scoped observations while retaining global learning."""
        self._reuse_hits.clear()
        self._ghost_hits.clear()

    def predict_reuse(self, signals: PolicySignals) -> float:
        # Coordinator counters and engine feedback describe the same observed
        # accesses.  Use the larger view instead of double-counting each event.
        history_decay = math.exp2(
            -max(0, signals.recency_steps) / self.reuse_half_life_steps
        )
        reuse = max(
            self._reuse_hits.get(signals.key, 0),
            signals.reuse_count,
        ) * history_decay
        ghosts = max(
            self._ghost_hits.get(signals.key, 0),
            1 if signals.ghost_hit else 0,
        ) * history_decay
        cost_advantage = 0.0
        recompute_cost_us = self._normalize_cost(signals.recompute_cost_us)
        load_cost_us = self._normalize_cost(signals.load_cost_us)
        if recompute_cost_us is not None and load_cost_us is not None:
            cost_advantage = max(
                0.0,
                recompute_cost_us - load_cost_us,
            )
        z = (
            -1.6
            + 0.55 * math.log1p(reuse)
            + 0.35 * math.log1p(max(0, signals.shared_prefix_degree))
            + 0.45 * ghosts
            - 0.03 * max(0, signals.recency_steps)
            + 0.0008 * cost_advantage
        )
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def weights(self) -> dict[str, float]:
        total = sum(self._action_weights.values()) or 1.0
        return {key: value / total for key, value in self._action_weights.items()}

    def _decision(
        self,
        action: str,
        admission: AdmissionDecision,
        score: float,
        reuse_probability: float,
        signals: PolicySignals,
        admission_signals: AdmissionSignals,
    ) -> SAVERDecision:
        reason, metadata = self._decision_explanation(
            action,
            admission,
            signals,
            admission_signals,
            reuse_probability,
        )
        return SAVERDecision(
            action,
            admission.admit,
            admission.target_tier,
            score,
            reason,
            metadata,
            backing_tier=(
                Tier.SSD if action == "store" and admission.admit else None
            ),
        )

    def _to_admission(
        self,
        signals: PolicySignals,
        reuse_probability: float,
        *,
        saved_tokens: int | None = None,
    ) -> AdmissionSignals:
        tokens = saved_tokens if saved_tokens is not None else signals.token_count
        recompute_cost_us = self._normalize_cost(signals.recompute_cost_us)
        load_cost_us = self._normalize_cost(signals.load_cost_us)
        store_cost_us = self._normalize_cost(signals.ssd_store_cost_us)
        return AdmissionSignals(
            token_start=signals.token_start,
            token_count=signals.token_count,
            saved_tokens=tokens,
            request_seen_count=signals.request_seen_count,
            reuse_count=signals.reuse_count,
            reuse_probability=reuse_probability,
            recompute_cost_us=recompute_cost_us,
            load_cost_us=self._outcome_adjusted_cost(
                "load", load_cost_us
            ),
            ssd_store_cost_us=self._outcome_adjusted_cost(
                "store", store_cost_us
            ),
            cpu_pressure=signals.cpu_pressure,
            gpu_pressure=signals.gpu_pressure,
            ssd_pressure=signals.ssd_pressure,
            pending_ssd_jobs=signals.pending_ssd_jobs,
            pending_ssd_read_jobs=signals.pending_ssd_read_jobs,
            pending_ssd_write_jobs=signals.pending_ssd_write_jobs,
            pending_ssd_write_bytes=signals.pending_ssd_write_bytes,
            max_pending_ssd_write_jobs=signals.max_pending_ssd_write_jobs,
            max_pending_ssd_write_bytes=signals.max_pending_ssd_write_bytes,
            apc_tokens=signals.apc_tokens,
        )

    def _decision_explanation(
        self,
        action: str,
        admission: AdmissionDecision,
        signals: PolicySignals,
        effective: AdmissionSignals,
        reuse_probability: float,
    ) -> tuple[str, dict[str, object]]:
        raw_costs = {
            "recompute_cost_us": self._normalize_cost(signals.recompute_cost_us),
            "load_cost_us": self._normalize_cost(signals.load_cost_us),
            "ssd_store_cost_us": self._normalize_cost(
                signals.ssd_store_cost_us
            ),
        }
        effective_costs = {
            "recompute_cost_us": effective.recompute_cost_us,
            "load_cost_us": effective.load_cost_us,
            "ssd_store_cost_us": effective.ssd_store_cost_us,
        }
        relevant_costs = {
            "store": (),
            "load": ("recompute_cost_us", "load_cost_us"),
            "backing": (
                "recompute_cost_us",
                "load_cost_us",
                "ssd_store_cost_us",
            ),
        }[action]
        missing_cost_fields = [
            name for name in relevant_costs if effective_costs[name] is None
        ]
        penalty_actions = {
            "load": ("load",),
            "backing": ("load", "store"),
            "store": (),
        }[action]
        outcome_cost_fields = {
            "load": "load_cost_us",
            "store": "ssd_store_cost_us",
        }
        penalty_applied = any(
            raw_costs[outcome_cost_fields[outcome_action]]
            != effective_costs[outcome_cost_fields[outcome_action]]
            for outcome_action in penalty_actions
        )
        margin_us = self._cost_margin_us(action, effective)
        raw_margin_us = self._cost_margin_us(
            action,
            AdmissionSignals(
                reuse_probability=reuse_probability,
                recompute_cost_us=raw_costs["recompute_cost_us"],
                load_cost_us=raw_costs["load_cost_us"],
                ssd_store_cost_us=raw_costs["ssd_store_cost_us"],
            ),
        )
        reason = admission.reason
        if (
            action == "load"
            and reason == "load_not_cheaper"
            and penalty_applied
            and raw_margin_us is not None
            and raw_margin_us > 0.0
            and margin_us is not None
            and margin_us <= 0.0
        ):
            reason = "load_not_cheaper_after_outcome_penalty"
        elif (
            action == "backing"
            and reason == "backing_not_cheaper"
            and penalty_applied
            and raw_margin_us is not None
            and raw_margin_us > 0.0
            and margin_us is not None
            and margin_us <= 0.0
        ):
            reason = "backing_not_cheaper_after_outcome_penalty"

        explanation_code = self._explanation_code(
            action,
            reason,
            admitted=admission.admit,
            missing_cost_fields=missing_cost_fields,
            effective=effective,
        )
        outcome_stats = {
            outcome_action: {
                "samples": self._action_outcomes[outcome_action].samples,
                "adverse_rate": self._action_outcomes[
                    outcome_action
                ].adverse_rate,
                "decayed_adverse_rate": self._action_outcomes[
                    outcome_action
                ].decayed_adverse_rate,
            }
            for outcome_action in penalty_actions
        }
        return reason, {
            "schema": "saver.policy-decision-explanation.v1",
            "base_reason": admission.reason,
            "explanation_code": explanation_code,
            "reuse_probability": reuse_probability,
            "policy_parameters": {
                "load_margin_us": self.admission.load_margin_us,
                "outcome_min_samples": self.outcome_min_samples,
                "outcome_decay": self.outcome_decay,
                "failure_prior_rate": self.failure_prior_rate,
                "failure_cost_scale": self.failure_cost_scale,
                "reuse_half_life_steps": self.reuse_half_life_steps,
            },
            "raw_costs_us": raw_costs,
            "effective_costs_us": effective_costs,
            "cost_margin_us": margin_us,
            "expected_utility_us": margin_us,
            "missing_cost_fields": missing_cost_fields,
            "outcome_penalty_applied": penalty_applied,
            "cost_confidence": {
                outcome_action: self._cost_confidence(outcome_action)
                for outcome_action in penalty_actions
            },
            "resource_pressure": {
                "ssd_pressure": effective.ssd_pressure,
                "pending_read_jobs": effective.pending_ssd_read_jobs,
                "pending_write_jobs": effective.pending_ssd_write_jobs,
                "pending_write_bytes": effective.pending_ssd_write_bytes,
                "max_pending_write_jobs": (
                    effective.max_pending_ssd_write_jobs
                ),
                "max_pending_write_bytes": (
                    effective.max_pending_ssd_write_bytes
                ),
            },
            "outcome_stats": outcome_stats,
        }

    def _explanation_code(
        self,
        action: str,
        reason: str,
        *,
        admitted: bool,
        missing_cost_fields: list[str],
        effective: AdmissionSignals,
    ) -> str:
        if action == "store" and reason == "cpu_hot_admit":
            if (effective.cpu_pressure or 0.0) >= self.admission.cpu_hot_ratio:
                return "store_admit_cpu_hot_reuse"
            return "store_admit_cpu_capacity"
        if (
            action == "load"
            and reason == "external_kv_beneficial"
            and missing_cost_fields
        ):
            return "load_admit_cost_unknown_fail_open"
        codes = {
            "too_few_tokens": "store_reject_too_few_tokens",
            "first_request_probation_limit": (
                "store_reject_first_request_frontier"
            ),
            "prefix_observation_budget": (
                "store_reject_observation_frontier"
            ),
            "cpu_pressure_demote": (
                "store_admit_cpu_pressure_with_ssd_backing"
            ),
            "cpu_pressure_no_ssd_budget": (
                "store_reject_cpu_pressure_without_ssd_budget"
            ),
            "cpu_pressure_foreground_read_priority": (
                "store_defer_for_foreground_read"
            ),
            "cpu_pressure_write_job_budget": (
                "store_reject_write_job_budget"
            ),
            "cpu_pressure_write_byte_budget": (
                "store_reject_write_byte_budget"
            ),
            "cpu_hot_low_reuse": "store_reject_cpu_hot_low_reuse",
            "no_saved_tokens": "load_reject_no_saved_tokens",
            "apc_already_better": "load_reject_apc_coverage",
            "load_not_cheaper": "load_reject_not_cheaper",
            "load_not_cheaper_after_outcome_penalty": (
                "load_reject_outcome_adjusted_cost"
            ),
            "external_kv_beneficial": "load_admit_cost_beneficial",
            "backing_too_few_tokens": (
                "backing_reject_too_few_tokens"
            ),
            "backing_no_repeat_evidence": (
                "backing_reject_no_repeat_evidence"
            ),
            "backing_no_ssd_budget": "backing_reject_ssd_budget",
            "backing_foreground_read_priority": (
                "backing_defer_for_foreground_read"
            ),
            "backing_write_job_budget": (
                "backing_reject_write_job_budget"
            ),
            "backing_write_byte_budget": (
                "backing_reject_write_byte_budget"
            ),
            "backing_not_cheaper": "backing_reject_not_cheaper",
            "backing_not_cheaper_after_outcome_penalty": (
                "backing_reject_outcome_adjusted_cost"
            ),
            "backing_cost_beneficial": (
                "backing_admit_cost_beneficial"
            ),
            "backing_reuse_evidence": "backing_admit_reuse_evidence",
            "backing_cost_unavailable": (
                "backing_reject_cost_and_reuse_unavailable"
            ),
        }
        disposition = "admit" if admitted else "reject"
        return codes.get(reason, f"{action}_{disposition}_unclassified")

    def _cost_margin_us(
        self,
        action: str,
        signals: AdmissionSignals,
    ) -> float | None:
        if action == "load":
            return self.admission.load_utility_us(signals)
        if action == "backing":
            return self.admission.backing_utility_us(signals)
        return None

    @staticmethod
    def _normalize_cost(cost_us: float | None) -> float | None:
        if (
            cost_us is None
            or isinstance(cost_us, bool)
            or not isinstance(cost_us, (int, float))
        ):
            return None
        normalized = float(cost_us)
        if not math.isfinite(normalized) or normalized < 0.0:
            return None
        return normalized

    def _weighted_margin(
        self, positive: str, negative: str, signals: PolicySignals
    ) -> float:
        weights = self.weights()
        recompute_cost = self._normalize_cost(signals.recompute_cost_us) or 0.0
        load_cost = self._normalize_cost(signals.load_cost_us) or 0.0
        return (
            weights.get(positive, 0.0)
            * recompute_cost
            - weights.get(negative, 0.0)
            * load_cost
        )

    def _update_weight(self, action: str, *, reward: float, eta: float = 0.05) -> None:
        old = self._action_weights.get(action, 1.0)
        self._action_weights[action] = max(0.05, old * math.exp(eta * reward))

    def _increment_key_counter(
        self,
        counters: OrderedDict[str, int] | OrderedDict[str, float],
        key: str,
        *,
        amount: int | float = 1,
    ) -> None:
        counters[key] = counters.get(key, 0) + amount
        counters.move_to_end(key)
        while len(counters) > self.max_key_history:
            counters.popitem(last=False)

    def _outcome_adjusted_cost(
        self,
        action: str,
        cost_us: float | None,
    ) -> float | None:
        if cost_us is None:
            return None
        stats = self._action_outcomes[action]
        if stats.samples <= 0:
            return cost_us
        if stats.samples < self.outcome_min_samples:
            confidence = self._cost_confidence(action)
            risk_rate = (
                confidence * stats.decayed_adverse_rate
                + (1.0 - confidence) * self.failure_prior_rate
            )
        else:
            risk_rate = stats.decayed_adverse_rate
        return cost_us * (
            1.0 + self.failure_cost_scale * risk_rate
        )

    def _cost_confidence(self, action: str) -> float:
        stats = self._action_outcomes[action]
        return min(
            1.0,
            stats.samples / self.outcome_min_samples,
        )
