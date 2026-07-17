"""SAVER online policy engine for coordinated store/load/evict decisions."""

from __future__ import annotations

import math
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


class SAVERPolicyEngine:
    """Small online learner that keeps SAVER decisions coordinated.

    This is intentionally lightweight. It provides the stable policy API for
    v2 while leaving room for later FTRL/EG replacement using the same methods.
    """

    def __init__(self, admission: SAVERAdmissionPolicy | None = None) -> None:
        self.admission = admission or SAVERAdmissionPolicy()
        self._reuse_hits: dict[str, int] = {}
        self._ghost_hits: dict[str, int] = {}
        self._action_weights = {
            "load": 1.0,
            "recompute": 1.0,
            "keep_cpu": 1.0,
            "demote_ssd": 1.0,
            "drop": 1.0,
        }

    def decide_store(self, signals: PolicySignals) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission = self.admission.decide_store(
            self._to_admission(signals, reuse_probability)
        )
        return self._decision("store", admission, reuse_probability)

    def decide_load(self, signals: PolicySignals, *, saved_tokens: int) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission = self.admission.decide_load(
            self._to_admission(signals, reuse_probability, saved_tokens=saved_tokens)
        )
        score = self._weighted_margin("load", "recompute", signals)
        return SAVERDecision(
            "load",
            admission.admit,
            admission.target_tier,
            score,
            admission.reason,
        )

    def decide_backing(
        self, signals: PolicySignals, *, saved_tokens: int
    ) -> SAVERDecision:
        reuse_probability = self.predict_reuse(signals)
        admission = self.admission.decide_backing(
            self._to_admission(signals, reuse_probability, saved_tokens=saved_tokens)
        )
        return SAVERDecision(
            "backing",
            admission.admit,
            admission.target_tier,
            self._weighted_margin("demote_ssd", "drop", signals),
            admission.reason,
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
        self, key: str, *, reused: bool = False, ghost_hit: bool = False
    ) -> None:
        if reused:
            self._reuse_hits[key] = self._reuse_hits.get(key, 0) + 1
            self._update_weight("load", reward=1.0)
            self._update_weight("keep_cpu", reward=0.5)
        if ghost_hit:
            self._ghost_hits[key] = self._ghost_hits.get(key, 0) + 1
            self._update_weight("drop", reward=-1.0)
            self._update_weight("demote_ssd", reward=0.5)

    def predict_reuse(self, signals: PolicySignals) -> float:
        reuse = self._reuse_hits.get(signals.key, 0) + signals.reuse_count
        ghosts = self._ghost_hits.get(signals.key, 0) + (1 if signals.ghost_hit else 0)
        z = (
            -1.6
            + 0.55 * math.log1p(reuse)
            + 0.35 * math.log1p(max(0, signals.shared_prefix_degree))
            + 0.45 * ghosts
            - 0.03 * max(0, signals.recency_steps)
            + 0.0008 * max(
                0.0,
                (signals.recompute_cost_us or 0.0) - (signals.load_cost_us or 0.0),
            )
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
    ) -> SAVERDecision:
        return SAVERDecision(
            action,
            admission.admit,
            admission.target_tier,
            score,
            admission.reason,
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
        return AdmissionSignals(
            token_start=signals.token_start,
            token_count=signals.token_count,
            saved_tokens=tokens,
            request_seen_count=signals.request_seen_count,
            reuse_count=signals.reuse_count,
            reuse_probability=reuse_probability,
            recompute_cost_us=signals.recompute_cost_us,
            load_cost_us=signals.load_cost_us,
            ssd_store_cost_us=signals.ssd_store_cost_us,
            cpu_pressure=signals.cpu_pressure,
            gpu_pressure=signals.gpu_pressure,
            ssd_pressure=signals.ssd_pressure,
            pending_ssd_jobs=signals.pending_ssd_jobs,
            apc_tokens=signals.apc_tokens,
        )

    def _weighted_margin(
        self, positive: str, negative: str, signals: PolicySignals
    ) -> float:
        weights = self.weights()
        return (
            weights.get(positive, 0.0)
            * max(0.0, signals.recompute_cost_us or 0.0)
            - weights.get(negative, 0.0)
            * max(0.0, signals.load_cost_us or 0.0)
        )

    def _update_weight(self, action: str, *, reward: float, eta: float = 0.05) -> None:
        old = self._action_weights.get(action, 1.0)
        self._action_weights[action] = max(0.05, old * math.exp(eta * reward))
