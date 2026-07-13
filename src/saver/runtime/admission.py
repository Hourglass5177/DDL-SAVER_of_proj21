"""Admission gates for SAVER store/load/demote decisions."""

from __future__ import annotations

from dataclasses import dataclass

from src.saver.storage.base import Tier


@dataclass(frozen=True)
class AdmissionSignals:
    token_count: int = 0
    saved_tokens: int = 0
    reuse_probability: float = 0.0
    recompute_cost_us: float = 0.0
    load_cost_us: float = 0.0
    cpu_pressure: float = 0.0
    gpu_pressure: float = 0.0
    ssd_pressure: float = 0.0
    pending_ssd_jobs: int = 0
    apc_tokens: int = 0


@dataclass(frozen=True)
class AdmissionDecision:
    admit: bool
    target_tier: Tier | None
    reason: str


@dataclass
class SAVERAdmissionPolicy:
    """Conservative admission defaults for single-GPU SAVER-v2."""

    min_store_tokens: int = 16
    min_ssd_saved_tokens: int = 256
    cpu_hot_ratio: float = 0.70
    ssd_demote_ratio: float = 0.85
    max_pending_ssd_jobs: int = 4
    min_reuse_probability: float = 0.15
    load_margin_us: float = 100.0

    def decide_store(self, signals: AdmissionSignals) -> AdmissionDecision:
        if signals.token_count < self.min_store_tokens:
            return AdmissionDecision(False, None, "too_few_tokens")
        if signals.cpu_pressure >= self.ssd_demote_ratio:
            if self._ssd_allowed(signals):
                return AdmissionDecision(True, Tier.SSD, "cpu_pressure_demote")
            return AdmissionDecision(False, None, "cpu_pressure_no_ssd_budget")
        if (
            signals.cpu_pressure >= self.cpu_hot_ratio
            and signals.reuse_probability < self.min_reuse_probability
        ):
            return AdmissionDecision(False, None, "cpu_hot_low_reuse")
        return AdmissionDecision(True, Tier.CPU, "cpu_hot_admit")

    def decide_load(self, signals: AdmissionSignals) -> AdmissionDecision:
        if signals.saved_tokens <= 0:
            return AdmissionDecision(False, None, "no_saved_tokens")
        if signals.apc_tokens >= signals.saved_tokens:
            return AdmissionDecision(False, None, "apc_already_better")
        if signals.load_cost_us and signals.recompute_cost_us:
            if signals.load_cost_us + self.load_margin_us >= signals.recompute_cost_us:
                return AdmissionDecision(False, None, "load_not_cheaper")
        return AdmissionDecision(True, Tier.GPU, "external_kv_beneficial")

    def should_demote_to_ssd(self, signals: AdmissionSignals) -> bool:
        return (
            signals.cpu_pressure >= self.ssd_demote_ratio
            and signals.saved_tokens >= self.min_ssd_saved_tokens
            and signals.reuse_probability >= self.min_reuse_probability
            and self._ssd_allowed(signals)
        )

    def _ssd_allowed(self, signals: AdmissionSignals) -> bool:
        return (
            signals.pending_ssd_jobs < self.max_pending_ssd_jobs
            and signals.ssd_pressure < 0.95
            and signals.saved_tokens >= self.min_ssd_saved_tokens
        )
