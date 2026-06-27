"""SAVERLoadingPolicy — real-system loading via Proj21LoadingPolicy interface.

Frequency-domain aware + dynamic EG bounds + phase-adaptive margins.
Uses the same should_load() signature as Proj21LoadingPolicy.
"""

from __future__ import annotations

import math
import random
from typing import Any

from src.runtime.proj21_policy import Proj21LoadingPolicy
from src.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase


class SAVERLoadingPolicy(Proj21LoadingPolicy):
    """SAVER adaptive loading policy for the real system.

    Extends Proj21LoadingPolicy with:
    - Per-position-group EG margin learning
    - Dynamic bounds (phase-adaptive)
    - Eviction pressure awareness
    - Cold-start bootstrap
    """

    def __init__(self, coordinator: SAVERCoordinator | None = None,
                 cold_start_steps: int = 150, initial_margin: float = 1.2):
        self.coordinator = coordinator
        self.cold_start_steps = cold_start_steps
        self._total_decisions = 0
        self._bootstrap_phase = True

        # EG per-group state (3 position groups)
        self.layer_w_load = [1.0, 1.0, 1.0]
        self.layer_w_recompute = [1.0, 1.0, 1.0]
        self.layer_margins = [initial_margin] * 3

        self.min_margin = 0.3
        self.max_margin = 5.0
        self.eta = 0.1
        self.exploration_rate = 0.05

        self._load_regret = 0.0
        self._recompute_regret = 0.0
        self._load_count = 0
        self._recompute_count = 0

        # Coordination
        self._eviction_pressure = 0.0
        self._prefetch_pressure = 0.0
        self._workload_phase = None

    def set_coordination_signals(self, **signals) -> None:
        self._eviction_pressure = signals.get("eviction_pressure", 0.0)
        self._prefetch_pressure = signals.get("prefetch_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    # ── Connector feedback API (called by Proj21Connector) ──
    def set_eviction_pressure(self, pressure: float) -> None:
        """Bridge: connector calls this → we route to coordination signals."""
        self._eviction_pressure = pressure

    def on_load_result(self, request_id: str, latency_us: float,
                       was_worth_it: bool) -> None:
        """Feedback from connector after a LOAD decision."""
        if not was_worth_it:
            self._load_regret += 1.0

    def on_recompute_result(self, request_id: str, latency_us: float,
                            was_worth_it: bool) -> None:
        """Feedback from connector after a RECOMPUTE decision."""
        if was_worth_it:
            self._recompute_regret += 1.0

    def should_load(self, hit_tokens: int, total_tokens: int,
                    load_cost_us: float = 0.0, recompute_cost_us: float = 0.0,
                    is_finished: bool = False, is_decode_phase: bool = False,
                    **kwargs) -> bool:
        # Cold-start: always load
        if self._bootstrap_phase and self._total_decisions < self.cold_start_steps:
            self._total_decisions += 1
            if self._total_decisions >= self.cold_start_steps:
                self._bootstrap_phase = False
            return True

        # Determine position group from hit ratio (proxy for prefix vs decode)
        hit_ratio = hit_tokens / max(1, total_tokens)
        group = 0 if hit_ratio > 0.5 else (1 if hit_ratio > 0.2 else 2)

        # Eviction pressure penalty
        pressure_penalty = 1.0 / (1.0 + self._eviction_pressure * 5.0)

        # Group-adaptive margin
        base_margin = self.layer_margins[group]
        # Decode group: more recompute-friendly
        if group == 2:
            base_margin *= 0.8
        elif group == 0:  # prefix group: more load-friendly
            base_margin *= 1.2

        effective_margin = self._apply_dynamic_bounds(base_margin * pressure_penalty)

        costs_unavailable = load_cost_us <= 0 or recompute_cost_us <= 0
        if costs_unavailable:
            decision = True
        else:
            decision = load_cost_us <= recompute_cost_us * effective_margin

        # EG exploration
        boundary = recompute_cost_us * effective_margin
        ratio = load_cost_us / max(1e-6, boundary)
        near_boundary = 0.5 <= ratio <= 2.0
        if not costs_unavailable and near_boundary and random.random() < self.exploration_rate:
            decision = not decision

        self._total_decisions += 1
        if decision:
            self._load_count += 1
        else:
            self._recompute_count += 1

        # Periodic EG update
        if self._total_decisions > 0 and self._total_decisions % 20 == 0:
            self._update_margins()

        return decision

    def _apply_dynamic_bounds(self, margin: float) -> float:
        if self._workload_phase is not None:
            phase_str = str(self._workload_phase)
            if "BURST" in phase_str:
                return max(self.min_margin * 0.8, min(self.max_margin * 0.6, margin))
            elif "IDLE" in phase_str:
                return max(self.min_margin * 0.5, min(self.max_margin * 1.5, margin))
        return max(self.min_margin, min(self.max_margin, margin))

    def _update_margins(self) -> None:
        lr = self._load_regret + 0.01
        rr = self._recompute_regret + 0.01
        for g in range(3):
            self.layer_w_load[g] *= math.exp(-self.eta * lr / 3)
            self.layer_w_recompute[g] *= math.exp(-self.eta * rr / 3)
            total = self.layer_w_load[g] + self.layer_w_recompute[g]
            if total > 0:
                m = self.layer_w_load[g] / max(self.layer_w_recompute[g], 1e-6)
                self.layer_margins[g] = self._apply_dynamic_bounds(m)
        self._load_regret = 0.0
        self._recompute_regret = 0.0
