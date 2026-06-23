"""SAVERCoordinator — shared state and cross-policy coordination for real system.

Maintains per-layer budget allocation, unified regret aggregation,
workload phase detection, and joint weight adaptation — all working
through the LMCache BaseCachePolicy and Proj21Connector interfaces.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from enum import Enum
from typing import Any

import numpy as np


class WorkloadPhase(Enum):
    BURST = "burst"
    STABLE = "stable"
    IDLE = "idle"


class SAVERCoordinator:
    """Unified coordinator for SAVER policies in the real system.

    Works with CacheEngineKey-based policies (not simulator KVBlock).
    Uses position-based pseudo-layers since CacheEngineKey has no native
    layer_id field.
    """

    def __init__(self, num_layers: int = 28, gpu_block_capacity: int = 128,
                 layer_budget_profile: str = "polykv_decay",
                 joint_lr: float = 0.05, update_interval: int = 50):
        self.num_layers = num_layers
        self.gpu_block_capacity = gpu_block_capacity

        # Per-layer budget (PolyKV-inspired non-uniform)
        self.layer_token_budget: np.ndarray = self._init_layer_budgets(layer_budget_profile)

        # Joint optimization
        self.joint_weights: dict[str, float] = {"ttft": 1.0, "migration": 0.5, "miss": 1.0}
        self._joint_loss_acc: dict[str, float] = {"ttft": 0.0, "migration": 0.0, "miss": 0.0}
        self.joint_lr = joint_lr
        self.update_interval = update_interval
        self._update_counter = 0

        # Regret buffer
        self.regret_buffer: deque[tuple[str, float, int]] = deque(maxlen=100)

        # Phase detection
        self.workload_phase = WorkloadPhase.STABLE
        self._arrival_window: deque[int] = deque(maxlen=20)
        self._eviction_rate_window: deque[float] = deque(maxlen=20)

        # Pressure signals
        self.eviction_pressure = 0.0
        self.loading_pressure = 0.0
        self.prefetch_pressure = 0.0

        # Policy references
        self.eviction: Any = None
        self.loading: Any = None
        self.prefetch: Any = None

    def _init_layer_budgets(self, profile: str) -> np.ndarray:
        budgets = np.ones(self.num_layers)
        if profile == "polykv_decay":
            for i in range(self.num_layers):
                budgets[i] = 2.0 * (0.92 ** i)
        return budgets / budgets.sum()

    def get_layer_blocks_target(self, layer_idx: int) -> int:
        return max(1, int(self.gpu_block_capacity * float(self.layer_token_budget[layer_idx])))

    # ── Registration ──
    def register_eviction(self, policy) -> None: self.eviction = policy
    def register_loading(self, policy) -> None: self.loading = policy
    def register_prefetch(self, policy) -> None: self.prefetch = policy

    # ── Regret recording ──
    def record_eviction_regret(self, regret: float, layer: int = 0) -> None:
        self.regret_buffer.append(("eviction", regret, layer))

    def record_loading_regret(self, regret: float, layer: int = 0) -> None:
        self.regret_buffer.append(("loading", regret, layer))

    def record_prefetch_regret(self, regret: float) -> None:
        self.regret_buffer.append(("prefetch", regret, 0))

    # ── Phase detection ──
    def detect_phase(self, active_count: int) -> None:
        self._arrival_window.append(active_count)
        self._eviction_rate_window.append(self.eviction_pressure)
        if len(self._arrival_window) < 3:
            return
        avg_active = np.mean(list(self._arrival_window))
        med_active = np.median(list(self._arrival_window))
        avg_evict = (np.mean(list(self._eviction_rate_window))
                     if self._eviction_rate_window else 0.0)
        if avg_evict > 0.3 and avg_active > med_active:
            self.workload_phase = WorkloadPhase.BURST
        elif avg_evict < 0.05 and avg_active < 5:
            self.workload_phase = WorkloadPhase.IDLE
        else:
            self.workload_phase = WorkloadPhase.STABLE

    # ── Joint weight update ──
    def step(self) -> None:
        """Called per scheduling step to aggregate regret and update weights."""
        ev = [v for t, v, l in self.regret_buffer if t == "eviction"]
        ld = [v for t, v, l in self.regret_buffer if t == "loading"]
        pf = [v for t, v, l in self.regret_buffer if t == "prefetch"]
        if ev: self._joint_loss_acc["miss"] += sum(ev) / len(ev)
        if ld: self._joint_loss_acc["migration"] += sum(ld) / len(ld)
        if pf: self._joint_loss_acc["ttft"] += sum(pf) / len(pf)
        # Clear buffer to prevent double-counting across steps
        self.regret_buffer.clear()

        self._update_counter += 1
        if self._update_counter >= self.update_interval:
            total = sum(self._joint_loss_acc.values()) or 1e-6
            for dim in self.joint_weights:
                loss_share = self._joint_loss_acc[dim] / total
                self.joint_weights[dim] *= math.exp(-self.joint_lr * (1.0 - loss_share))
            tw = sum(self.joint_weights.values())
            for dim in self.joint_weights: self.joint_weights[dim] /= tw
            for dim in self._joint_loss_acc: self._joint_loss_acc[dim] = 0.0
            self._adapt_layer_budgets()
            self._update_counter = 0

    def _adapt_layer_budgets(self) -> None:
        """Shift budget from low-regret layers to high-regret layers.

        PolyKV-inspired: layers with above-median eviction regret get
        a slightly larger budget, while low-regret layers are shrunk.
        """
        layer_regret: dict[int, float] = defaultdict(float)
        layer_count: dict[int, int] = defaultdict(int)
        for t, v, l in self.regret_buffer:
            if t == "eviction":
                layer_regret[l] += v
                layer_count[l] += 1
        if not layer_regret:
            return
        avg_regret = {l: layer_regret[l] / max(1, layer_count[l]) for l in layer_regret}
        regrets = list(avg_regret.values())
        if not regrets:
            return
        median = float(np.median(regrets))
        adjustment = np.zeros(self.num_layers)
        for l, r in avg_regret.items():
            if r > median * 1.2:
                adjustment[l] = 0.05
            elif r < median * 0.8:
                adjustment[l] = -0.05
        budgets = self.layer_token_budget + adjustment
        budgets = np.clip(budgets, 0.01, None)
        self.layer_token_budget = budgets / budgets.sum()

    # ── Signal sync ──
    def sync_signals(self) -> None:
        signals = dict(eviction_pressure=self.eviction_pressure,
                       loading_pressure=self.loading_pressure,
                       prefetch_pressure=self.prefetch_pressure,
                       workload_phase=self.workload_phase)
        for policy in [self.eviction, self.loading, self.prefetch]:
            if policy and hasattr(policy, 'set_coordination_signals'):
                policy.set_coordination_signals(**signals)

    def get_stats(self) -> dict:
        return {"type": "SAVERCoordinator",
                "workload_phase": self.workload_phase.value,
                "eviction_pressure": round(self.eviction_pressure, 4),
                "loading_pressure": round(self.loading_pressure, 4),
                "prefetch_pressure": round(self.prefetch_pressure, 4)}
