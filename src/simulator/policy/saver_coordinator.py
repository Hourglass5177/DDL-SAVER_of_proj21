"""SAVERCoordinator — unified joint optimization across eviction/loading/prefetch.

PolyKV-inspired per-layer budget allocation + unified regret aggregation
+ workload phase detection + FTRL joint weight adaptation.

Part of the SAVER (SuperAdaptiveVersatileEviction,Reloading,Reduction) algorithm.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.core.request import Request
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.memory.tier import MemoryTier


class WorkloadPhase(Enum):
    BURST = "burst"
    STABLE = "stable"
    IDLE = "idle"


class SAVERCoordinator:
    """Unified coordinator for SAVER policies.

    Maintains shared state, aggregates regret signals across eviction,
    loading, and prefetch, and adapts hyperparameters per workload phase
    and per layer.

    PolyKV-inspired: non-uniform per-layer token budgets (shallow layers
    get larger share because they carry attention sink and positional info).
    """

    def __init__(
        self,
        num_layers: int = 28,
        gpu_block_capacity: int = 128,
        layer_budget_profile: str = "polykv_decay",
        joint_lr: float = 0.05,
        regret_window: int = 100,
        update_interval: int = 50,
    ):
        self.num_layers = num_layers
        self.gpu_block_capacity = gpu_block_capacity
        self._budget_profile = layer_budget_profile

        # ── Per-layer budget allocation (PolyKV-inspired) ──
        self.layer_token_budget: np.ndarray = self._init_layer_budgets()

        # ── Joint optimization state ──
        self.joint_weights: dict[str, float] = {
            "ttft": 1.0, "migration": 0.5, "miss": 1.0,
        }
        self._joint_loss_acc: dict[str, float] = {"ttft": 0.0, "migration": 0.0, "miss": 0.0}
        self.joint_lr = joint_lr
        self.update_interval = update_interval
        self._update_counter = 0

        # ── Unified regret buffer ──
        self.unified_regret_buffer: deque[tuple[str, float, int]] = deque(maxlen=regret_window)

        # ── Workload phase detection ──
        self.workload_phase = WorkloadPhase.STABLE
        self._arrival_rate_window: deque[int] = deque(maxlen=20)
        self._eviction_rate_window: deque[float] = deque(maxlen=20)

        # ── Pressure signals ──
        self.eviction_pressure = 0.0
        self.loading_pressure = 0.0
        self.prefetch_pressure = 0.0

        # ── Policy references ──
        self.eviction = None
        self.loading = None
        self.prefetch = None
        self.compression = None

    # ═══════════════════════════════════════════════════════════════════
    #  Layer budget initialization
    # ═══════════════════════════════════════════════════════════════════

    def _init_layer_budgets(self) -> np.ndarray:
        """PolyKV-inspired non-uniform budget: shallow > deep."""
        budgets = np.ones(self.num_layers)
        if self._budget_profile == "polykv_decay":
            for i in range(self.num_layers):
                budgets[i] = 2.0 * (0.92 ** i)
        budgets = budgets / budgets.sum()
        return budgets

    def get_layer_blocks_target(self, layer_idx: int) -> int:
        """Target block count for this layer based on current budget."""
        budget = float(self.layer_token_budget[layer_idx])
        return max(1, int(self.gpu_block_capacity * budget))

    # ═══════════════════════════════════════════════════════════════════
    #  Registration
    # ═══════════════════════════════════════════════════════════════════

    def register_eviction(self, policy) -> None:
        self.eviction = policy

    def register_loading(self, policy) -> None:
        self.loading = policy

    def register_prefetch(self, policy) -> None:
        self.prefetch = policy

    def register_compression(self, policy) -> None:
        self.compression = policy

    # ═══════════════════════════════════════════════════════════════════
    #  Step lifecycle
    # ═══════════════════════════════════════════════════════════════════

    def pre_step(self, current_step: int, active_requests: list,
                 finished_ids: frozenset) -> None:
        """Called at start of each sim step."""
        self._detect_workload_phase(len(active_requests))
        self._sync_pressure_to_subpolicies()

    def post_step(self, current_step: int) -> None:
        """Called at end of each sim step."""
        self._aggregate_regret()
        self._update_counter += 1
        if self._update_counter >= self.update_interval:
            self._update_joint_weights()
            self._adapt_layer_budgets()
            self._update_counter = 0

    # ═══════════════════════════════════════════════════════════════════
    #  Workload phase detection
    # ═══════════════════════════════════════════════════════════════════

    def _detect_workload_phase(self, active_count: int) -> None:
        self._arrival_rate_window.append(active_count)
        avg = np.mean(list(self._arrival_rate_window)) if self._arrival_rate_window else 0
        med = np.median(list(self._arrival_rate_window)) if self._arrival_rate_window else 1

        if self.eviction_pressure > 0.3 and avg > med:
            self.workload_phase = WorkloadPhase.BURST
        elif self.eviction_pressure < 0.05 and avg < 5:
            self.workload_phase = WorkloadPhase.IDLE
        else:
            self.workload_phase = WorkloadPhase.STABLE

    # ═══════════════════════════════════════════════════════════════════
    #  Regret aggregation
    # ═══════════════════════════════════════════════════════════════════

    def record_eviction_regret(self, regret: float, layer: int = 0) -> None:
        self.unified_regret_buffer.append(("eviction", regret, layer))

    def record_loading_regret(self, regret: float, layer: int = 0) -> None:
        self.unified_regret_buffer.append(("loading", regret, layer))

    def record_prefetch_regret(self, regret: float) -> None:
        self.unified_regret_buffer.append(("prefetch", regret, 0))

    def _aggregate_regret(self) -> None:
        ev = [v for t, v, l in self.unified_regret_buffer if t == "eviction"]
        ld = [v for t, v, l in self.unified_regret_buffer if t == "loading"]
        pf = [v for t, v, l in self.unified_regret_buffer if t == "prefetch"]
        if ev:
            self._joint_loss_acc["miss"] += sum(ev) / len(ev)
        if ld:
            self._joint_loss_acc["migration"] += sum(ld) / len(ld)
        if pf:
            self._joint_loss_acc["ttft"] += sum(pf) / len(pf)
        # Clear buffer to prevent double-counting across steps
        self.unified_regret_buffer.clear()

    def _update_joint_weights(self) -> None:
        total = sum(self._joint_loss_acc.values()) or 1e-6
        for dim in self.joint_weights:
            loss_share = self._joint_loss_acc[dim] / total
            self.joint_weights[dim] *= math.exp(-self.joint_lr * (1.0 - loss_share))
        tw = sum(self.joint_weights.values())
        for dim in self.joint_weights:
            self.joint_weights[dim] /= tw
        for dim in self._joint_loss_acc:
            self._joint_loss_acc[dim] = 0.0

    def _adapt_layer_budgets(self) -> None:
        """Shift budget from low-regret layers to high-regret layers."""
        layer_regret: dict[int, float] = defaultdict(float)
        layer_count: dict[int, int] = defaultdict(int)
        for t, v, l in self.unified_regret_buffer:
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

    # ═══════════════════════════════════════════════════════════════════
    #  Coordination signals
    # ═══════════════════════════════════════════════════════════════════

    def _sync_pressure_to_subpolicies(self) -> None:
        signals = dict(
            eviction_pressure=self.eviction_pressure,
            loading_pressure=self.loading_pressure,
            prefetch_pressure=self.prefetch_pressure,
            workload_phase=self.workload_phase,
        )
        for policy in [self.eviction, self.loading, self.prefetch]:
            if policy and hasattr(policy, 'set_coordination_signals'):
                policy.set_coordination_signals(**signals)

    def get_stats(self) -> dict:
        return {
            "type": "SAVERCoordinator",
            "workload_phase": self.workload_phase.value,
            "joint_weights": dict(self.joint_weights),
            "eviction_pressure": round(self.eviction_pressure, 4),
            "loading_pressure": round(self.loading_pressure, 4),
            "prefetch_pressure": round(self.prefetch_pressure, 4),
            "regret_buffer_size": len(self.unified_regret_buffer),
        }
