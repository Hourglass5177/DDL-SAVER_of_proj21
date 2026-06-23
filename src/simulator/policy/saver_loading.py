"""SAVERLoading — frequency-domain aware + dynamic EG + predictive prefetch coordination.

CacheTune-inspired frequency analysis for load decisions + phase-adaptive dynamic EG bounds
+ per-layer loading margins + cold-start bootstrap.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from src.simulator.policy.base import LoadingPolicy

if TYPE_CHECKING:
    from src.simulator.core.block import KVBlock
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.model.config import ModelConfig
    from src.simulator.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase


class SAVERLoading(LoadingPolicy):
    """SuperAdaptive Versatile Loading with EG per-layer + frequency boost.

    Key innovations:
    1. Per-layer EG margin learning (shallow→load-friendly, deep→recompute-friendly)
    2. Dynamic EG bounds adapted to workload phase (BURST→tight, IDLE→wide)
    3. Frequency-domain analysis: periodic-access blocks get load boost
    4. Predictive prefetch coordination: blocks predicted by prefetch get load boost
    5. Cold-start bootstrap: always-load → transition to EG
    """

    def __init__(self, coordinator=None, num_layers=28, cold_start_steps=150,
                 fft_window=50, initial_margin=1.2):
        super().__init__()
        self.coordinator = coordinator
        self.num_layers = num_layers

        # Per-layer EG state
        self.layer_w_load = np.ones(num_layers)
        self.layer_w_recompute = np.ones(num_layers)
        self.layer_margins = np.ones(num_layers) * initial_margin

        # Dynamic bounds (phase-adaptive)
        self.min_margin = 0.3
        self.max_margin = 5.0
        self.eta = 0.1
        self.exploration_rate = 0.05

        # Cold-start
        self.cold_start_steps = cold_start_steps
        self._total_decisions = 0
        self._bootstrap_phase = True

        # Frequency-domain (CacheTune-inspired)
        self.fft_window = fft_window
        self._access_timeline: dict[int, list[int]] = {}
        self._frequency_profile: dict[int, float] = {}

        # Predicted blocks from prefetch
        self._predicted_blocks: set[int] = set()

        # Regret tracking
        self._load_regret = 0.0
        self._recompute_regret = 0.0
        self._load_count = 0
        self._recompute_count = 0

        # Coordination
        self._eviction_pressure = 0.0
        self._prefetch_pressure = 0.0
        self._workload_phase = None

    def set_coordination_signals(self, **signals):
        self._eviction_pressure = signals.get("eviction_pressure", 0.0)
        self._prefetch_pressure = signals.get("prefetch_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    # ── Core ──

    def should_load(self, block_id, current_tier, hierarchy, model_cfg,
                    active_request_ids=None, finished_request_ids=None,
                    current_step=None):
        block = hierarchy.get_block(block_id)
        if block is None:
            return True

        layer = getattr(block, 'layer_idx', 0)

        # Cold-start: always load
        if self._bootstrap_phase and self._total_decisions < self.cold_start_steps:
            self._total_decisions += 1
            if self._total_decisions >= self.cold_start_steps:
                self._bootstrap_phase = False
            return True

        # Frequency boost: periodic blocks → more likely to load
        freq_boost = self._get_frequency_boost(block_id)

        # Eviction pressure penalty: high pressure → loading is risky
        pressure_penalty = 1.0 / (1.0 + self._eviction_pressure * 5.0)

        # Layer-adaptive margin
        base_margin = self.layer_margins[layer]
        if layer > 20:
            base_margin *= 0.8
        elif layer <= 10:
            base_margin *= 1.2

        # Prefetch coordination: predicted blocks → more willing to load
        if block_id in self._predicted_blocks:
            base_margin *= 1.5

        effective_margin = self._apply_dynamic_bounds(base_margin * pressure_penalty * freq_boost)

        load_cost = _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg)
        recompute_cost = _estimate_recompute_cost_us(block_id, hierarchy, model_cfg)

        decision = load_cost <= recompute_cost * effective_margin

        # EG exploration
        if random.random() < self.exploration_rate:
            decision = not decision

        self._total_decisions += 1
        if decision:
            self._load_count += 1
        else:
            self._recompute_count += 1

        return decision

    def chunk_size(self, hierarchy, model_cfg, current_step=None):
        base = 256
        pf = 1.0 / (1.0 + self._eviction_pressure * 3.0)
        if self._workload_phase is not None:
            if str(self._workload_phase) == "WorkloadPhase.BURST":
                base = 128
            elif str(self._workload_phase) == "WorkloadPhase.IDLE":
                base = 512
        return max(32, min(1024, int(base * pf)))

    # ── Frequency domain analysis ──

    def update_frequency_profile(self, block_id, current_step):
        if block_id not in self._access_timeline:
            self._access_timeline[block_id] = []
        self._access_timeline[block_id].append(current_step)
        tl = self._access_timeline[block_id]
        if len(tl) >= max(4, self.fft_window // 2):
            intervals = np.diff(tl[-self.fft_window:])
            if len(intervals) >= 4:
                mean_interval = float(np.mean(intervals))
                std_interval = float(np.std(intervals))
                if mean_interval > 0:
                    cv = std_interval / mean_interval
                    self._frequency_profile[block_id] = max(0.0, 1.0 - cv)

    def _get_frequency_boost(self, block_id):
        freq = self._frequency_profile.get(block_id)
        return 1.0 + min(1.0, (freq or 0) * 0.5) if freq else 1.0

    def set_predicted_blocks(self, bids):
        self._predicted_blocks = set(bids)

    # ── Dynamic bounds ──

    def _apply_dynamic_bounds(self, margin):
        if self._workload_phase is not None:
            phase_str = str(self._workload_phase)
            if "BURST" in phase_str:
                return max(self.min_margin * 0.8, min(self.max_margin * 0.6, margin))
            elif "IDLE" in phase_str:
                return max(self.min_margin * 0.5, min(self.max_margin * 1.5, margin))
        return max(self.min_margin, min(self.max_margin, margin))

    # ── Lifecycle hooks ──

    def on_load(self, block_id, from_tier, size_bytes, current_step):
        if self._eviction_pressure > 0.2:
            self._load_regret += 0.1 * self._eviction_pressure

    def on_recompute(self, block_id, from_tier, size_bytes, recompute_us, current_step):
        self._recompute_regret += 0.01

    def on_access(self, block_id, tier, current_step):
        self.update_frequency_profile(block_id, current_step)
        if self._total_decisions > 0 and self._total_decisions % 20 == 0:
            self._update_margins()

    def on_evict(self, block_id, tier):
        self._load_regret += 0.05

    def _update_margins(self):
        lr = self._load_regret + 0.01
        rr = self._recompute_regret + 0.01
        for layer in range(self.num_layers):
            self.layer_w_load[layer] *= math.exp(-self.eta * lr / self.num_layers)
            self.layer_w_recompute[layer] *= math.exp(-self.eta * rr / self.num_layers)
            total = self.layer_w_load[layer] + self.layer_w_recompute[layer]
            if total > 0:
                m = self.layer_w_load[layer] / max(self.layer_w_recompute[layer], 1e-6)
                self.layer_margins[layer] = self._apply_dynamic_bounds(m)
        self._load_regret = 0.0
        self._recompute_regret = 0.0

    def get_stats(self):
        return {
            "type": "SAVERLoading",
            "bootstrap_phase": self._bootstrap_phase,
            "load_count": self._load_count,
            "recompute_count": self._recompute_count,
        }


# ── Helpers ──

def _estimate_load_cost_us(block_id, current_tier, hierarchy, model_cfg):
    from src.simulator.memory.hierarchy import GPU
    return hierarchy.migration_cost_us(block_id, current_tier, GPU)


def _estimate_recompute_cost_us(block_id, hierarchy, model_cfg):
    block = hierarchy.get_block(block_id)
    if block is None:
        return float("inf")
    return model_cfg.recompute_cost_us(block.token_count)
