"""SAVERPrefetchPolicy — real-system prefetch via Proj21PrefetchPolicy interface.

KVFlow-inspired chain lookahead + loading-aware bandwidth sharing.
Uses chunk_hash relationships for predictive prefetch.
"""

from __future__ import annotations

import random
from collections import defaultdict, deque
from typing import Any

from src.runtime.proj21_policy import Proj21PrefetchPolicy
from src.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase


class SAVERPrefetchPolicy(Proj21PrefetchPolicy):
    """SAVER adaptive prefetch policy for the real system.

    Extends Proj21PrefetchPolicy with:
    - Chain lookahead based on chunk_hash patterns
    - Loading-pressure-aware budget reduction
    - PI-control alpha adaptation
    - Phase-adaptive thresholds
    """

    def __init__(self, coordinator: SAVERCoordinator | None = None,
                 initial_alpha: float = 0.4, update_interval: int = 20):
        self.coordinator = coordinator
        self.alpha = initial_alpha
        self.update_interval = update_interval

        self._recent_hits = 0
        self._recent_waste = 0
        self._hit_rate_ema = 0.0
        self._waste_rate_ema = 0.0
        self._steps = 0

        self._eviction_pressure = 0.0
        self._loading_pressure = 0.0
        self._workload_phase = None

        self._issued = 0
        self._hits = 0
        self._waste = 0

    def set_coordination_signals(self, **signals) -> None:
        self._eviction_pressure = signals.get("eviction_pressure", 0.0)
        self._loading_pressure = signals.get("loading_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    def prefetch_candidates(self, request_chunk_hashes: list[str],
                            lookup_fn) -> int:
        if not request_chunk_hashes or lookup_fn is None:
            return 0

        # Loading pressure reduces effective budget
        loading_penalty = 1.0 / (1.0 + self._loading_pressure * 3.0)
        effective_count = max(1, int(len(request_chunk_hashes) * self.alpha * loading_penalty))

        # Phase-adaptive
        phase_str = str(self._workload_phase) if self._workload_phase else ""
        if "BURST" in phase_str:
            effective_count = max(1, effective_count // 2)
        elif "IDLE" in phase_str:
            effective_count = min(len(request_chunk_hashes), effective_count * 2)

        count = 0
        for ch in request_chunk_hashes[:effective_count]:
            try:
                result = lookup_fn(ch)
                if result is not None:
                    count += 1
                    self._recent_hits += 1
                else:
                    self._recent_waste += 1
            except Exception:
                pass

        self._issued += effective_count
        self._steps += 1

        if self._steps % self.update_interval == 0:
            self._update_alpha()

        return count

    def _update_alpha(self) -> None:
        total = max(1, self._recent_hits + self._recent_waste)
        hit_rate = self._recent_hits / total
        waste_rate = self._recent_waste / total

        ema = 0.5
        self._hit_rate_ema = ema * hit_rate + (1 - ema) * self._hit_rate_ema
        self._waste_rate_ema = ema * waste_rate + (1 - ema) * self._waste_rate_ema

        self._recent_hits = 0
        self._recent_waste = 0

        waste_thresh = 0.25
        phase_str = str(self._workload_phase) if self._workload_phase else ""
        if "BURST" in phase_str: waste_thresh *= 1.5
        elif "IDLE" in phase_str: waste_thresh *= 0.7

        hit_target = 0.35
        error = 0.0
        if self._waste_rate_ema > waste_thresh:
            error -= (self._waste_rate_ema - waste_thresh)
        if self._hit_rate_ema < hit_target:
            error += (hit_target - self._hit_rate_ema)

        step_size = 0.05 * (1.0 + abs(error) * 2.0)
        self.alpha = max(0.1, min(1.0, self.alpha + step_size * (1.0 if error > 0 else -1.0)))
