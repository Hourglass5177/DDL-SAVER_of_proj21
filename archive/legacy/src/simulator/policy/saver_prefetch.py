"""SAVERPrefetch — KVFlow-inspired chain lookahead + loading-aware bandwidth sharing.

Chain lookahead via parent_chunk_hash traversal + layer-aware priority
+ loading-pressure-aware budget reduction + PI-control alpha adaptation.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from typing import TYPE_CHECKING

from src.simulator.policy.base import PrefetchPolicy

if TYPE_CHECKING:
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.core.request import Request
    from src.simulator.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase


class SAVERPrefetch(PrefetchPolicy):
    """SuperAdaptive Versatile Prefetch with chain lookahead + bandwidth sharing.

    Key innovations:
    1. KVFlow-inspired chain lookahead: traverse parent_chunk_hash → children
    2. Loading-aware bandwidth sharing: reduce prefetch under high loading pressure
    3. Layer-aware priority: shallow layers (attention sink) prefetched first
    4. PI-control alpha adaptation with phase-adaptive thresholds
    """

    def __init__(self, coordinator=None, initial_alpha=0.4, chain_lookahead=3,
                 update_interval=20, exploration_rate=0.05):
        super().__init__()
        self.coordinator = coordinator
        self.alpha = initial_alpha
        self.chain_lookahead = chain_lookahead
        self.update_interval = update_interval
        self.exploration_rate = exploration_rate

        # Chain index: parent_chunk_hash → child block_ids
        self._children_index: dict[str, set[int]] = defaultdict(set)

        # Accuracy tracking
        self._recent_hits = 0
        self._recent_waste = 0
        self._hit_rate_ema = 0.0
        self._waste_rate_ema = 0.0
        self._steps = 0

        # Coordination
        self._eviction_pressure = 0.0
        self._loading_pressure = 0.0
        self._workload_phase = None

        # Stats
        self._issued = 0
        self._hits = 0
        self._waste = 0

    def set_coordination_signals(self, **signals):
        self._eviction_pressure = signals.get("eviction_pressure", 0.0)
        self._loading_pressure = signals.get("loading_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    # ── Core ──

    def schedule(self, hierarchy, active_requests, current_step, gpu_free,
                 finished_request_ids=None, **kwargs):
        if gpu_free <= 0:
            return []

        # Effective capacity under alpha + loading pressure
        loading_penalty = 1.0 / (1.0 + self._loading_pressure * 3.0)
        effective_free = max(1, int(gpu_free * self.alpha * loading_penalty))

        # ε-Greedy exploration
        if random.random() < self.exploration_rate:
            effective_free = max(1, int(gpu_free * random.uniform(0.1, 1.0)))

        candidates: list[tuple[float, int]] = []
        seen: set[int] = set()

        for req in active_requests:
            if finished_request_ids and req.request_id in finished_request_ids:
                continue
            for bid in getattr(req, 'allocated_blocks', []):
                if bid in seen or not self._is_candidate(bid, hierarchy):
                    continue
                seen.add(bid)
                block = hierarchy.get_block(bid)
                if block is None:
                    continue

                priority = self._compute_priority(block)
                layer = getattr(block, 'layer_idx', 0)
                if layer <= 10:
                    priority *= 1.5  # shallow layers first
                elif layer > 20:
                    priority *= 0.7

                if getattr(block, 'chunk_hash', None) in self._children_index:
                    priority *= 1.3  # chain node → prefetch to enable chain

                candidates.append((priority, bid))

        # Chain lookahead: add children of currently loaded blocks
        for req in active_requests:
            for bid in getattr(req, 'allocated_blocks', []):
                block = hierarchy.get_block(bid)
                if block is None:
                    continue
                ch = getattr(block, 'chunk_hash', None)
                if ch and ch in self._children_index:
                    for child_bid in self._children_index[ch]:
                        if child_bid not in seen and self._is_candidate(child_bid, hierarchy):
                            candidates.append((2.0, child_bid))
                            seen.add(child_bid)

        candidates.sort(key=lambda x: x[0], reverse=True)
        prefetch_list = [bid for _, bid in candidates[:effective_free]]

        # Periodic alpha update
        self._steps += 1
        if self._steps % self.update_interval == 0:
            self._update_alpha()

        return prefetch_list

    @staticmethod
    def _compute_priority(block):
        ref = getattr(block, 'ref_count', 0)
        ac = getattr(block, 'access_count', 0)
        tc = getattr(block, 'token_count', 16)
        return (1.0 + ref) * (1.0 + math.log2(1 + ac)) / max(1, tc)

    @staticmethod
    def _is_candidate(block_id, hierarchy):
        loc = hierarchy.locate(block_id)
        return loc is not None and loc > 0  # GPU=0

    def _update_alpha(self):
        total = max(1, self._recent_hits + self._recent_waste)
        hit_rate = self._recent_hits / total
        waste_rate = self._recent_waste / total

        ema = 0.5
        self._hit_rate_ema = ema * hit_rate + (1 - ema) * self._hit_rate_ema
        self._waste_rate_ema = ema * waste_rate + (1 - ema) * self._waste_rate_ema
        self._recent_hits = 0
        self._recent_waste = 0

        waste_thresh = 0.25
        hit_target = 0.35
        phase_str = str(self._workload_phase) if self._workload_phase else ""
        if "BURST" in phase_str:
            waste_thresh *= 1.5
        elif "IDLE" in phase_str:
            waste_thresh *= 0.7

        error = 0.0
        if self._waste_rate_ema > waste_thresh:
            error -= (self._waste_rate_ema - waste_thresh)
        if self._hit_rate_ema < hit_target:
            error += (hit_target - self._hit_rate_ema)

        step = 0.05 * (1.0 + abs(error) * 2.0)
        self.alpha = max(0.1, min(1.0, self.alpha + step * (1.0 if error > 0 else -1.0)))

    # ── Lifecycle hooks ──

    def on_access(self, block_id, tier, current_step):
        block = tier.blocks.get(block_id)
        if block is None:
            return
        parent = getattr(block, 'parent_chunk_hash', None)
        if parent:
            self._children_index[parent].add(block_id)

    def on_prefetch_issued(self, block_ids, current_step):
        self._issued += len(block_ids)

    def on_prefetch_hit(self, block_id, current_step):
        self._hits += 1
        self._recent_hits += 1
        if self.coordinator:
            self.coordinator.record_prefetch_regret(0.0)  # hit = no regret

    def on_prefetch_waste(self, block_id, current_step):
        self._waste += 1
        self._recent_waste += 1
        if self.coordinator:
            self.coordinator.record_prefetch_regret(1.0)  # waste = full regret

    def get_stats(self):
        return {
            "type": "SAVERPrefetch",
            "alpha": round(self.alpha, 4),
            "hit_rate_ema": round(self._hit_rate_ema, 4),
            "waste_rate_ema": round(self._waste_rate_ema, 4),
            "issued": self._issued,
            "hits": self._hits,
            "waste": self._waste,
        }
