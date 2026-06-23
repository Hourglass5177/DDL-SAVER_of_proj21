"""SAVEREviction — layer-aware FTRL-weighted multi-dim eviction with per-layer learning.

PolyKV-inspired per-layer budgets + IndexMem-inspired learned scoring
+ RLT-inspired randomized exploration + cold-start bootstrap.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

from src.simulator.policy.base import EvictionPolicy

if TYPE_CHECKING:
    from src.simulator.memory.tier import MemoryTier
    from src.simulator.memory.hierarchy import MemoryHierarchy
    from src.simulator.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase

_ADAPTIVE_DIMS = ["shared", "complete", "chain", "recency", "frequency", "cost", "phase", "size"]


class SAVEREvictionLayer:
    """Per-layer eviction sub-policy with FTRL weight vector and ghost queues.

    Shallow layers (0-10): higher recency weight, lower exploration.
    Deep layers (10-28): higher frequency+chain weight, higher exploration.
    """

    def __init__(self, layer_idx: int, learning_rate: float = 0.1, exploration_rate: float = 0.05):
        self.layer_idx = layer_idx
        self.eta = learning_rate
        self.exploration_rate = exploration_rate
        self.weights = self._init_weights()
        self.ghosts: dict[str, set[int]] = {d: set() for d in _ADAPTIVE_DIMS}

    def _init_weights(self) -> np.ndarray:
        # RADICAL differentiation per position group:
        # Layer 0 (prefix ts<256): aggressively protect → high complete+shared, low recency
        # Layer 1 (body ts<1024): balanced scoring
        # Layer 2 (decode ts≥1024): aggressively evict stale → high recency, low complete
        if self.layer_idx == 0:
            w = np.array([0.05, 0.40, 0.05, 0.05, 0.05, 0.10, 0.25, 0.05], dtype=np.float64)
        elif self.layer_idx == 1:
            w = np.array([0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10], dtype=np.float64)
        else:
            w = np.array([0.05, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.20], dtype=np.float64)
        return w / w.sum()


class SAVEREviction(EvictionPolicy):
    """SuperAdaptive Versatile Eviction with per-layer FTRL + ghost regret.

    Key innovations over AdaptiveHybridEviction:
    1. Per-layer differentiated sub-policies (SAVEREvictionLayer)
    2. RLT-inspired controlled randomization
    3. Cold-start bootstrap: static prior → online FTRL transition
    4. Ghost-queue counterfactual regret per dimension per layer
    5. Cross-policy coordination: loading/prefetch pressure → weight adaptation
    """

    DIMS = _ADAPTIVE_DIMS

    def __init__(self, coordinator=None, num_layers=28, exploration_rate=0.05,
                 cold_start_steps=50, static_prior_strength=0.3, update_interval=5):
        super().__init__()
        self.coordinator = coordinator
        self.num_layers = num_layers

        # Per-layer sub-policies
        self.layer_policies: dict[int, SAVEREvictionLayer] = {}
        for layer in range(num_layers):
            self.layer_policies[layer] = SAVEREvictionLayer(
                layer_idx=layer,
                learning_rate=0.10,
                exploration_rate=0.05,
            )

        # FTRL state
        self.exploration_rate = exploration_rate
        self.update_interval = update_interval
        self._eviction_counter = 0
        self._total_evictions = 0

        # Cold-start bootstrap
        self.cold_start_steps = cold_start_steps
        self.static_prior_strength = static_prior_strength

        # Eviction registry for counterfactual ghost hits
        self._evicted_registry: dict[int, dict] = {}
        self._registry_max_size = 512

        # Coordination signals
        self._loading_pressure = 0.0
        self._prefetch_pressure = 0.0
        self._workload_phase = None

    def set_coordination_signals(self, **signals) -> None:
        self._loading_pressure = signals.get("loading_pressure", 0.0)
        self._prefetch_pressure = signals.get("prefetch_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    # ── Core: select_victim ──

    def select_victim(self, tier, hierarchy, active_request_ids=None,
                      finished_request_ids=None, current_step=None):
        if not tier.blocks:
            return None

        # Group blocks by layer
        blocks_by_layer: dict[int, list[int]] = defaultdict(list)
        for bid, block in tier.blocks.items():
            blocks_by_layer[getattr(block, 'layer_idx', 0)].append(bid)

        if not blocks_by_layer:
            return next(iter(tier.blocks))

        # Select per-layer candidate
        layer_candidates: dict[int, tuple[float, int]] = {}
        for layer_idx, bids in blocks_by_layer.items():
            candidate = self._select_from_layer(
                layer_idx, bids, tier, finished_request_ids, current_step or 0)
            if candidate is not None:
                layer_candidates[layer_idx] = candidate

        if not layer_candidates:
            return next(iter(tier.blocks))

        # Cross-layer: pick most over-budget layer
        overbudget = []
        for layer in layer_candidates:
            if self.coordinator:
                target = self.coordinator.get_layer_blocks_target(layer)
                current = len(blocks_by_layer.get(layer, []))
                if current > target:
                    overbudget.append((current - target, layer))
        if overbudget:
            overbudget.sort(key=lambda x: x[0], reverse=True)
            victim_layer = overbudget[0][1]
        else:
            victim_layer = max(layer_candidates, key=lambda l: layer_candidates[l][0])

        victim_id = layer_candidates[victim_layer][1]

        # RLT-inspired exploration
        if random.random() < self.exploration_rate:
            victim_id = random.choice(list(tier.blocks.keys()))

        self._record_eviction(victim_id, tier)
        return victim_id

    def _select_from_layer(self, layer_idx, bids, tier, finished_ids, current_step=0):
        if not bids:
            return None
        if len(bids) == 1:
            return (1.0, bids[0])

        lp = self.layer_policies.get(layer_idx)
        if lp is None:
            return (0.5, bids[0])

        scores = {}
        finished = finished_ids or frozenset()

        for bid in bids:
            block = tier.blocks.get(bid)
            if block is None:
                continue

            # Compute 8-dim raw scores using real block attributes
            raw = self._raw_scores(block, finished, current_step)
            protection = raw.pop("_protection", 0.0)
            total = 0.0
            for i, dim in enumerate(_ADAPTIVE_DIMS):
                total += lp.weights[i] * raw[dim]
            # Apply SAVER-exclusive attention_importance protection
            total *= (1.0 - protection * 0.5)

            # Cold-start blend with static prior
            if self._total_evictions < self.cold_start_steps:
                static_score = sum(0.125 * raw[d] for d in _ADAPTIVE_DIMS)
                alpha = self._total_evictions / self.cold_start_steps
                total = (1 - alpha) * static_score + alpha * total

            # Loading pressure: boost cost weight → higher eviction score for cheap blocks
            if self._loading_pressure > 0.1:
                total *= (1.0 + self._loading_pressure * 0.3)

            scores[bid] = total

        if not scores:
            return None
        victim = max(scores, key=scores.get)
        return (scores[victim], victim)

    def _raw_scores(self, block, finished_ids, current_step: int = 0) -> dict[str, float]:
        """Compute 8-dim scores with SAVER-specific enhancements.

        KEY INNOVATION over HybridEviction:
        - Finished blocks get MASSIVE eviction boost (×3.0 complete weight)
        - Position-aware: prefix blocks (low token_start) are STRONGLY protected
        - Coordinated: loading/pressure signals modulate cost/recency weights
        """
        ref_count = getattr(block, 'ref_count', 0)
        req_id = getattr(block, 'request_id', '')
        ac = max(0, getattr(block, 'access_count', 0))
        ts = getattr(block, 'token_start', 0)
        tc = max(1, getattr(block, 'token_count', 16))
        last_step = getattr(block, 'last_access_step', 0)

        age = max(0, current_step - last_step)
        recency = min(1.0, age / max(1.0, current_step * 0.3 + 1))

        shared = 1.0 / (1.0 + ref_count)

        # SAvER boost: finished blocks are 3x more evictable
        complete = 3.0 if req_id in finished_ids else 0.0

        # SAVER: chain protection for prefix blocks (token_start < 256)
        deps = max(0, getattr(block, 'dependent_count', 0))
        if ts < 256:
            deps = max(deps, 3)  # artificial chain protection
        chain = 1.0 / (1.0 + deps)

        frequency = 1.0 / (1.0 + ac)
        cost = 1.0 / (1.0 + tc * 0.1)

        # SAVER: strong phase discrimination — prefix vs decode
        if ts < 256:
            phase = 0.0  # prefix: never evict based on phase
        else:
            phase = min(1.0, (ts - 256) / 768.0)  # scale 256→1024

        size = tc / 64.0

        # Loading pressure modulation: boost cost weight under load
        if self._loading_pressure > 0.2:
            cost *= (1.0 + self._loading_pressure)

        # SAVER-exclusive: attention_importance modulates all scores
        # High importance → reduce eviction score (protect block)
        attn_imp = getattr(block, 'attention_importance', 0.5)
        protection = 1.0 - attn_imp  # 0.8→0.2 protection, 0.2→0.8 no protection

        return dict(shared=shared, complete=complete, chain=chain,
                    recency=recency, frequency=frequency, cost=cost,
                    phase=phase, size=size, _protection=protection)

    def _record_eviction(self, block_id, tier):
        layer = getattr(tier.blocks.get(block_id, None), 'layer_idx', 0)
        # Use token_start as proxy for position-based pseudo-layer
        ts = getattr(tier.blocks.get(block_id, None), 'token_start', 0)
        if ts < 256:
            position_group = 0  # prefix
        elif ts < 1024:
            position_group = 1  # body
        else:
            position_group = 2  # decode
        layer = position_group  # override layer with position group

        self._evicted_registry[block_id] = {
            "layer": layer, "step": self._total_evictions,
            "token_start": ts,
        }
        if len(self._evicted_registry) > self._registry_max_size:
            self._evicted_registry.pop(next(iter(self._evicted_registry)))
        self._total_evictions += 1
        self._eviction_counter += 1
        if self._eviction_counter >= self.update_interval:
            self._update_layer_weights()
            self._eviction_counter = 0

    # ── Counterfactual regret: on ghost hit, penalize the eviction ──

    def on_access(self, block_id, tier, current_step):
        """Ghost hit detection: an evicted block was re-accessed → regret."""
        record = self._evicted_registry.pop(block_id, None)
        if record and self.coordinator:
            # Penalize: this eviction was a mistake
            layer = record.get("layer", 0)
            lp = self.layer_policies.get(layer)
            if lp:
                # Increase regret on ALL dimensions proportionally
                # (stronger dimensions contributed more to the bad decision)
                for dim_idx in range(len(_ADAPTIVE_DIMS)):
                    lp.ghosts[_ADAPTIVE_DIMS[dim_idx]].add(block_id)
            self.coordinator.record_eviction_regret(1.0, layer)
        super().on_access(block_id, tier, current_step)

    def _update_layer_weights(self):
        for layer, lp in self.layer_policies.items():
            # Add small uniform prior to prevent collapse
            uniform_prior = 0.01
            for dim_idx, dim in enumerate(_ADAPTIVE_DIMS):
                ghost_count = len(lp.ghosts[dim])
                # Loss proportional to ghost count — more ghosts = more regret
                loss = ghost_count * 0.5
                lp.weights[dim_idx] *= math.exp(-lp.eta * max(0, loss - uniform_prior))
            lp.weights /= lp.weights.sum()
            # Don't clear ghosts — persistent signal for counterfactual learning

    # ── Lifecycle hooks ──

    def on_access(self, block_id, tier, current_step):
        record = self._evicted_registry.pop(block_id, None)
        if record and self.coordinator:
            self.coordinator.record_eviction_regret(1.0, record.get("layer", 0))

    def on_insert(self, block_id, tier, current_step):
        self._evicted_registry.pop(block_id, None)

    def on_evict(self, block_id, tier):
        super().on_evict(block_id, tier)

    def get_stats(self) -> dict:
        return {
            "type": "SAVEREviction",
            "total_evictions": self._total_evictions,
            "exploration_rate": self.exploration_rate,
        }
