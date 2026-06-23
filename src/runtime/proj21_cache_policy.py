"""Proj21 SAVER CachePolicy — vLLM-native GPU→CPU offload eviction.

Implements ``vllm.v1.kv_offload.cpu.policies.base.CachePolicy`` ABC
with SAVER 8-dim weighted scoring, per-position-group FTRL online learning,
ghost-queue counterfactual regret, cold-start bootstrap, and RLT exploration.

Zero modification to vLLM source — loaded via ``spec_module_path`` in
``kv_connector_extra_config`` by ``OffloadingSpecFactory.create_spec()``.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import numpy as np

from vllm.v1.kv_offload.base import OffloadKey, get_offload_group_idx
from vllm.v1.kv_offload.cpu.policies.base import BlockStatus, CachePolicy

_ADAPTIVE_DIMS = ["shared", "complete", "chain", "recency",
                  "frequency", "cost", "phase", "size"]


# ═══════════════════════════════════════════════════════════════════════
#  Per-position-group sub-policy (port from SAVEREvictionLayerRS)
# ═══════════════════════════════════════════════════════════════════════

class _LayerPolicy:
    """Per-position-group eviction sub-policy with FTRL weight vector and ghost queues.

    Group 0 (prefix, ts<256): high complete/phase, protect shared blocks.
    Group 1 (body): balanced scoring.
    Group 2 (decode, ts>=1024): high recency/size, aggressively evict stale.
    """

    def __init__(self, group_idx: int):
        self.group_idx = group_idx
        self.eta = 0.10
        self.weights = self._init_weights()
        self.ghosts: dict[str, set[OffloadKey]] = {d: set() for d in _ADAPTIVE_DIMS}

    def _init_weights(self) -> np.ndarray:
        if self.group_idx == 0:  # prefix
            w = np.array([0.05, 0.40, 0.05, 0.05, 0.05, 0.10, 0.25, 0.05],
                         dtype=np.float64)
        elif self.group_idx == 1:  # body
            w = np.array([0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10],
                         dtype=np.float64)
        else:  # decode
            w = np.array([0.05, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.20],
                         dtype=np.float64)
        return w / w.sum()


# ═══════════════════════════════════════════════════════════════════════
#  Proj21SAVERCachePolicy
# ═══════════════════════════════════════════════════════════════════════

class Proj21SAVERCachePolicy(CachePolicy):
    """SAVER eviction policy as a vLLM-native CachePolicy.

    Injected into the GPU→CPU offload pipeline via ``Proj21TieringOffloadingSpec``.
    Scores every eviction candidate with 8 dimensions, maintains per-group FTRL
    weights updated via ghost-queue counterfactual regret, and supports RLT-style
    randomized exploration.
    """

    def __init__(self, cache_capacity: int):
        self.cache_capacity = cache_capacity
        self.blocks: OrderedDict[OffloadKey, BlockStatus] = OrderedDict()

        # Per-block metadata (replaces CacheEngineKey.tags / MetadataRegistry)
        self._meta: dict[OffloadKey, dict[str, Any]] = {}

        # Per-position-group sub-policies
        self._layer_policies: dict[int, _LayerPolicy] = {
            0: _LayerPolicy(0), 1: _LayerPolicy(1), 2: _LayerPolicy(2),
        }

        # Internal tracking
        self._access_count: dict[OffloadKey, int] = {}
        self._last_access: dict[OffloadKey, int] = {}
        self._step_counter: int = 0

        # Ghost tracking
        self._evicted_registry: OrderedDict[OffloadKey, dict] = OrderedDict()
        self._registry_max_size: int = 512

        # Learning state
        self._total_evictions: int = 0
        self._eviction_counter: int = 0
        self.update_interval: int = 5
        self.exploration_rate: float = 0.05
        self.cold_start_steps: int = 50

    # ═══════════════════════════════════════════════════════════════
    #  CachePolicy interface
    # ═══════════════════════════════════════════════════════════════

    def get(self, key: OffloadKey) -> BlockStatus | None:
        return self.blocks.get(key)

    def insert(self, key: OffloadKey, block: BlockStatus) -> None:
        self.blocks[key] = block
        self._step_counter += 1
        self._access_count.setdefault(key, 0)
        self._last_access.setdefault(key, self._step_counter)
        # Initialize metadata with defaults
        if key not in self._meta:
            group = get_offload_group_idx(key)
            self._meta[key] = dict(
                ref_count=0, request_phase="prefill",
                token_start=group * 256, token_count=16,
            )

    def remove(self, key: OffloadKey) -> None:
        self.blocks.pop(key, None)
        self._access_count.pop(key, None)
        self._last_access.pop(key, None)
        self._meta.pop(key, None)

    def touch(self, keys: Iterable[OffloadKey]) -> None:
        for key in reversed(list(keys)):
            if key not in self.blocks:
                continue
            self.blocks.move_to_end(key)
            self._step_counter += 1
            self._access_count[key] = self._access_count.get(key, 0) + 1
            self._last_access[key] = self._step_counter
            # Ghost hit detection
            record = self._evicted_registry.pop(key, None)
            if record:
                group = record.get("group", 0)
                lp = self._layer_policies.get(group)
                if lp:
                    for dim_idx in range(len(_ADAPTIVE_DIMS)):
                        lp.ghosts[_ADAPTIVE_DIMS[dim_idx]].add(key)

    def clear(self) -> None:
        self.blocks.clear()
        self._meta.clear()
        self._access_count.clear()
        self._last_access.clear()
        self._evicted_registry.clear()
        for lp in self._layer_policies.values():
            lp.ghosts = {d: set() for d in _ADAPTIVE_DIMS}
        self._step_counter = 0
        self._total_evictions = 0
        self._eviction_counter = 0

    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, BlockStatus]] | None:
        if n == 0:
            return []
        if n > len(self.blocks):
            return None

        # Collect evictable candidates (skip protected and in-flight blocks)
        evictable: list[OffloadKey] = []
        for key, block in self.blocks.items():
            if block.ref_cnt == 0 and key not in protected:
                evictable.append(key)
                if len(evictable) >= n * 3:  # sample up to 3× n for scoring
                    break

        if len(evictable) < n:
            return None

        # Position-based grouping
        groups: dict[int, list[OffloadKey]] = {0: [], 1: [], 2: []}
        for key in evictable:
            meta = self._meta.get(key, {})
            ts = meta.get("token_start", 0)
            if ts < 256:
                groups[0].append(key)
            elif ts < 1024:
                groups[1].append(key)
            else:
                groups[2].append(key)

        # Score each group
        scored: list[tuple[float, OffloadKey]] = []
        for gid, keys in groups.items():
            if not keys:
                continue
            lp = self._layer_policies.get(gid)
            if lp is None:
                continue
            for key in keys:
                score = self._score_key(key, gid, lp)
                scored.append((score, key))

        if len(scored) < n:
            return None

        # RLT-inspired exploration
        if self.exploration_rate > 0 and len(evictable) > 1:
            if random.random() < self.exploration_rate:
                # Random selection from evictable pool
                selected = random.sample(evictable, min(n, len(evictable)))
                candidates = [(k, self.blocks[k]) for k in selected]
                self._apply_evictions(selected)
                return candidates

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [k for _, k in scored[:n]]

        # Atomic: apply evictions
        candidates = [(k, self.blocks[k]) for k in selected]
        self._apply_evictions(selected)
        return candidates

    # ═══════════════════════════════════════════════════════════════
    #  SAVER scoring & learning
    # ═══════════════════════════════════════════════════════════════

    def _score_key(self, key: OffloadKey, group_id: int,
                   lp: _LayerPolicy) -> float:
        """Compute 8-dim weighted eviction score (higher = more evictable)."""
        meta = self._meta.get(key, {})
        ref_count = meta.get("ref_count", 0)
        is_finished = 1.0 if meta.get("request_phase") == "finished" else 0.0
        ts = meta.get("token_start", 0)
        tc = meta.get("token_count", 16)
        ac = self._access_count.get(key, 0)

        # Raw 8-dim scores
        shared = 1.0 / (1.0 + ref_count)
        complete = 3.0 if is_finished > 0.5 else 0.0  # SAVER finished-boost
        chain = max(0.0, 1.0 - min(1.0, ts / 2048.0))
        last_step = self._last_access.get(key, 0)
        age = max(0, self._step_counter - last_step)
        recency = min(1.0, age / max(1.0, self._step_counter * 0.3 + 1))
        frequency = 1.0 / (1.0 + ac)
        cost = 1.0 / (1.0 + tc * 0.1)
        phase = 0.0 if ts < 256 else min(1.0, (ts - 256) / 768.0)
        size = tc / 64.0

        raw = dict(shared=shared, complete=complete, chain=chain,
                   recency=recency, frequency=frequency, cost=cost,
                   phase=phase, size=size)

        # Weighted sum
        total = sum(float(lp.weights[i]) * raw[d]
                    for i, d in enumerate(_ADAPTIVE_DIMS))

        # Cold-start blend
        if self._total_evictions < self.cold_start_steps:
            static = sum(0.125 * raw[d] for d in _ADAPTIVE_DIMS)
            alpha = self._total_evictions / max(1, self.cold_start_steps)
            total = (1 - alpha) * static + alpha * total

        return total

    def _apply_evictions(self, keys: list[OffloadKey]) -> None:
        """Remove selected keys and update learning state."""
        for key in keys:
            # Record eviction for ghost tracking
            meta = self._meta.get(key, {})
            ts = meta.get("token_start", 0)
            group = 0 if ts < 256 else (1 if ts < 1024 else 2)
            self._evicted_registry[key] = dict(group=group,
                                               step=self._total_evictions,
                                               token_start=ts)
            if len(self._evicted_registry) > self._registry_max_size:
                self._evicted_registry.popitem(last=False)

            # Remove block
            self.blocks.pop(key, None)
            self._access_count.pop(key, None)
            self._last_access.pop(key, None)
            # Keep metadata for ghost tracking; cleaned on re-insert or LRU evict

            self._step_counter += 1
            self._total_evictions += 1
            self._eviction_counter += 1

        # Periodic FTRL weight update
        if self._eviction_counter >= self.update_interval:
            self._update_weights()
            self._eviction_counter = 0

    def _update_weights(self) -> None:
        """FTRL update: dimensions with more ghosts get higher loss → weight shrinks."""
        for _gid, lp in self._layer_policies.items():
            uniform_prior = 0.01
            for dim_idx, dim in enumerate(_ADAPTIVE_DIMS):
                ghost_count = len(lp.ghosts[dim])
                loss = ghost_count * 0.5
                lp.weights[dim_idx] *= math.exp(
                    -lp.eta * max(0.0, loss - uniform_prior))
            lp.weights /= lp.weights.sum()

    # ═══════════════════════════════════════════════════════════════
    #  Public helpers for external metadata injection
    # ═══════════════════════════════════════════════════════════════

    def set_block_meta(self, key: OffloadKey, **fields) -> None:
        """Inject per-block metadata (called by connector / spec)."""
        if key not in self._meta:
            self._meta[key] = {}
        self._meta[key].update(fields)

    def get_stats(self) -> dict:
        return dict(
            type="Proj21SAVERCachePolicy",
            total_evictions=self._total_evictions,
            eviction_counter=self._eviction_counter,
            registry_size=len(self._evicted_registry),
            block_count=len(self.blocks),
        )
