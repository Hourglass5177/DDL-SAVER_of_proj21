"""SAVEREvictionPolicy — real-system SAVER eviction via LMCache BaseCachePolicy.

Position-aware per-group scoring with FTRL weight learning and ghost queues.
Uses CacheEngineKey.tags (via _parse_tag) for metadata access.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from typing import Any

import numpy as np

from lmcache.utils import CacheEngineKey
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy

from src.runtime.proj21_policy import _parse_tag, _kh, MetadataRegistry
from src.policy.saver_coordinator import SAVERCoordinator, WorkloadPhase

_ADAPTIVE_DIMS = ["shared", "complete", "chain", "recency", "frequency", "cost", "phase", "size"]


class SAVEREvictionLayerRS:
    """Per-position-group eviction sub-policy for the real system."""

    def __init__(self, layer_idx: int):
        self.layer_idx = layer_idx
        self.eta = 0.10
        self.exploration_rate = 0.05
        self.weights = self._init_weights()
        self.ghosts: dict[str, set[Any]] = {d: set() for d in _ADAPTIVE_DIMS}

    def _init_weights(self) -> np.ndarray:
        if self.layer_idx == 0:  # prefix (token_start < 256)
            w = np.array([0.05, 0.40, 0.05, 0.05, 0.05, 0.10, 0.25, 0.05], dtype=np.float64)
        elif self.layer_idx == 1:  # body
            w = np.array([0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10], dtype=np.float64)
        else:  # decode
            w = np.array([0.05, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.20], dtype=np.float64)
        return w / w.sum()


class SAVEREvictionPolicy(BaseCachePolicy):
    """SAVER eviction policy for the real system (LMCache BaseCachePolicy).

    Uses position-based pseudo-layers derived from token_start tag.
    Supports 8-dim scoring with FTRL online learning and ghost queues.
    """

    DIMS = _ADAPTIVE_DIMS

    def __init__(self, coordinator: SAVERCoordinator | None = None,
                 sample_size: int = 64, cold_start_steps: int = 50,
                 update_interval: int = 5, exploration_rate: float = 0.05):
        # Read coordinator from global config (LMCache constructs with no args)
        if coordinator is None:
            try:
                from src.runtime.proj21_policy import _get_proj21_config
                coordinator = _get_proj21_config("_coordinator", None)
            except ImportError:
                pass
        self.coordinator = coordinator
        # Self-register so coordinator.sync_signals() reaches us
        if self.coordinator is not None:
            self.coordinator.register_eviction(self)
        self.sample_size = sample_size
        self.cold_start_steps = cold_start_steps
        self.update_interval = update_interval
        self.exploration_rate = exploration_rate

        # Per-position-group sub-policies
        self.layer_policies: dict[int, SAVEREvictionLayerRS] = {
            0: SAVEREvictionLayerRS(0),
            1: SAVEREvictionLayerRS(1),
            2: SAVEREvictionLayerRS(2),
        }

        # Internal tracking
        self._access_count: dict[Any, int] = {}
        self._last_access: dict[Any, float] = {}
        self._max_ts: float = 1.0
        self._max_tc: float = 16.0
        self._step_counter: int = 0  # monotonic step counter for recency

        # Learning state
        self._total_evictions = 0
        self._eviction_counter = 0
        self._evicted_registry: dict[Any, dict] = {}
        self._registry_max_size = 512

        # Coordination
        self._loading_pressure = 0.0
        self._prefetch_pressure = 0.0
        self._workload_phase = None

    def set_coordination_signals(self, **signals) -> None:
        self._loading_pressure = signals.get("loading_pressure", 0.0)
        self._prefetch_pressure = signals.get("prefetch_pressure", 0.0)
        self._workload_phase = signals.get("workload_phase", None)

    # ═══════════════════════════════════════════════════════════════
    #  BaseCachePolicy interface
    # ═══════════════════════════════════════════════════════════════

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)
        h = _kh(key)
        self._step_counter += 1
        self._access_count[h] = self._access_count.get(h, 0) + 1
        self._last_access[h] = self._step_counter
        # Ghost hit detection: was this key previously evicted?
        record = self._evicted_registry.pop(h, None)
        if record:
            layer = record.get("layer", 0)
            # Per-dimension ghost tracking (always run, internal bookkeeping)
            lp = self.layer_policies.get(layer)
            if lp:
                for dim_idx in range(len(_ADAPTIVE_DIMS)):
                    lp.ghosts[_ADAPTIVE_DIMS[dim_idx]].add(h)
            # Coordinator regret recording (requires coordinator)
            if self.coordinator:
                self.coordinator.record_eviction_regret(1.0, layer)

    def update_on_put(self, key):
        h = _kh(key)
        self._step_counter += 1
        self._access_count.setdefault(h, 0)
        self._last_access.setdefault(h, self._step_counter)

    def update_on_force_evict(self, key):
        h = _kh(key)
        self._access_count.pop(h, None)
        self._last_access.pop(h, None)

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        if not cache_dict:
            return []

        # Position-based grouping
        groups: dict[int, list] = {0: [], 1: [], 2: []}
        for k in cache_dict:
            ts_str = _parse_tag(k, "token_start")
            ts = int(ts_str) if ts_str else 0
            if ts < 256:
                groups[0].append(k)
            elif ts < 1024:
                groups[1].append(k)
            else:
                groups[2].append(k)

        # Per-group scoring
        candidates: list[tuple[float, Any]] = []
        import random as _random

        for gid, keys in groups.items():
            if not keys:
                continue
            lp = self.layer_policies.get(gid)
            if lp is None:
                continue

            K = min(self.sample_size, len(keys))
            sample = _random.sample(keys, K) if K < len(keys) else list(keys)

            for k in sample:
                score = self._score_key(k, gid, lp)
                candidates.append((score, k))

        candidates.sort(key=lambda x: x[0], reverse=True)

        # RLT-inspired exploration: randomly pick a block occasionally
        if self.exploration_rate > 0 and len(cache_dict) > 1:
            import random as _random
            if _random.random() < self.exploration_rate:
                result = [_random.choice(list(cache_dict.keys()))]
                self._record_eviction(result[0])
                return result

        # Record eviction (internal bookkeeping always runs)
        result = [k for _, k in candidates[:num_candidates]]
        if result:
            self._record_eviction(result[0])
        return result

    def _score_key(self, key, group_id: int, lp: SAVEREvictionLayerRS) -> float:
        """Compute 8-dim weighted score for a CacheEngineKey."""
        h = _kh(key)

        # Read metadata from tags (with falls)
        rc_str = _parse_tag(key, "ref_count")
        ref_count = int(rc_str) if rc_str else 0
        phase_tag = _parse_tag(key, "request_phase")
        is_finished = 1.0 if phase_tag == "finished" else 0.0
        ts_str = _parse_tag(key, "token_start")
        ts = int(ts_str) if ts_str else 0
        tc_str = _parse_tag(key, "token_count")
        tc = int(tc_str) if tc_str else 16
        ac = self._access_count.get(h, 0)

        # Raw scores using real tag data
        shared = 1.0 / (1.0 + ref_count)
        complete = 3.0 if is_finished > 0.5 else 0.0  # SAVER finished-boost
        # chain: use token_start as proxy — early blocks have more dependents
        chain = max(0.0, 1.0 - min(1.0, ts / 2048.0))
        # recency: age-based (matches simulator's age/step-based recency)
        last_step = self._last_access.get(h, 0)
        age = max(0, self._step_counter - last_step)
        recency = min(1.0, age / max(1.0, self._step_counter * 0.3 + 1))
        frequency = 1.0 / (1.0 + ac)
        cost = 1.0 / (1.0 + tc * 0.1)
        phase = 0.0 if ts < 256 else min(1.0, (ts - 256) / 768.0)
        size = tc / 64.0

        raw = dict(shared=shared, complete=complete, chain=chain,
                   recency=recency, frequency=frequency, cost=cost,
                   phase=phase, size=size)

        total = sum(lp.weights[i] * raw[d] for i, d in enumerate(_ADAPTIVE_DIMS))

        # Cold-start blend
        if self._total_evictions < self.cold_start_steps:
            static = sum(0.125 * raw[d] for d in _ADAPTIVE_DIMS)
            alpha = self._total_evictions / self.cold_start_steps
            total = (1 - alpha) * static + alpha * total

        # Loading pressure modulation
        if self._loading_pressure > 0.2:
            total *= (1.0 + self._loading_pressure * 0.3)

        return total

    def _record_eviction(self, key) -> None:
        self._step_counter += 1
        ts_str = _parse_tag(key, "token_start")
        ts = int(ts_str) if ts_str else 0
        group = 0 if ts < 256 else (1 if ts < 1024 else 2)

        self._evicted_registry[_kh(key)] = {"layer": group, "step": self._total_evictions}
        if len(self._evicted_registry) > self._registry_max_size:
            self._evicted_registry.pop(next(iter(self._evicted_registry)))
        self._total_evictions += 1
        self._eviction_counter += 1

        if self._eviction_counter >= self.update_interval:
            self._update_weights()
            self._eviction_counter = 0

    def _update_weights(self) -> None:
        for layer, lp in self.layer_policies.items():
            uniform_prior = 0.01
            for dim_idx, dim in enumerate(_ADAPTIVE_DIMS):
                ghost_count = len(lp.ghosts[dim])
                loss = ghost_count * 0.5
                lp.weights[dim_idx] *= math.exp(-lp.eta * max(0, loss - uniform_prior))
            lp.weights /= lp.weights.sum()

    def get_stats(self) -> dict:
        return {"type": "SAVEREviction", "total_evictions": self._total_evictions}
