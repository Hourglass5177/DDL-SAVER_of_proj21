"""Proj21 policy layer — LMCache BaseCachePolicy subclasses.

Translates simulator eviction strategies to LMCache's cache policy
interface.  Registered into LMCache's ``POLICY_MAPPING`` at import time
so that connecting via ``kv_connector_extra_config`` with

    proj21.eviction_policy = "proj21-hybrid"   (or any other key)

automatically selects our custom policy.

Architecture:
    This file is independent of vLLM — it depends only on LMCache.
    ``proj21_connector.py`` reads configuration and triggers policy
    selection, but the policy logic lives here.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from typing import Any

from lmcache.utils import CacheEngineKey
from lmcache.v1.storage_backend.cache_policy.base_policy import (
    BaseCachePolicy,
    KeyType,
)

# ── helpers ──────────────────────────────────────────────────────────

def _parse_tag(key: CacheEngineKey, prefix: str) -> str | None:
    """Extract a tagged value from CacheEngineKey.tags."""
    if key.tags:
        for tag in key.tags:
            if tag.startswith(prefix + "="):
                return tag[len(prefix) + 1:]
    return None


def _make_tags(**kwargs) -> tuple[str, ...]:
    """Build a tags tuple from keyword arguments."""
    return tuple(f"{k}={v}" for k, v in kwargs.items() if v is not None)


# ── policies ────────────────────────────────────────────────────────


class Proj21LRUPolicy(BaseCachePolicy):
    """LRU baseline — identical to LMCache's built-in LRU."""

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass

    def update_on_force_evict(self, key):
        pass

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        candidates = []
        for k in cache_dict:
            if len(candidates) >= num_candidates:
                break
            candidates.append(k)
        return candidates


class Proj21LFUPolicy(BaseCachePolicy):
    """LFU — evict least frequently accessed blocks."""

    def __init__(self):
        self._freq: dict[Any, int] = {}

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        h = key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)
        self._freq[h] = self._freq.get(h, 0) + 1

    def update_on_put(self, key):
        h = key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)
        self._freq.setdefault(h, 0)

    def update_on_force_evict(self, key):
        h = key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)
        self._freq.pop(h, None)

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        scored = []
        for k in cache_dict:
            h = k.chunk_hash if isinstance(k, CacheEngineKey) else hash(k)
            scored.append((self._freq.get(h, 0), k))
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21SharedAwarePolicy(BaseCachePolicy):
    """Evict blocks with lowest ref_count first.

    Reads ``ref_count`` from CacheEngineKey.tags.
    """

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass

    def update_on_force_evict(self, key):
        pass

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        scored = []
        for k in cache_dict:
            rc_str = _parse_tag(k, "ref_count") if isinstance(k, CacheEngineKey) else None
            rc = int(rc_str) if rc_str else 0
            scored.append((rc, k))
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21PhaseAwarePolicy(BaseCachePolicy):
    """Evict blocks from finished requests and decode-phase blocks first.

    Reads ``request_phase`` from CacheEngineKey.tags.
    """

    # Priority: finished=0, active-decode=1, active-prefill=2
    _PHASE_PRIORITY = {"finished": 0, "decode": 1, "prefill": 2}

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass

    def update_on_force_evict(self, key):
        pass

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        scored = []
        for k in cache_dict:
            phase = _parse_tag(k, "request_phase") if isinstance(k, CacheEngineKey) else None
            priority = self._PHASE_PRIORITY.get(phase or "decode", 1)
            scored.append((priority, k))
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21PrefixChainPolicy(BaseCachePolicy):
    """Evict leaf nodes first — preserve blocks with chain dependents.

    Reads ``parent_chunk_hash`` from CacheEngineKey.tags.
    """

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass

    def update_on_force_evict(self, key):
        pass

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        # Count dependents: how many blocks list each hash as parent
        dependents: dict[str, int] = {}
        for k in cache_dict:
            if isinstance(k, CacheEngineKey):
                parent = _parse_tag(k, "parent_chunk_hash")
                if parent:
                    dependents[parent] = dependents.get(parent, 0) + 1

        scored = []
        for k in cache_dict:
            ch = str(k.chunk_hash) if isinstance(k, CacheEngineKey) else ""
            n_deps = dependents.get(ch, 0)
            scored.append((n_deps, k))
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21SIEVEPolicy(BaseCachePolicy):
    """SIEVE — simpler than LRU, stronger in practice (Yang et al., NSDI 2023).

    Maintains a hand pointer and visited flags.  Unvisited blocks are
    immediate eviction candidates.  Frequently-accessed blocks survive
    because they keep getting re-visited.
    """

    def __init__(self):
        self._hand_idx: int = 0
        self._visited: dict[Any, bool] = {}

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)
        h = self._kh(key)
        self._visited[h] = True

    def update_on_put(self, key):
        h = self._kh(key)
        self._visited.setdefault(h, False)

    def update_on_force_evict(self, key):
        h = self._kh(key)
        self._visited.pop(h, None)

    @staticmethod
    def _kh(key) -> Any:
        return key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        keys = list(cache_dict.keys())
        if not keys:
            return []
        n = len(keys)
        candidates = []
        start = self._hand_idx % n
        for i in range(n):
            idx = (start + i) % n
            k = keys[idx]
            h = self._kh(k)
            if not self._visited.get(h, False):
                candidates.append(k)
                self._hand_idx = (idx + 1) % n
                if len(candidates) >= num_candidates:
                    break
            else:
                self._visited[h] = False  # second chance used up
        # If all visited, evict the first
        if not candidates:
            candidates = keys[:num_candidates]
            self._hand_idx = (start + num_candidates) % n
        return candidates


class Proj21CostAwarePolicy(BaseCachePolicy):
    """Cost-aware eviction — prefer evicting cheap-to-reload blocks.

    Large blocks (high token_count) are expensive to recompute → preserved.
    Small blocks → evicted first.
    """

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)

    def update_on_put(self, key):
        pass

    def update_on_force_evict(self, key):
        pass

    @staticmethod
    def _token_count(key) -> int:
        if isinstance(key, CacheEngineKey):
            tc = _parse_tag(key, "token_count")
            return int(tc) if tc else 16
        return 16

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        scored = [(self._token_count(k), k) for k in cache_dict]
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21HyperbolicPolicy(BaseCachePolicy):
    """Hyperbolic Caching — evict by access_count / time_in_cache.

    Uses random sampling (64 candidates) for O(sample_size) eviction.
    Lower priority → evict first.
    """

    def __init__(self, sample_size: int = 64):
        self.sample_size = max(1, sample_size)
        self._access_count: dict[Any, int] = {}
        self._insert_time: dict[Any, float] = {}

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)
        h = self._kh(key)
        self._access_count[h] = self._access_count.get(h, 0) + 1

    def update_on_put(self, key):
        h = self._kh(key)
        self._access_count.setdefault(h, 0)
        self._insert_time.setdefault(h, time.time())

    def update_on_force_evict(self, key):
        h = self._kh(key)
        self._access_count.pop(h, None)
        self._insert_time.pop(h, None)

    @staticmethod
    def _kh(key) -> Any:
        return key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        import random
        keys = list(cache_dict.keys())
        n = len(keys)
        if n <= self.sample_size:
            sample = keys
        else:
            sample = random.sample(keys, self.sample_size)
        now = time.time()
        scored = []
        for k in sample:
            h = self._kh(k)
            age = max(1.0, now - self._insert_time.get(h, now) + 1.0)
            priority = self._access_count.get(h, 0) / age
            scored.append((priority, k))
        scored.sort(key=lambda x: x[0])
        return [k for _, k in scored[:num_candidates]]


class Proj21HybridEvictionPolicy(BaseCachePolicy):
    """Multi-factor weighted scoring — 8 dimensions.

    Reads metadata tags and scores each block.  Lower score = evict first.
    Default weights match the simulator's HybridEviction.
    """

    DIMS = ["shared", "complete", "chain", "recency",
            "frequency", "cost", "phase", "size"]

    def __init__(self, weights: dict[str, float] | None = None):
        if weights is None:
            weights = dict(shared=0.25, complete=0.15, chain=0.15, recency=0.10,
                           frequency=0.10, cost=0.10, phase=0.05, size=0.10)
        total = sum(weights.values())
        self.weights = {d: weights.get(d, 0.1) / total for d in self.DIMS}
        self._access_count: dict[Any, int] = {}
        self._last_access: dict[Any, float] = {}
        self._insert_time: dict[Any, float] = {}

    def init_mutable_mapping(self):
        return OrderedDict()

    def update_on_hit(self, key, cache_dict):
        cache_dict.move_to_end(key)
        h = self._key_hash(key)
        self._access_count[h] = self._access_count.get(h, 0) + 1
        self._last_access[h] = time.time()

    def update_on_put(self, key):
        h = self._key_hash(key)
        self._access_count.setdefault(h, 0)
        self._insert_time.setdefault(h, time.time())

    def update_on_force_evict(self, key):
        h = self._key_hash(key)
        self._access_count.pop(h, None)
        self._last_access.pop(h, None)
        self._insert_time.pop(h, None)

    @staticmethod
    def _key_hash(key) -> Any:
        return key.chunk_hash if isinstance(key, CacheEngineKey) else hash(key)

    def _read_metadata(self, key: CacheEngineKey) -> dict[str, float]:
        """Extract scoring features from CacheEngineKey.tags."""
        m: dict[str, float] = {}
        m["shared"] = float(_parse_tag(key, "ref_count") or 0)
        phase = _parse_tag(key, "request_phase") or ""
        m["complete"] = 1.0 if phase == "finished" else 0.0
        m["chain"] = float(_parse_tag(key, "dependent_count") or 0)
        m["phase"] = float(_parse_tag(key, "token_start") or 0)
        m["size"] = float(_parse_tag(key, "token_count") or 16)
        return m

    def get_evict_candidates(self, cache_dict, num_candidates=1):
        now = time.time()
        # Collect raw scores for normalization
        raw: dict[str, dict[Any, float]] = {d: {} for d in self.DIMS}
        hashes = []

        for k in cache_dict:
            h = self._key_hash(k)
            hashes.append(h)
            meta = self._read_metadata(k) if isinstance(k, CacheEngineKey) else {}

            raw["shared"][h] = 1.0 / (1.0 + meta.get("shared", 0))
            raw["complete"][h] = meta.get("complete", 0)
            raw["chain"][h] = 1.0 / (1.0 + meta.get("chain", 0))
            raw["recency"][h] = float(self._last_access.get(h, now))
            raw["frequency"][h] = 1.0 / (1.0 + self._access_count.get(h, 0))
            raw["cost"][h] = 1.0 / (1.0 + meta.get("size", 16))
            raw["phase"][h] = meta.get("phase", 0)
            raw["size"][h] = 1.0 / (1.0 + meta.get("size", 16))

        # Min-max normalize each dimension
        norm: dict[str, dict[Any, float]] = {}
        for d in self.DIMS:
            vals = list(raw[d].values())
            vmin, vmax = min(vals), max(vals)
            rng = vmax - vmin if vmax > vmin else 1.0
            norm[d] = {h: (raw[d][h] - vmin) / rng for h in hashes}

        # Weighted score (lower = evict first)
        scored = []
        for h in hashes:
            score = sum(self.weights[d] * norm[d][h] for d in self.DIMS)
            scored.append((score, h))

        scored.sort(key=lambda x: x[0])
        # Map back to keys
        hash_to_key = {self._key_hash(k): k for k in cache_dict}
        return [hash_to_key[h] for _, h in scored[:num_candidates] if h in hash_to_key]


class Proj21AdaptiveHybridPolicy(Proj21HybridEvictionPolicy):
    """Online adaptive multi-factor scoring with EG weight updates.

    Extends Proj21HybridEvictionPolicy with ghost-queue counterfactual
    learning.  Weights are updated online using exponentiated gradient
    from observed cache hits/misses.
    """

    def __init__(self, learning_rate: float = 0.1,
                 exploration_rate: float = 0.05):
        super().__init__()
        self.eta = learning_rate
        self.exploration_rate = exploration_rate
        self._ghost: deque[Any] = deque(maxlen=256)
        self._ghost_hits: dict[str, int] = {d: 0 for d in self.DIMS}
        self._loss_acc: dict[str, float] = {d: 0.0 for d in self.DIMS}
        self._update_counter: int = 0

    def update_on_force_evict(self, key):
        super().update_on_force_evict(key)
        h = self._key_hash(key)
        self._ghost.append(h)

    def update_on_hit(self, key, cache_dict):
        super().update_on_hit(key, cache_dict)
        h = self._key_hash(key)
        # Ghost hit: this block was previously evicted
        if h in self._ghost:
            # Penalize the dimension most responsible
            # (simplified: penalize all proportionally to current weight)
            for d in self.DIMS:
                self._loss_acc[d] += self.weights[d]
                self._ghost_hits[d] += 1
            self._ghost.remove(h)
        else:
            # Reward: small decay on ghost misses
            for d in self.DIMS:
                self._loss_acc[d] = max(0.0, self._loss_acc[d] - 0.001)

        self._update_counter += 1
        if self._update_counter >= 20:
            self._update_weights()
            self._update_counter = 0

    def _update_weights(self):
        """Exponentiated gradient update."""
        for d in self.DIMS:
            self._loss_acc[d] += 0.01  # prevent collapse
            self.weights[d] *= math.exp(-self.eta * self._loss_acc[d])
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {d: w / total for d, w in self.weights.items()}
        else:
            self.weights = {d: 1.0 / len(self.DIMS) for d in self.DIMS}
        for d in self.DIMS:
            self._loss_acc[d] = 0.0


# ═══════════════════════════════════════════════════════════════════════
# Loading policy layer — load-vs-recompute decisions
# ═══════════════════════════════════════════════════════════════════════


class Proj21LoadingPolicy:
    """Stateless loading decision maker.

    Called by the connector in ``get_num_new_matched_tokens()``.
    Returns ``True`` to accept LMCache hit, ``False`` to reject
    (force recompute).
    """

    def should_load(self, hit_tokens: int, total_tokens: int,
                    load_cost_us: float = 0.0,
                    recompute_cost_us: float = 0.0,
                    is_finished: bool = False,
                    is_decode_phase: bool = False) -> bool:
        raise NotImplementedError


class AlwaysLoadPolicy(Proj21LoadingPolicy):
    """Always accept LMCache cache hits."""

    def should_load(self, hit_tokens, total_tokens, **kwargs):
        return True


class ThresholdLoadPolicy(Proj21LoadingPolicy):
    """Reject cache hits below a minimum token threshold."""

    def __init__(self, min_tokens: int = 256):
        self.min_tokens = min_tokens

    def should_load(self, hit_tokens, total_tokens, **kwargs):
        return hit_tokens >= self.min_tokens


class CompletionAwareLoadPolicy(Proj21LoadingPolicy):
    """Reject cache hits for blocks from finished requests."""

    def should_load(self, hit_tokens, total_tokens, **kwargs):
        if kwargs.get("is_finished"):
            return False
        return True


class CostAwareLoadPolicy(Proj21LoadingPolicy):
    """Reject cache hit when recompute is cheaper than loading."""

    def __init__(self, safety_margin: float = 1.2):
        self.safety_margin = safety_margin

    def should_load(self, hit_tokens, total_tokens, **kwargs):
        load_cost = kwargs.get("load_cost_us", 0.0)
        recompute_cost = kwargs.get("recompute_cost_us", 0.0)
        if load_cost <= 0 or recompute_cost <= 0:
            return True  # no cost info → default to load
        return load_cost <= recompute_cost * self.safety_margin


class AdaptiveLoadPolicy(Proj21LoadingPolicy):
    """Online adaptive threshold — EG weight update for load-vs-recompute.

    Tracks decisions and adjusts the safety margin based on feedback.
    """

    def __init__(self, learning_rate: float = 0.1):
        self.eta = learning_rate
        self.safety_margin: float = 1.2
        self._load_regret: float = 0.0
        self._recompute_regret: float = 0.0
        self._decision_log: dict[str, dict] = {}
        self._update_count: int = 0

    def should_load(self, hit_tokens, total_tokens, **kwargs):
        load_cost = kwargs.get("load_cost_us", 0.0)
        recompute_cost = kwargs.get("recompute_cost_us", 0.0)
        if load_cost <= 0 or recompute_cost <= 0:
            return True
        return load_cost <= recompute_cost * self.safety_margin

    def on_load_result(self, request_id: str, latency_us: float,
                       was_worth_it: bool):
        """Feedback: was loading the right decision?"""
        self._decision_log[request_id] = {
            "decision": "load", "latency": latency_us,
            "worth_it": was_worth_it,
        }
        if not was_worth_it:
            self._load_regret += 1.0
        self._maybe_update()

    def on_recompute_result(self, request_id: str, latency_us: float,
                            would_have_loaded: bool):
        """Feedback: was recomputing the right decision?"""
        self._decision_log[request_id] = {
            "decision": "recompute", "latency": latency_us,
            "would_load": would_have_loaded,
        }
        if would_have_loaded:
            self._recompute_regret += 0.5
        self._maybe_update()

    def _maybe_update(self):
        self._update_count += 1
        if self._update_count >= 20:
            # EG update: adjust safety_margin based on regret ratio
            load_w = math.exp(-self.eta * self._load_regret)
            recompute_w = math.exp(-self.eta * self._recompute_regret)
            total = load_w + recompute_w
            if total > 0:
                self.safety_margin = load_w / max(recompute_w, 1e-6)
                self.safety_margin = max(0.5, min(self.safety_margin, 5.0))
            self._load_regret = 0.0
            self._recompute_regret = 0.0
            self._update_count = 0


LOAD_POLICIES: dict[str, type[Proj21LoadingPolicy]] = {
    "always-load": AlwaysLoadPolicy,
    "threshold-load": ThresholdLoadPolicy,
    "completion-aware-load": CompletionAwareLoadPolicy,
    "cost-aware-load": CostAwareLoadPolicy,
    "adaptive-load": AdaptiveLoadPolicy,
}


# ═══════════════════════════════════════════════════════════════════════
# Prefetch policy layer — proactive cache warming at request arrival
# ═══════════════════════════════════════════════════════════════════════


class Proj21PrefetchPolicy:
    """Prefetch policy — decides which chunks to proactively warm.

    Called when a request arrives (via ``get_num_new_matched_tokens``).
    Returns a list of chunk hashes to prefetch-lookup from LMCache.
    The actual retrieval is handled by LMCache's async load path.
    """

    def prefetch_candidates(self, request_chunk_hashes: list[str],
                            lookup_fn) -> int:
        """Return number of chunks to prefetch-lookup for this request.

        Args:
            request_chunk_hashes: The chunk hashes this request will need.
            lookup_fn: LMCache's lookup function to trigger retrieval.

        Returns:
            Number of chunks successfully issued for prefetch.
        """
        raise NotImplementedError


class NoPrefetchPolicy(Proj21PrefetchPolicy):
    """Baseline — never prefetch."""

    def prefetch_candidates(self, request_chunk_hashes, lookup_fn):
        return 0


class SequentialPrefetchPolicy(Proj21PrefetchPolicy):
    """Prefetch all chunks sequentially — warm entire prefix chain."""

    def prefetch_candidates(self, request_chunk_hashes, lookup_fn):
        count = 0
        for ch in request_chunk_hashes:
            try:
                result = lookup_fn(ch)
                if result is not None:
                    count += 1
            except Exception:
                pass
        return count


class PriorityAwarePrefetchPolicy(Proj21PrefetchPolicy):
    """Prefetch chunks with highest sharing potential first.

    Chunks at the start of the chain (system prompt, tool descriptions)
    are most likely shared across requests → prefetch them first.
    """

    def __init__(self, lead_count: int = 16):
        self.lead_count = lead_count

    def prefetch_candidates(self, request_chunk_hashes, lookup_fn):
        # First N chunks are most likely shared (system prompt, etc.)
        lead = request_chunk_hashes[:self.lead_count]
        count = 0
        for ch in lead:
            try:
                result = lookup_fn(ch)
                if result is not None:
                    count += 1
            except Exception:
                pass
        return count


class AdaptivePrefetchPolicy(Proj21PrefetchPolicy):
    """Online adaptive — adjust prefetch count based on hit rate."""

    def __init__(self, initial_count: int = 8):
        self.count = initial_count
        self._hits: int = 0
        self._issued: int = 0
        self._last_update: int = 0

    def prefetch_candidates(self, request_chunk_hashes, lookup_fn):
        issued = 0
        for ch in request_chunk_hashes[:self.count]:
            try:
                result = lookup_fn(ch)
                if result is not None:
                    self._hits += 1
                    issued += 1
            except Exception:
                pass
        self._issued += 1
        self._last_update += 1
        if self._last_update >= 20:
            hit_rate = self._hits / max(1, self._issued * self.count)
            if hit_rate > 0.7:
                self.count = min(64, self.count + 2)
            elif hit_rate < 0.3:
                self.count = max(2, self.count - 2)
            self._hits = 0
            self._issued = 0
            self._last_update = 0
        return issued


PREFETCH_POLICIES: dict[str, type[Proj21PrefetchPolicy]] = {
    "no-prefetch": NoPrefetchPolicy,
    "sequential": SequentialPrefetchPolicy,
    "priority-aware": PriorityAwarePrefetchPolicy,
    "adaptive": AdaptivePrefetchPolicy,
}


# ── policy registry ──────────────────────────────────────────────────

PROJ21_POLICIES: dict[str, type[BaseCachePolicy]] = {
    "proj21-lru": Proj21LRUPolicy,
    "proj21-lfu": Proj21LFUPolicy,
    "proj21-shared-aware": Proj21SharedAwarePolicy,
    "proj21-phase-aware": Proj21PhaseAwarePolicy,
    "proj21-prefix-chain": Proj21PrefixChainPolicy,
    "proj21-sieve": Proj21SIEVEPolicy,
    "proj21-cost-aware": Proj21CostAwarePolicy,
    "proj21-hyperbolic": Proj21HyperbolicPolicy,
    "proj21-hybrid": Proj21HybridEvictionPolicy,
    "proj21-adaptive-hybrid": Proj21AdaptiveHybridPolicy,
}


def register_proj21_policies() -> None:
    """Inject our policies into LMCache's POLICY_MAPPING.

    Call once at connector init.  After this, LMCache's cache_policy
    config can use ``"proj21-hybrid"`` etc.
    """
    from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING
    for name, cls in PROJ21_POLICIES.items():
        POLICY_MAPPING[name.upper()] = cls
