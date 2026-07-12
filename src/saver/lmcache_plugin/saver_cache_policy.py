"""SAVER FTRL Cache Policy — plugs into LMCache's POLICY_MAPPING.

Replaces LRU/LFU with SAVER's Ghost+FTRL+8-dim online-learning eviction.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import MutableMapping
from typing import Any, Optional

from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy
from src.saver.storage.base import Tier


class SAVERFTRLCachePolicy(BaseCachePolicy):
    """Eviction policy driven by SAVER's Ghost tracker + FTRL learner.

    Each block is scored on 8 dimensions (shared, complete, chain,
    recency, frequency, cost, phase, size).  The FTRL learner updates
    per-position-group weights online from ghost-hit feedback, and the
    Ghost tracker records evicted blocks to detect "should-have-kept"
    signals.

    To use, set ``cache_policy: "saver_ftrl"`` in LMCache config and
    ensure ``SAVERFTRLCachePolicy`` is registered in ``POLICY_MAPPING``.
    """

    def __init__(self) -> None:
        self._eviction_count = 0
        self._hit_count = 0
        self._ghost_hits = 0
        # SAVER strategy engine (initialised lazily to avoid import loops)
        self._engine: Optional[Any] = None
        self._ghost_tracker: Optional[Any] = None
        self._ftrl: Optional[Any] = None
        self._scorer: Optional[Any] = None
        self._pending_evictions: list = []  # for ghost tracking

    # ------------------------------------------------------------------
    # BaseCachePolicy interface
    # ------------------------------------------------------------------

    def init_mutable_mapping(self) -> MutableMapping:
        return OrderedDict()

    def update_on_hit(self, key, cache_dict: MutableMapping) -> None:
        self._hit_count += 1
        engine = self._get_engine()
        if engine is not None:
            try:
                engine.on_access(key)
            except Exception:
                pass

    def update_on_put(self, key) -> None:
        # The eviction engine learns from eviction/re-access pairs.  A put is
        # not an access and therefore deliberately does not create feedback.
        return None

    def update_on_force_evict(self, key) -> None:
        engine = self._get_engine()
        if engine is not None:
            try:
                engine.ghosts.record_eviction(key)
            except Exception:
                pass

    def get_evict_candidates(
        self,
        cache_dict: MutableMapping,
        num_candidates: int = 1,
    ) -> list:
        """Score all blocks with SAVER's 8-dim engine, return top-N."""
        if not cache_dict or num_candidates <= 0:
            return []

        engine = self._get_engine()
        if engine is None:
            # Fallback to LRU when SAVER engine is unavailable
            return list(cache_dict.keys())[:num_candidates]

        try:
            candidates = []
            for key, value in cache_dict.items():
                meta = dict(value) if isinstance(value, dict) else {}
                meta.setdefault("token_start", 0)
                meta.setdefault("token_count", 16)
                candidates.append((key, meta))
            selected = engine.select_victims(candidates, num_candidates, Tier.CPU)
            if selected:
                self._eviction_count += len(selected)
                return selected
        except Exception:
            pass

        # Fallback
        return list(cache_dict.keys())[:num_candidates]

    # ------------------------------------------------------------------
    # SAVER engine access (lazy)
    # ------------------------------------------------------------------

    def _get_engine(self):
        if self._engine is None:
            try:
                from src.saver.engine.eviction import SAVEREvictionEngine
                self._engine = SAVEREvictionEngine()
            except Exception:
                return None
        return self._engine

    def _get_ghost(self):
        if self._ghost_tracker is None:
            try:
                self._ghost_tracker = self._get_engine().ghosts
            except Exception:
                return None
        return self._ghost_tracker

    def _get_ftrl(self):
        if self._ftrl is None:
            try:
                from src.saver.scoring.ftrl_learner import FTRLLearner
                self._ftrl = FTRLLearner()
            except Exception:
                return None
        return self._ftrl

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        return {
            "evictions": self._eviction_count,
            "hits": self._hit_count,
            "ghost_hits": self._ghost_hits,
        }


def register_saver_policy():
    """Register SAVERFTRLCachePolicy in LMCache's POLICY_MAPPING.

    Call once before LMCache engine init.  After registration,
    ``cache_policy: "saver_ftrl"`` in the LMCache config YAML will
    select this policy.
    """
    from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING
    POLICY_MAPPING["SAVER_FTRL"] = SAVERFTRLCachePolicy
