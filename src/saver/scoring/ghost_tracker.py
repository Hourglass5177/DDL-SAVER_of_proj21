"""Ghost queue tracker — counterfactual regret for FTRL weight learning.

Tracks evicted blocks and detects "ghost hits" (re-access after eviction),
providing regret signals for per-dimension weight updates.

Ghost-hit blame is selective: only the top contributing dimensions to the
original eviction decision are penalised, preventing dilution of the
counterfactual signal across irrelevant dimensions.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

from src.saver.scoring.features import SAVER_DIMS as _DIMS


class GhostTracker:
    """Tracks evicted blocks and ghost hits for FTRL counterfactual learning.

    - evicted_registry: OrderedDict of recently evicted blocks (max 512)
    - ghost queues: per-dimension sets of ghost-hit block IDs
    - selective blaming: only top-K contributing dimensions are penalised
      on ghost hit, respecting the actual eviction decision.
    """

    def __init__(self, max_registry: int = 512, blame_top_k: int = 3):
        self.evicted_registry: OrderedDict[Any, dict] = OrderedDict()
        self.max_registry = max_registry
        self.blame_top_k = blame_top_k
        self.ghosts: dict[str, set[Any]] = {d: set() for d in _DIMS}
        self._pending_by_group: dict[int, dict[str, int]] = {}
        self.total_evictions: int = 0

    def record_eviction(
        self,
        block_id: Any,
        layer: int = 0,
        token_start: int = 0,
        dimension_scores: Optional[dict[str, float]] = None,
    ) -> None:
        """Record a block eviction for ghost detection.

        Args:
            block_id: The evicted block identifier.
            layer: Position group (0=prefix, 1=body, 2=decode).
            token_start: Token offset of the block.
            dimension_scores: Optional per-dimension score dict. Only the
                *top blame_top_k* dimensions (highest scores, i.e. most
                evictable) will be penalised on a ghost hit. If omitted,
                recency is used as the single blame dimension (the safest
                conservative default).
        """
        if dimension_scores:
            # Keep only the top-k dimension names (highest score = most evictable)
            ranked = sorted(
                dimension_scores.items(), key=lambda kv: kv[1], reverse=True
            )
            blame_dims = [d for d, _ in ranked[: self.blame_top_k]]
        else:
            blame_dims = ["recency"]

        self.evicted_registry[block_id] = dict(
            layer=layer,
            step=self.total_evictions,
            token_start=token_start,
            blame_dims=blame_dims,
        )
        if len(self.evicted_registry) > self.max_registry:
            self.evicted_registry.popitem(last=False)
        self.total_evictions += 1

    def check_ghost(self, block_id: Any) -> tuple[bool, int]:
        """Check if a re-accessed block was previously evicted (ghost hit).

        Only the dimensions that contributed to the original eviction
        decision are penalised.

        Returns (is_ghost, layer).
        """
        record = self.evicted_registry.pop(block_id, None)
        if record is None:
            return False, 0

        layer = record.get("layer", 0)
        blame_dims = record.get("blame_dims", ["recency"])
        # Only penalise the dimensions that actually drove the eviction
        for dim in blame_dims:
            self.ghosts[dim].add(block_id)
            pending = self._pending_by_group.setdefault(
                layer, {dimension: 0 for dimension in _DIMS}
            )
            pending[dim] += 1
            # Decay: halve the set when it grows too large, keeping
            # recent entries (arbitrary subset retention via set pop).
            if len(self.ghosts[dim]) > 512:
                to_remove = list(self.ghosts[dim])[:256]
                for old in to_remove:
                    self.ghosts[dim].discard(old)
        return True, layer

    def consume_pending(self, layer: int) -> dict[str, int]:
        """Consume new ghost events for one position group exactly once."""
        return self._pending_by_group.pop(
            layer, {dimension: 0 for dimension in _DIMS}
        )

    def get_ghost_counts(self) -> dict[str, int]:
        """Get ghost count per dimension."""
        return {d: len(self.ghosts[d]) for d in _DIMS}

    def clear(self) -> None:
        self.evicted_registry.clear()
        for d in _DIMS:
            self.ghosts[d].clear()
        self._pending_by_group.clear()
        self.total_evictions = 0
