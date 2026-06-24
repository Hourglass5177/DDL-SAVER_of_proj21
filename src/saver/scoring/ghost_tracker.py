"""Ghost queue tracker — counterfactual regret for FTRL weight learning.

Tracks evicted blocks and detects "ghost hits" (re-access after eviction),
providing regret signals for per-dimension weight updates.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

_DIMS = ["shared", "complete", "chain", "recency", "frequency", "cost", "phase", "size"]


class GhostTracker:
    """Tracks evicted blocks and ghost hits for FTRL counterfactual learning.

    - evicted_registry: OrderedDict of recently evicted blocks (max 512)
    - ghost queues: per-dimension sets of ghost-hit block IDs
    """

    def __init__(self, max_registry: int = 512):
        self.evicted_registry: OrderedDict[Any, dict] = OrderedDict()
        self.max_registry = max_registry
        self.ghosts: dict[str, set[Any]] = {d: set() for d in _DIMS}
        self.total_evictions: int = 0

    def record_eviction(self, block_id: Any, layer: int = 0,
                        token_start: int = 0) -> None:
        """Record a block eviction for ghost detection."""
        self.evicted_registry[block_id] = dict(
            layer=layer, step=self.total_evictions, token_start=token_start,
        )
        if len(self.evicted_registry) > self.max_registry:
            self.evicted_registry.popitem(last=False)
        self.total_evictions += 1

    def check_ghost(self, block_id: Any) -> tuple[bool, int]:
        """Check if a re-accessed block was previously evicted (ghost hit).

        Returns (is_ghost, layer).
        """
        record = self.evicted_registry.pop(block_id, None)
        if record is None:
            return False, 0

        layer = record.get("layer", 0)
        # Add to ALL dimension ghost queues
        for dim in _DIMS:
            self.ghosts[dim].add(block_id)
        return True, layer

    def get_ghost_counts(self) -> dict[str, int]:
        """Get ghost count per dimension."""
        return {d: len(self.ghosts[d]) for d in _DIMS}

    def clear(self) -> None:
        self.evicted_registry.clear()
        for d in _DIMS:
            self.ghosts[d].clear()
        self.total_evictions = 0
