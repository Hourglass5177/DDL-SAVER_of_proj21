"""Ghost queue tracker — counterfactual regret for FTRL weight learning.

Tracks evicted blocks and detects "ghost hits" (re-access after eviction),
providing regret signals for per-dimension weight updates.

Ghost-hit blame is selective: only the top contributing dimensions to the
original eviction decision are penalised, preventing dilution of the
counterfactual signal across irrelevant dimensions.
"""

from __future__ import annotations

import math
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

    def __init__(
        self,
        max_registry: int = 512,
        blame_top_k: int = 3,
        feedback_half_life_steps: float = 64.0,
        min_feedback_weight: float = 0.01,
    ):
        if max_registry <= 0:
            raise ValueError("max_registry must be positive")
        if blame_top_k <= 0:
            raise ValueError("blame_top_k must be positive")
        if (
            not math.isfinite(feedback_half_life_steps)
            or feedback_half_life_steps <= 0.0
        ):
            raise ValueError("feedback_half_life_steps must be finite and positive")
        if (
            not math.isfinite(min_feedback_weight)
            or not 0.0 <= min_feedback_weight <= 1.0
        ):
            raise ValueError("min_feedback_weight must be finite and in [0, 1]")
        self.evicted_registry: OrderedDict[Any, dict] = OrderedDict()
        self.max_registry = int(max_registry)
        self.blame_top_k = int(blame_top_k)
        self.feedback_half_life_steps = float(feedback_half_life_steps)
        self.min_feedback_weight = float(min_feedback_weight)
        self.ghosts: dict[str, set[Any]] = {d: set() for d in _DIMS}
        self._pending_by_group: dict[int, dict[str, float]] = {}
        self.total_evictions: int = 0
        self.last_feedback_weight: float = 0.0

    def record_eviction(
        self,
        block_id: Any,
        layer: int = 0,
        token_start: int = 0,
        dimension_scores: Optional[dict[str, float]] = None,
        observation_step: int | None = None,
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
            # Only positive, finite contributions can have caused a
            # higher-is-more-evictable decision. Normalize their blame so one
            # ghost event has bounded total loss regardless of top-K.
            positive = [
                (dimension, float(score))
                for dimension, score in dimension_scores.items()
                if dimension in _DIMS
                and isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(float(score))
                and float(score) > 0.0
            ]
            ranked = sorted(
                positive, key=lambda kv: kv[1], reverse=True
            )
            selected = ranked[: self.blame_top_k]
            total = sum(score for _dimension, score in selected)
            blame_weights = {
                dimension: score / total
                for dimension, score in selected
            } if total > 0.0 else {"recency": 1.0}
        else:
            blame_weights = {"recency": 1.0}

        self.evicted_registry[block_id] = dict(
            layer=layer,
            step=(
                self.total_evictions
                if observation_step is None
                else max(0, int(observation_step))
            ),
            token_start=token_start,
            blame_weights=blame_weights,
        )
        if len(self.evicted_registry) > self.max_registry:
            self.evicted_registry.popitem(last=False)
        self.total_evictions += 1

    def check_ghost(
        self,
        block_id: Any,
        *,
        current_step: int | None = None,
    ) -> tuple[bool, int]:
        """Check if a re-accessed block was previously evicted (ghost hit).

        Only the dimensions that contributed to the original eviction
        decision are penalised.

        Returns (is_ghost, layer).
        """
        record = self.evicted_registry.pop(block_id, None)
        if record is None:
            self.last_feedback_weight = 0.0
            return False, 0

        layer = record.get("layer", 0)
        event_step = max(0, int(record.get("step", 0)))
        now_step = (
            self.total_evictions
            if current_step is None
            else max(event_step, int(current_step))
        )
        age_steps = max(0, now_step - event_step)
        feedback_weight = math.exp2(
            -age_steps / self.feedback_half_life_steps
        )
        if feedback_weight < self.min_feedback_weight:
            feedback_weight = 0.0
        self.last_feedback_weight = feedback_weight
        blame_weights = record.get("blame_weights", {"recency": 1.0})
        # Only penalise the dimensions that actually drove the eviction
        for dim, blame_share in blame_weights.items():
            if dim not in self.ghosts or feedback_weight <= 0.0:
                continue
            self.ghosts[dim].add(block_id)
            pending = self._pending_by_group.setdefault(
                layer, {dimension: 0.0 for dimension in _DIMS}
            )
            pending[dim] += feedback_weight * max(0.0, float(blame_share))
            # Decay: halve the set when it grows too large, keeping
            # recent entries (arbitrary subset retention via set pop).
            if len(self.ghosts[dim]) > 512:
                to_remove = list(self.ghosts[dim])[:256]
                for old in to_remove:
                    self.ghosts[dim].discard(old)
        return True, layer

    def consume_pending(self, layer: int) -> dict[str, float]:
        """Consume new ghost events for one position group exactly once."""
        return self._pending_by_group.pop(
            layer, {dimension: 0.0 for dimension in _DIMS}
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
        self.last_feedback_weight = 0.0
