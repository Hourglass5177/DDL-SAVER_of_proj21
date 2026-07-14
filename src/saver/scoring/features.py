"""SAVER feature extraction — 8-dim scoring features for KV cache blocks.

Framework-agnostic: works with simulator KVBlock, vLLM KVCacheBlock,
or any duck-typed block object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Single source of truth for SAVER scoring dimensions.
# ghost_tracker and ftrl_learner import this to stay in sync.
SAVER_DIMS = ("shared", "complete", "chain", "recency",
              "frequency", "cost", "phase", "size")

# Token-position group boundaries — shared by coordinator, ftrl_learner,
# and feature extraction so that every component agrees on prefix/body/decode
# ranges without diverging silently.
TOKEN_T0_BOUNDARY = 64       # critical warmup prefix (immutable during tests)
TOKEN_PREFIX_BOUNDARY = 256  # prefix ↔ body split
TOKEN_BODY_BOUNDARY = 1024   # body ↔ decode split


@dataclass
class ScoreFeatures:
    """8-dim SAVER scoring features for a single KV cache block.

    Higher score = more evictable. Lower score = protect.
    """
    shared: float = 0.0       # 1/(1+ref_count): high ref → low score → protect
    complete: float = 0.0     # 3.0 if request finished → high score → evict
    chain: float = 0.0        # 1/(1+dependent_count): more deps → low → protect
    recency: float = 0.0      # age/(step_counter+1): old → high → evict
    frequency: float = 0.0    # 1/(1+access_count): frequent → low → protect
    cost: float = 0.0         # 1/(1+token_count*0.1): large → low → protect
    phase: float = 0.0        # 0.0=prefix(protect), 1.0=decode(evict)
    size: float = 0.0         # token_count/64: large → high → evict

    @property
    def vector(self) -> list[float]:
        return [self.shared, self.complete, self.chain, self.recency,
                self.frequency, self.cost, self.phase, self.size]

    @property
    def total(self) -> float:
        return sum(self.vector)


_DEFAULT_WEIGHTS = [0.05, 0.25, 0.10, 0.15, 0.10, 0.05, 0.15, 0.15]


def extract_features(block: Any, current_step: int = 0,
                     finished_ids: set = None,
                     weights: list[float] = None,
                     return_dimensions: bool = False):
    """Extract 8-dim features and compute weighted SAVER score.

    Args:
        block: A KV block with duck-typed attributes.
        current_step: Current simulation/clock step for recency.
        finished_ids: Set of finished request IDs (for complete score).
        weights: 8-dim weight vector. Defaults to balanced weights.
        return_dimensions: If True, returns (dim_scores_dict, total).

    Returns:
        If return_dimensions=False: weighted SAVER score (float).
        If return_dimensions=True: (dict[str, float], float) where the
            dict maps each dimension name to its weighted contribution.
    """
    if weights is None:
        weights = _DEFAULT_WEIGHTS

    finished_ids = finished_ids or frozenset()
    dim_names = list(SAVER_DIMS)

    # Extract raw features via duck-typing
    ref_count = max(0, getattr(block, 'ref_count', 0))
    shared_degree = max(
        0, getattr(block, 'shared_prefix_degree', ref_count)
    )
    req_id = getattr(block, 'request_id', '')
    is_complete = bool(getattr(block, 'is_complete', False))
    ac = max(0, getattr(block, 'access_count', 0))
    ts = max(0, getattr(block, 'token_start', 0))
    tc = max(1, getattr(block, 'token_count', 16))
    last_step = max(0, getattr(block, 'last_access_step', 0))
    deps = max(0, getattr(block, 'dependent_count', 0))

    age = max(0, current_step - last_step)
    feats = ScoreFeatures(
        shared=1.0 / (1.0 + shared_degree),
        complete=3.0 if is_complete or req_id in finished_ids else 0.0,
        chain=1.0 / (1.0 + max(deps, 3 if ts < TOKEN_PREFIX_BOUNDARY else 0)),
        recency=min(1.0, age / max(1.0, current_step * 0.3 + 1)),
        frequency=1.0 / (1.0 + ac),
        cost=1.0 / (1.0 + tc * 0.1),
        phase=(0.0 if ts < TOKEN_PREFIX_BOUNDARY
               else min(1.0, (ts - TOKEN_PREFIX_BOUNDARY)
                        / (TOKEN_BODY_BOUNDARY - TOKEN_PREFIX_BOUNDARY))),
        size=tc / 64.0,
    )
    raw = feats.vector
    if len(weights) != 8:
        weights = _DEFAULT_WEIGHTS
    weighted = [w * r for w, r in zip(weights, raw)]
    total = sum(weighted)

    if return_dimensions:
        return (dict(zip(dim_names, weighted)), total)
    return total
