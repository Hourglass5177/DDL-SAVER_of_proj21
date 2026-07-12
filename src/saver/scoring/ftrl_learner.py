"""FTRL online learner — Follow The Regularized Leader weight adaptation.

Uses ghost-queue counterfactual regret to update per-dimension weights.
"""

from __future__ import annotations

import math

import numpy as np

from src.saver.scoring.features import (
    SAVER_DIMS as _DIMS,
    TOKEN_PREFIX_BOUNDARY,
    TOKEN_BODY_BOUNDARY,
)


class FTRLLearner:
    """FTRL weight learner for per-position-group sub-policies.

    Each group (prefix/body/decode) has its own 8-dim weight vector.
    Ghost hits on a dimension increase its loss → weight shrinks.
    """

    def __init__(self, num_groups: int = 3, eta: float = 0.10,
                 uniform_prior: float = 0.01):
        self.num_groups = num_groups
        self.eta = eta
        self.uniform_prior = uniform_prior
        self.weights: list[np.ndarray] = [
            self._init_weights(g) for g in range(num_groups)
        ]

    def _init_weights(self, group_idx: int) -> np.ndarray:
        """Initialize weights per position group."""
        if group_idx == 0:  # prefix
            # chain=0.25: amplifies the inherent ts<256 protection (1/(1+3)=0.25)
            #   so prefix blocks resist eviction from cold start.
            # complete=0.10: reduced from 0.40 — this dimension is always 0
            #   during eviction (no finished_ids passed), so high weight was dead.
            # phase=0.20: prefix blocks naturally at phase=0 (protective).
            w = np.array([0.05, 0.10, 0.25, 0.05, 0.05, 0.10, 0.20, 0.05])
        elif group_idx == 1:  # body
            w = np.array([0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10])
        else:  # decode
            w = np.array([0.05, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.20])
        return w / w.sum()

    def update(self, group_idx: int, ghost_counts: dict[str, int]) -> None:
        """Update weights for one group based on ghost counts."""
        if group_idx >= self.num_groups:
            return
        w = self.weights[group_idx]
        for i, dim in enumerate(_DIMS):
            loss = ghost_counts.get(dim, 0) * 0.5
            w[i] *= math.exp(-self.eta * max(0.0, loss - self.uniform_prior))
        w /= w.sum()

    def get_weights(self, group_idx: int) -> np.ndarray:
        return self.weights[group_idx]

    def get_group(self, token_start: int) -> int:
        """Map token_start to position group."""
        if token_start < TOKEN_PREFIX_BOUNDARY:
            return 0  # prefix
        elif token_start < TOKEN_BODY_BOUNDARY:
            return 1  # body
        else:
            return 2  # decode
