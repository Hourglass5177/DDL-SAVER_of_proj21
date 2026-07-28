"""Entropy-regularized FTRL weight adaptation.

The multiplicative update is the closed-form simplex solution for FTRL with
negative-entropy regularization. Inputs must be newly observed event counts,
not cumulative counters that would penalize the same ghost repeatedly.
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

    def __init__(
        self,
        num_groups: int = 3,
        eta: float = 0.10,
        uniform_prior: float = 0.01,
        min_weight: float = 1e-12,
        prior_recovery_rate: float = 0.01,
    ):
        if num_groups <= 0:
            raise ValueError("num_groups must be positive")
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and non-negative")
        if not math.isfinite(uniform_prior) or uniform_prior < 0.0:
            raise ValueError("uniform_prior must be finite and non-negative")
        if not math.isfinite(min_weight) or min_weight <= 0.0:
            raise ValueError("min_weight must be finite and positive")
        if (
            not math.isfinite(prior_recovery_rate)
            or not 0.0 <= prior_recovery_rate <= 1.0
        ):
            raise ValueError("prior_recovery_rate must be finite and in [0, 1]")
        self.num_groups = num_groups
        self.eta = eta
        self.uniform_prior = uniform_prior
        self.min_weight = min_weight
        self.prior_recovery_rate = prior_recovery_rate
        self.weights: list[np.ndarray] = [
            self._init_weights(g) for g in range(num_groups)
        ]

    def _init_weights(self, group_idx: int) -> np.ndarray:
        """Initialize weights per position group."""
        if group_idx == 0:  # prefix
            # chain=0.25: amplifies the inherent ts<256 protection (1/(1+3)=0.25)
            #   so prefix blocks resist eviction from cold start.
            # complete=0.10: completion now comes from scheduler-owned block
            #   signals, but remains lower than chain protection for prefixes.
            # phase=0.20: prefix blocks naturally at phase=0 (protective).
            w = np.array([0.05, 0.10, 0.25, 0.05, 0.05, 0.10, 0.20, 0.05])
        elif group_idx == 1:  # body
            w = np.array([0.15, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10])
        else:  # decode
            w = np.array([0.05, 0.05, 0.05, 0.40, 0.10, 0.10, 0.05, 0.20])
        return w / w.sum()

    def update(self, group_idx: int, ghost_counts: dict[str, float]) -> bool:
        """Apply one batch of new ghost-event losses to a position group."""
        if group_idx < 0 or group_idx >= self.num_groups:
            return False
        if not any(max(0, ghost_counts.get(dim, 0)) for dim in _DIMS):
            return False
        w = self.weights[group_idx]
        for i, dim in enumerate(_DIMS):
            loss = ghost_counts.get(dim, 0) * 0.5
            exponent = -self.eta * max(0.0, loss - self.uniform_prior)
            # A burst of delayed ghost feedback must not underflow every
            # dimension and turn the policy vector into NaN.
            w[i] = max(self.min_weight, w[i] * math.exp(max(-50.0, exponent)))
        total = float(w.sum())
        if not math.isfinite(total) or total <= 0.0:
            self.weights[group_idx] = self._init_weights(group_idx)
        else:
            w /= total
            if self.prior_recovery_rate > 0.0:
                prior = self._init_weights(group_idx)
                w *= 1.0 - self.prior_recovery_rate
                w += self.prior_recovery_rate * prior
                w /= float(w.sum())
        return True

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
