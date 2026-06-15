"""Synthetic workload generator for KV Cache simulation.

Produces sequences of inference requests with configurable arrival
patterns, prompt/output length distributions, and prefix sharing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.simulator.core.request import Request


@dataclass
class WorkloadConfig:
    """Configuration for synthetic workload generation.

    Attributes:
        num_requests: Total number of inference requests to generate.
        arrival_pattern: 'poisson', 'burst', or 'uniform'.
        arrival_rate: Mean interval between arrivals (for poisson: 1/λ).
        prompt_len_dist: Distribution for prompt lengths.
        prompt_len_min: Minimum prompt length in tokens.
        prompt_len_max: Maximum prompt length in tokens.
        prompt_len_mean: Mean prompt length (for normal distribution).
        output_len_dist: Distribution for output lengths.
        output_len_min: Minimum output length in tokens.
        output_len_max: Maximum output length in tokens.
        prefix_share_ratio: Fraction of requests that share a common prefix.
        shared_prefix_len: Length of the shared prefix in tokens.
        seed: Random seed for reproducibility.
    """

    num_requests: int = 64
    arrival_pattern: str = "poisson"  # poisson | burst | uniform
    arrival_rate: float = 3.0

    # Prompt length distribution
    prompt_len_dist: str = "zipf"      # uniform | normal | zipf | fixed
    prompt_len_min: int = 128
    prompt_len_max: int = 4096
    prompt_len_mean: int = 1024

    # Output length distribution
    output_len_dist: str = "zipf"
    output_len_min: int = 64
    output_len_max: int = 2048

    # Prefix sharing
    prefix_share_ratio: float = 0.0
    shared_prefix_len: int = 256

    seed: int = 42


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


class WorkloadGenerator:
    """Generate synthetic inference workloads.

    Usage::

        cfg = WorkloadConfig(num_requests=100, seed=12345)
        gen = WorkloadGenerator(seed=cfg.seed)
        requests = gen.generate(cfg)
        # requests is a list of Request objects with .arrival_step set
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)

    def generate(self, cfg: WorkloadConfig) -> List[Request]:
        """Generate a list of requests with scheduled arrival steps.

        Returns:
            Requests sorted by arrival_step, each with a unique request_id.
        """
        self._rng = random.Random(cfg.seed)
        arrivals = self._generate_arrival_steps(cfg)
        requests: List[Request] = []

        for i, step in enumerate(arrivals):
            prompt_len = self._sample_length(
                cfg.prompt_len_dist, cfg.prompt_len_min, cfg.prompt_len_max, cfg.prompt_len_mean
            )
            output_len = self._sample_length(
                cfg.output_len_dist, cfg.output_len_min, cfg.output_len_max,
                (cfg.output_len_min + cfg.output_len_max) // 2,
            )

            req = Request(
                request_id=f"req-{i:04d}",
                prompt_len=prompt_len,
                max_output_len=output_len,
                arrival_step=step,
            )
            requests.append(req)

        return requests

    def _generate_arrival_steps(self, cfg: WorkloadConfig) -> List[int]:
        """Generate arrival step for each request."""
        steps: List[int] = []
        current = 0

        for _ in range(cfg.num_requests):
            if cfg.arrival_pattern == "poisson":
                interval = max(1, int(self._rng.expovariate(1.0 / cfg.arrival_rate)))
                current += interval
            elif cfg.arrival_pattern == "burst":
                # Burst: rapid arrivals then a gap
                if len(steps) % 5 == 0 and len(steps) > 0:
                    current += self._rng.randint(10, 30)
                else:
                    current += self._rng.randint(1, 3)
            else:  # uniform
                current += self._rng.randint(1, max(1, cfg.arrival_rate * 2))

            steps.append(current)

        return steps

    def _sample_length(
        self, dist: str, lo: int, hi: int, mean: int
    ) -> int:
        """Sample a token length from the given distribution."""
        if dist == "fixed":
            return mean
        elif dist == "uniform":
            return self._rng.randint(lo, hi)
        elif dist == "normal":
            sigma = (hi - lo) / 6.0
            val = int(self._rng.gauss(mean, sigma))
            return _clamp(val, lo, hi)
        elif dist == "zipf":
            # Pareto/Zipf: bias toward shorter sequences
            # alpha > 0; larger alpha = heavier tail toward lo
            alpha = 1.5
            # Generate Pareto: lo + (scale / U^(1/alpha))
            u = self._rng.random()
            val = int(lo + (1.0 / (u ** (1.0 / alpha))) - 1.0)
            return _clamp(val, lo, hi)
        else:
            return mean


def generate_simple_workload(
    num_requests: int = 32,
    prompt_len: int = 512,
    output_len: int = 256,
    arrival_interval: int = 5,
    seed: int = 42,
) -> List[Request]:
    """Generate a simple fixed-length workload for quick testing.

    Args:
        num_requests: Number of requests.
        prompt_len: Fixed prompt length in tokens.
        output_len: Fixed output length in tokens.
        arrival_interval: Gap between consecutive arrivals.
        seed: Random seed.

    Returns:
        List of Request objects.
    """
    rng = random.Random(seed)
    requests = []
    step = 0
    for i in range(num_requests):
        step += arrival_interval
        req = Request(
            request_id=f"req-{i:04d}",
            prompt_len=prompt_len,
            max_output_len=output_len,
            arrival_step=step,
        )
        requests.append(req)
    return requests
