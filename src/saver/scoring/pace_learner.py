"""Pressure-adaptive prefix expert learning primitives.

The implementation deliberately stays independent of vLLM and the replay
runner.  Both adapters normalize their safe, currently-observed signals into
``PACECandidate`` values and share the same expert weighting, ghost feedback,
and deterministic linear-time selection code.

This is not an implementation of LeCaR, AdaHedge, or full-information regret.
Only a successfully evicted key can enter the ghost ledger, and a later recall
provides delayed partial loss for the experts that contributed to that
decision.  An entry that expires without recall is censored, not rewarded.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


PACE_EXPERTS = ("recency", "reuse_density", "prefix_survival")
PACE_MISS_EWMA_ALPHA = 0.05
PACE_SCORING_CONTRACT = (
    "pace.recency-reuse-prefix.v2.confirmed-reuse-primary"
)


def _finite_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def pace_effective_pressure(
    cpu_pressure: float | None,
    recent_miss_pressure: float | None,
) -> float:
    """Blend safe capacity occupancy with recent observed replacement churn."""

    if recent_miss_pressure is None:
        return 0.5 if cpu_pressure is None else _finite_unit(cpu_pressure)
    miss_pressure = _finite_unit(recent_miss_pressure)
    if cpu_pressure is None:
        return miss_pressure
    # Occupancy is normally near one whenever replacement runs, so it is only
    # a small floor.  Recent observed misses carry the useful load/working-set
    # signal and adapt on roughly a twenty-observation horizon.
    return 0.15 * _finite_unit(cpu_pressure) + 0.85 * miss_pressure


def _normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    finite = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
    low = min(finite)
    high = max(finite)
    if high <= low:
        return [0.5 for _value in finite]
    scale = high - low
    return [(value - low) / scale for value in finite]


def _normalize_weights(values: Sequence[float]) -> list[float]:
    bounded = [max(1e-12, float(value)) for value in values]
    total = sum(bounded)
    if not math.isfinite(total) or total <= 0.0:
        return [1.0 / len(PACE_EXPERTS) for _expert in PACE_EXPERTS]
    return [value / total for value in bounded]


@dataclass(frozen=True)
class PACECandidate:
    """Safe normalized state for one complete eviction unit."""

    key: Any
    logical_bytes: int
    token_start: int
    token_count: int
    age_steps: int
    access_count: int
    reuse_count: int = 0
    # Logical replay cannot observe production active-request sharing.  Keep
    # that absence explicit until scoring instead of claiming an observed zero.
    shared_prefix_degree: int | None = None
    dependent_count: int | None = None
    is_complete: bool | None = None


@dataclass(frozen=True)
class PACERanking:
    """One immutable scoring result used by selection and feedback commit."""

    pressure: float
    weights: Mapping[str, float]
    expert_evictability: Mapping[Any, Mapping[str, float]]
    combined_evictability: Mapping[Any, float]
    expert_blame: Mapping[Any, Mapping[str, float]]


class PressureAdaptiveExpertWeights:
    """Two pressure banks with fast and slow multiplicative-weight memory."""

    def __init__(
        self,
        *,
        low_prior: Sequence[float] = (0.72, 0.16, 0.12),
        high_prior: Sequence[float] = (0.12, 0.24, 0.64),
        fast_eta: float = 0.45,
        slow_eta: float = 0.08,
        fast_share: float = 0.04,
        slow_share: float = 0.005,
        slow_mix: float = 0.35,
    ) -> None:
        for label, values in (("low_prior", low_prior), ("high_prior", high_prior)):
            if len(values) != len(PACE_EXPERTS):
                raise ValueError(f"{label} must match the PACE expert count")
            if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in values):
                raise ValueError(f"{label} values must be finite and positive")
        for label, value in (("fast_eta", fast_eta), ("slow_eta", slow_eta)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be finite and non-negative")
        for label, value in (
            ("fast_share", fast_share),
            ("slow_share", slow_share),
            ("slow_mix", slow_mix),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{label} must be finite and in [0, 1]")

        self.fast_eta = float(fast_eta)
        self.slow_eta = float(slow_eta)
        self.fast_share = float(fast_share)
        self.slow_share = float(slow_share)
        self.slow_mix = float(slow_mix)
        self._priors = {
            "low": _normalize_weights(low_prior),
            "high": _normalize_weights(high_prior),
        }
        self._fast = {bank: list(prior) for bank, prior in self._priors.items()}
        self._slow = {bank: list(prior) for bank, prior in self._priors.items()}
        self.update_count = 0

    @staticmethod
    def _mixed_memory(fast: Sequence[float], slow: Sequence[float], slow_mix: float) -> list[float]:
        return _normalize_weights(
            [
                (1.0 - slow_mix) * fast_value + slow_mix * slow_value
                for fast_value, slow_value in zip(fast, slow, strict=True)
            ]
        )

    def weights(self, pressure: float) -> dict[str, float]:
        pressure = _finite_unit(pressure)
        low = self._mixed_memory(self._fast["low"], self._slow["low"], self.slow_mix)
        high = self._mixed_memory(self._fast["high"], self._slow["high"], self.slow_mix)
        interpolated = _normalize_weights(
            [
                (1.0 - pressure) * low_value + pressure * high_value
                for low_value, high_value in zip(low, high, strict=True)
            ]
        )
        return dict(zip(PACE_EXPERTS, interpolated, strict=True))

    @staticmethod
    def _update_memory(
        values: list[float],
        prior: Sequence[float],
        losses: Sequence[float],
        *,
        eta: float,
        share: float,
        bank_strength: float,
    ) -> list[float]:
        updated = [
            max(
                1e-12,
                value * math.exp(max(-50.0, -eta * bank_strength * loss)),
            )
            for value, loss in zip(values, losses, strict=True)
        ]
        updated = _normalize_weights(updated)
        if share > 0.0:
            updated = _normalize_weights(
                [
                    (1.0 - share) * value + share * prior_value
                    for value, prior_value in zip(updated, prior, strict=True)
                ]
            )
        return updated

    def update(
        self,
        losses: Mapping[str, float],
        *,
        pressure: float,
        feedback_weight: float = 1.0,
    ) -> bool:
        pressure = _finite_unit(pressure)
        feedback_weight = _finite_unit(feedback_weight)
        normalized_losses = [
            feedback_weight * _finite_unit(float(losses.get(expert, 0.0)))
            for expert in PACE_EXPERTS
        ]
        if not any(normalized_losses):
            return False
        for bank, strength in (("low", 1.0 - pressure), ("high", pressure)):
            if strength <= 0.0:
                continue
            prior = self._priors[bank]
            self._fast[bank] = self._update_memory(
                self._fast[bank],
                prior,
                normalized_losses,
                eta=self.fast_eta,
                share=self.fast_share,
                bank_strength=strength,
            )
            self._slow[bank] = self._update_memory(
                self._slow[bank],
                prior,
                normalized_losses,
                eta=self.slow_eta,
                share=self.slow_share,
                bank_strength=strength,
            )
        self.update_count += 1
        return True

    def snapshot(self) -> dict[str, Any]:
        return {
            "algorithm": "pressure_conditioned_negative_entropy_multiplicative_weights",
            "expert_order": list(PACE_EXPERTS),
            "fast_eta": self.fast_eta,
            "slow_eta": self.slow_eta,
            "fast_share": self.fast_share,
            "slow_share": self.slow_share,
            "slow_mix": self.slow_mix,
            "priors": {bank: list(values) for bank, values in self._priors.items()},
            "fast": {bank: list(values) for bank, values in self._fast.items()},
            "slow": {bank: list(values) for bank, values in self._slow.items()},
            "update_count": self.update_count,
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
    ) -> "PressureAdaptiveExpertWeights":
        """Restore an independently captured pre-decision learner state."""

        if snapshot.get("algorithm") != (
            "pressure_conditioned_negative_entropy_multiplicative_weights"
        ) or snapshot.get("expert_order") != list(PACE_EXPERTS):
            raise ValueError("PACE learner snapshot identity is invalid")
        priors = snapshot.get("priors")
        fast = snapshot.get("fast")
        slow = snapshot.get("slow")
        if not all(isinstance(value, Mapping) for value in (priors, fast, slow)):
            raise ValueError("PACE learner snapshot banks are invalid")

        def vector(bank: Mapping[str, Any], name: str) -> list[float]:
            raw = bank.get(name)
            if not isinstance(raw, list) or len(raw) != len(PACE_EXPERTS):
                raise ValueError("PACE learner snapshot vector is invalid")
            values = [float(value) for value in raw]
            if (
                any(not math.isfinite(value) or value <= 0.0 for value in values)
                or not math.isclose(sum(values), 1.0, rel_tol=1e-9, abs_tol=1e-12)
            ):
                raise ValueError("PACE learner snapshot weights are invalid")
            return values

        learner = cls(
            low_prior=vector(priors, "low"),
            high_prior=vector(priors, "high"),
            fast_eta=float(snapshot["fast_eta"]),
            slow_eta=float(snapshot["slow_eta"]),
            fast_share=float(snapshot["fast_share"]),
            slow_share=float(snapshot["slow_share"]),
            slow_mix=float(snapshot["slow_mix"]),
        )
        learner._fast = {
            "low": vector(fast, "low"),
            "high": vector(fast, "high"),
        }
        learner._slow = {
            "low": vector(slow, "low"),
            "high": vector(slow, "high"),
        }
        update_count = snapshot.get("update_count")
        if isinstance(update_count, bool) or not isinstance(update_count, int):
            raise ValueError("PACE learner snapshot update count is invalid")
        if update_count < 0:
            raise ValueError("PACE learner snapshot update count is negative")
        learner.update_count = update_count
        return learner


class PACEGhostTracker:
    """Bounded delayed partial-feedback ledger with censored expiry."""

    def __init__(
        self,
        *,
        max_registry: int = 512,
        feedback_half_life_steps: float = 64.0,
        min_feedback_weight: float = 0.01,
    ) -> None:
        if max_registry <= 0:
            raise ValueError("max_registry must be positive")
        if not math.isfinite(feedback_half_life_steps) or feedback_half_life_steps <= 0.0:
            raise ValueError("feedback_half_life_steps must be finite and positive")
        if not math.isfinite(min_feedback_weight) or not 0.0 <= min_feedback_weight <= 1.0:
            raise ValueError("min_feedback_weight must be finite and in [0, 1]")
        self.max_registry = int(max_registry)
        self.feedback_half_life_steps = float(feedback_half_life_steps)
        self.min_feedback_weight = float(min_feedback_weight)
        self.evicted_registry: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self.total_evictions = 0
        self.total_recalls = 0
        self.censored_recalls = 0
        self.registry_overflow_evictions = 0
        self.overwritten_evictions = 0
        self.last_feedback_weight = 0.0

    def record_eviction(
        self,
        key: Any,
        *,
        pressure: float,
        expert_blame: Mapping[str, float],
        observation_step: int,
    ) -> None:
        blame = _normalize_weights(
            [max(0.0, float(expert_blame.get(expert, 0.0))) for expert in PACE_EXPERTS]
        )
        if self.evicted_registry.pop(key, None) is not None:
            self.overwritten_evictions += 1
        self.evicted_registry[key] = {
            "step": max(0, int(observation_step)),
            "pressure": _finite_unit(pressure),
            "expert_blame": dict(zip(PACE_EXPERTS, blame, strict=True)),
        }
        while len(self.evicted_registry) > self.max_registry:
            self.evicted_registry.popitem(last=False)
            self.registry_overflow_evictions += 1
        self.total_evictions += 1

    def recall(self, key: Any, *, current_step: int) -> dict[str, Any] | None:
        record = self.evicted_registry.pop(key, None)
        if record is None:
            self.last_feedback_weight = 0.0
            return None
        event_step = max(0, int(record["step"]))
        age_steps = max(0, int(current_step) - event_step)
        feedback_weight = math.exp2(-age_steps / self.feedback_half_life_steps)
        if feedback_weight < self.min_feedback_weight:
            feedback_weight = 0.0
            self.censored_recalls += 1
        self.last_feedback_weight = feedback_weight
        self.total_recalls += 1
        return {
            "pressure": float(record["pressure"]),
            "expert_blame": dict(record["expert_blame"]),
            "feedback_weight": feedback_weight,
            "age_steps": age_steps,
            "censored": feedback_weight == 0.0,
        }

    def clear(self) -> None:
        self.evicted_registry.clear()
        self.total_evictions = 0
        self.total_recalls = 0
        self.censored_recalls = 0
        self.registry_overflow_evictions = 0
        self.overwritten_evictions = 0
        self.last_feedback_weight = 0.0


def rank_candidates(
    candidates: Sequence[PACECandidate],
    *,
    pressure: float,
    learner: PressureAdaptiveExpertWeights,
) -> PACERanking:
    """Evaluate every fixed-window candidate exactly once."""

    if not candidates:
        return PACERanking(_finite_unit(pressure), learner.weights(pressure), {}, {}, {})

    recency = _normalize([float(max(0, candidate.age_steps)) for candidate in candidates])
    shared_degrees = [
        0
        if candidate.shared_prefix_degree is None
        else max(0, candidate.shared_prefix_degree)
        for candidate in candidates
    ]
    dependent_counts = [
        0
        if candidate.dependent_count is None
        else max(0, candidate.dependent_count)
        for candidate in candidates
    ]
    reuse_protection_raw = [
        (
            # A first access is admission evidence, not reuse.  The previous
            # max(access_count, reuse_count) made the explicit reuse signal
            # unreachable because reuse_count normally cannot exceed accesses.
            # Keep a small robustness term for repeated accesses while making
            # confirmed reuse the dominant protection against scan pollution.
            math.log1p(max(0, candidate.reuse_count))
            + 0.10
            * math.log1p(max(0, candidate.access_count - 1))
            + 0.40 * math.log1p(shared_degrees[index])
        )
        / (1.0 + math.log1p(max(0, candidate.age_steps)))
        for index, candidate in enumerate(candidates)
    ]
    reuse_protection = _normalize(reuse_protection_raw)
    prefix_protection_raw = [
        (
            1.50
            / (
                1.0
                + max(0, candidate.token_start)
                / float(max(1, candidate.token_count))
            )
            + math.log1p(dependent_counts[index])
            + 0.65 * math.log1p(shared_degrees[index])
            + 0.15 * float(bool(candidate.is_complete))
        )
        * float(max(1, candidate.token_count))
        / float(max(1, candidate.logical_bytes))
        for index, candidate in enumerate(candidates)
    ]
    prefix_protection = _normalize(prefix_protection_raw)
    weights = learner.weights(pressure)
    expert_rows: dict[Any, dict[str, float]] = {}
    combined: dict[Any, float] = {}
    blame: dict[Any, dict[str, float]] = {}
    for index, candidate in enumerate(candidates):
        scores = {
            "recency": recency[index],
            "reuse_density": 1.0 - reuse_protection[index],
            "prefix_survival": 1.0 - prefix_protection[index],
        }
        expert_rows[candidate.key] = scores
        contributions = {
            expert: weights[expert] * scores[expert] for expert in PACE_EXPERTS
        }
        combined[candidate.key] = sum(contributions.values())
        blame_values = _normalize_weights(
            [contributions[expert] for expert in PACE_EXPERTS]
        )
        blame[candidate.key] = dict(zip(PACE_EXPERTS, blame_values, strict=True))
    return PACERanking(
        _finite_unit(pressure),
        weights,
        expert_rows,
        combined,
        blame,
    )


def _median_rank(ranks: list[tuple[float, int]]) -> tuple[float, int]:
    if len(ranks) <= 5:
        ordered = sorted(ranks)
        return ordered[len(ordered) // 2]
    medians = [
        sorted(ranks[index : index + 5])[len(ranks[index : index + 5]) // 2]
        for index in range(0, len(ranks), 5)
    ]
    return _median_rank(medians)


def select_required(
    candidates: Sequence[PACECandidate],
    ranking: PACERanking,
    *,
    required_free_bytes: int,
) -> list[Any]:
    """Select the highest evictability byte threshold in O(window)."""

    if required_free_bytes <= 0:
        return []
    working = [
        (
            (-float(ranking.combined_evictability[candidate.key]), index),
            candidate,
        )
        for index, candidate in enumerate(candidates)
    ]
    remaining_bytes = int(required_free_bytes)
    threshold: tuple[float, int] | None = None
    while working:
        pivot = _median_rank([rank for rank, _candidate in working])
        lower = [(rank, candidate) for rank, candidate in working if rank < pivot]
        equal = [(rank, candidate) for rank, candidate in working if rank == pivot]
        lower_bytes = sum(candidate.logical_bytes for _rank, candidate in lower)
        equal_bytes = sum(candidate.logical_bytes for _rank, candidate in equal)
        if lower_bytes >= remaining_bytes:
            working = lower
            continue
        if lower_bytes + equal_bytes >= remaining_bytes:
            threshold = pivot
            break
        remaining_bytes -= lower_bytes + equal_bytes
        working = [(rank, candidate) for rank, candidate in working if rank > pivot]
    if threshold is None:
        raise ValueError("PACE candidates cannot free the required bytes")
    selected = [
        candidate.key
        for index, candidate in enumerate(candidates)
        if (-float(ranking.combined_evictability[candidate.key]), index) <= threshold
    ]
    selected_set = set(selected)
    released = sum(
        candidate.logical_bytes
        for candidate in candidates
        if candidate.key in selected_set
    )
    if released < required_free_bytes:
        raise ValueError("PACE selection is insufficient")
    return selected


__all__ = [
    "PACE_EXPERTS",
    "PACECandidate",
    "PACEGhostTracker",
    "PACERanking",
    "PressureAdaptiveExpertWeights",
    "PACE_MISS_EWMA_ALPHA",
    "PACE_SCORING_CONTRACT",
    "pace_effective_pressure",
    "rank_candidates",
    "select_required",
]
