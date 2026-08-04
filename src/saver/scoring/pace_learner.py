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
from typing import Any, Mapping, NamedTuple, Sequence


PACE_EXPERTS = ("recency", "reuse_density", "prefix_frontier")
PACE_MISS_EWMA_ALPHA = 0.05
PACE_SCORING_CONTRACT = (
    "pace.feedback-compiled-prefix-frontier-tier.v4"
)
PACE_COMPILED_STATE_CONTRACT = (
    "pace.compiled-pressure-bank-candidate-tier.v2"
)
PACE_TIER_MAX = 15
PACE_PRESSURE_BINS = 16
PACE_WEIGHT_SCALE = 256
PACE_LRU_BYPASS_PRESSURE = 0.20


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


def _normalize_blame(values: Sequence[float]) -> list[float]:
    """Normalize causal contribution while preserving exact zero blame."""

    bounded = [
        float(value)
        if math.isfinite(float(value)) and float(value) > 0.0
        else 0.0
        for value in values
    ]
    total = sum(bounded)
    if total <= 0.0:
        return [1.0 / len(PACE_EXPERTS) for _expert in PACE_EXPERTS]
    return [value / total for value in bounded]


def _strict_tier(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not 0 <= value <= PACE_TIER_MAX:
        raise ValueError(f"{name} must be in [0, {PACE_TIER_MAX}]")
    return value


def compile_recency_tier(*, current_step: int, last_access_step: int) -> int:
    """Compile observed recency without logarithms or window normalization."""

    if type(current_step) is not int or current_step < 0:
        raise ValueError("current_step must be a non-negative integer")
    if type(last_access_step) is not int or last_access_step < 0:
        raise ValueError("last_access_step must be a non-negative integer")
    age_steps = max(0, current_step - last_access_step)
    return min(PACE_TIER_MAX, age_steps.bit_length())


class PACEProtection(NamedTuple):
    """Compact protection computed only from already-observed candidate state."""

    reuse_tier: int
    frontier_tier: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": PACE_COMPILED_STATE_CONTRACT,
            "reuse_tier": self.reuse_tier,
            "frontier_tier": self.frontier_tier,
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACEProtection":
        if set(snapshot) != {"contract", "reuse_tier", "frontier_tier"}:
            raise ValueError("PACE compiled protection fields are invalid")
        if snapshot.get("contract") != PACE_COMPILED_STATE_CONTRACT:
            raise ValueError("PACE compiled protection identity is invalid")
        return cls(
            _strict_tier(snapshot["reuse_tier"], "reuse_tier"),
            _strict_tier(snapshot["frontier_tier"], "frontier_tier"),
        )


def compile_candidate_protection(
    *,
    access_count: int,
    reuse_count: int,
    token_start: int,
    token_count: int,
    shared_prefix_degree: int | None = None,
    dependent_count: int | None = None,
    is_complete: bool | None = None,
    position_known: bool = True,
) -> PACEProtection:
    """Compile reuse and observed prefix-frontier evidence into bounded tiers.

    ``token_start`` is the first observed position, not a future request length.
    Unknown production-only signals contribute no evidence.  Callers may run
    this at successful-ready/feedback time and pass the result back verbatim;
    the raw fallback in the eviction engine calls this same function.
    """

    def observed_count(value: Any, name: str, *, positive: bool = False) -> int:
        if type(value) is not int or value < int(positive):
            qualifier = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be a {qualifier} integer")
        return value

    accesses = observed_count(access_count, "access_count")
    reuses = observed_count(reuse_count, "reuse_count")
    shared = (
        0
        if shared_prefix_degree is None
        else observed_count(shared_prefix_degree, "shared_prefix_degree")
    )
    dependents = (
        0
        if dependent_count is None
        else observed_count(dependent_count, "dependent_count")
    )
    if not isinstance(position_known, bool):
        raise ValueError("position_known must be boolean")
    tokens = observed_count(token_count, "token_count", positive=True)
    position_blocks = observed_count(token_start, "token_start") // tokens

    reuse_tier = min(
        PACE_TIER_MAX,
        2 * reuses.bit_length()
        + max(0, accesses - 1).bit_length()
        + shared.bit_length(),
    )
    # Earlier observed blocks guard more of a continuous prefix.  Dependents,
    # active sharing, and a completed owner strengthen only observed evidence.
    position_protection = (
        max(0, 10 - position_blocks.bit_length())
        if position_known
        else 0
    )
    frontier_tier = min(
        PACE_TIER_MAX,
        position_protection
        + min(4, dependents.bit_length())
        + min(3, shared.bit_length())
        + int(is_complete is True),
    )
    return PACEProtection(reuse_tier, frontier_tier)


class PACECompiledWeights(NamedTuple):
    """Quantized expert weights compiled once per learner update/pressure bin."""

    learner_update_count: int
    pressure_bin: int
    recency: int
    reuse_density: int
    prefix_frontier: int

    def snapshot(self) -> dict[str, Any]:
        return {
            "contract": PACE_COMPILED_STATE_CONTRACT,
            "learner_update_count": self.learner_update_count,
            "pressure_bin": self.pressure_bin,
            "recency": self.recency,
            "reuse_density": self.reuse_density,
            "prefix_frontier": self.prefix_frontier,
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "PACECompiledWeights":
        expected = {
            "contract",
            "learner_update_count",
            "pressure_bin",
            *PACE_EXPERTS,
        }
        if set(snapshot) != expected:
            raise ValueError("PACE compiled weight fields are invalid")
        if snapshot.get("contract") != PACE_COMPILED_STATE_CONTRACT:
            raise ValueError("PACE compiled weight identity is invalid")
        update_count = snapshot["learner_update_count"]
        pressure_bin = snapshot["pressure_bin"]
        coefficients = [snapshot[expert] for expert in PACE_EXPERTS]
        if (
            isinstance(update_count, bool)
            or not isinstance(update_count, int)
            or update_count < 0
            or isinstance(pressure_bin, bool)
            or not isinstance(pressure_bin, int)
            or not 0 <= pressure_bin <= PACE_PRESSURE_BINS
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for value in coefficients
            )
            or sum(coefficients) != PACE_WEIGHT_SCALE
        ):
            raise ValueError("PACE compiled weights are invalid")
        return cls(update_count, pressure_bin, *coefficients)


def pace_evictability_tier(
    recency_tier: int,
    reuse_tier: int,
    frontier_tier: int,
    compiled: PACECompiledWeights,
) -> int:
    """Combine three validated integer tiers with compiled expert weights."""

    # Validated coefficients sum to 256 and tiers are in [0, 15], so the
    # rounded result is already bounded.  The shift is exact and keeps this
    # shared production/replay primitive cheap enough for one call/candidate.
    return (
        compiled[2] * recency_tier
        + compiled[3] * (15 - reuse_tier)
        + compiled[4] * (15 - frontier_tier)
        + 128
    ) >> 8


def pace_expert_blame(
    recency_tier: int,
    reuse_tier: int,
    frontier_tier: int,
    compiled: PACECompiledWeights,
) -> tuple[float, float, float]:
    """Return selected-victim expert contribution shares without mappings."""

    contributions = (
        compiled.recency * recency_tier,
        compiled.reuse_density * (PACE_TIER_MAX - reuse_tier),
        compiled.prefix_frontier * (PACE_TIER_MAX - frontier_tier),
    )
    total = sum(contributions)
    if total <= 0:
        return (
            compiled.recency / PACE_WEIGHT_SCALE,
            compiled.reuse_density / PACE_WEIGHT_SCALE,
            compiled.prefix_frontier / PACE_WEIGHT_SCALE,
        )
    return tuple(value / total for value in contributions)  # type: ignore[return-value]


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
    position_known: bool = True


@dataclass(frozen=True)
class PACERanking:
    """One immutable scoring result used by selection and feedback commit."""

    pressure: float
    weights: Mapping[str, float]
    expert_evictability: Mapping[Any, Mapping[str, float]]
    combined_evictability: Mapping[Any, float]
    expert_blame: Mapping[Any, Mapping[str, float]]
    evictability_tier: Mapping[Any, int]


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
        self._compiled_weights: tuple[PACECompiledWeights, ...] = ()
        self._rebuild_compiled_weights()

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

    def _rebuild_compiled_weights(self) -> None:
        compiled: list[PACECompiledWeights] = []
        for pressure_bin in range(PACE_PRESSURE_BINS + 1):
            values = self.weights(pressure_bin / PACE_PRESSURE_BINS)
            raw = [values[expert] * PACE_WEIGHT_SCALE for expert in PACE_EXPERTS]
            coefficients = [int(value) for value in raw]
            remainder = PACE_WEIGHT_SCALE - sum(coefficients)
            # Largest-remainder apportionment keeps the integer bank exactly
            # normalized and deterministic; this runs only after feedback.
            order = sorted(
                range(len(PACE_EXPERTS)),
                key=lambda index: (-(raw[index] - coefficients[index]), index),
            )
            for index in order[:remainder]:
                coefficients[index] += 1
            compiled.append(
                PACECompiledWeights(
                    self.update_count,
                    pressure_bin,
                    *coefficients,
                )
            )
        self._compiled_weights = tuple(compiled)

    @staticmethod
    def pressure_bin(pressure: float) -> int:
        return min(
            PACE_PRESSURE_BINS,
            max(0, int(_finite_unit(pressure) * PACE_PRESSURE_BINS + 0.5)),
        )

    def compiled_weights(self, pressure: float) -> PACECompiledWeights:
        """Return an allocation-free pressure-bin view of learned weights."""

        return self._compiled_weights[self.pressure_bin(pressure)]

    def validate_compiled_weights(
        self,
        compiled: PACECompiledWeights,
        *,
        pressure: float,
    ) -> None:
        if not isinstance(compiled, PACECompiledWeights):
            raise ValueError("PACE compiled weights have the wrong type")
        if (
            type(compiled.learner_update_count) is not int
            or compiled.learner_update_count < 0
            or type(compiled.pressure_bin) is not int
            or not 0 <= compiled.pressure_bin <= PACE_PRESSURE_BINS
            or any(type(value) is not int or value < 0 for value in compiled[2:])
            or sum(compiled[2:]) != PACE_WEIGHT_SCALE
        ):
            raise ValueError("PACE compiled weight coefficients are invalid")
        if compiled.learner_update_count != self.update_count:
            raise ValueError("PACE compiled weights are stale")
        if compiled.pressure_bin != self.pressure_bin(pressure):
            raise ValueError("PACE compiled weights do not match pressure")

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
        self._rebuild_compiled_weights()
        return True

    def snapshot(self) -> dict[str, Any]:
        return {
            "snapshot_version": 2,
            "algorithm": "pressure_conditioned_negative_entropy_multiplicative_weights",
            "scoring_contract": PACE_SCORING_CONTRACT,
            "compiled_state_contract": PACE_COMPILED_STATE_CONTRACT,
            "compiled_pressure_bins": PACE_PRESSURE_BINS,
            "compiled_tier_max": PACE_TIER_MAX,
            "compiled_weight_scale": PACE_WEIGHT_SCALE,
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

        if (
            snapshot.get("snapshot_version") != 2
            or snapshot.get("algorithm")
            != "pressure_conditioned_negative_entropy_multiplicative_weights"
            or snapshot.get("scoring_contract") != PACE_SCORING_CONTRACT
            or snapshot.get("compiled_state_contract")
            != PACE_COMPILED_STATE_CONTRACT
            or snapshot.get("compiled_pressure_bins") != PACE_PRESSURE_BINS
            or snapshot.get("compiled_tier_max") != PACE_TIER_MAX
            or snapshot.get("compiled_weight_scale") != PACE_WEIGHT_SCALE
            or snapshot.get("expert_order") != list(PACE_EXPERTS)
        ):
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
        learner._rebuild_compiled_weights()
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
        blame = _normalize_blame(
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
    """Diagnostic compatibility wrapper over the compiled tier scorer."""

    if not candidates:
        return PACERanking(
            _finite_unit(pressure), learner.weights(pressure), {}, {}, {}, {}
        )

    compiled = learner.compiled_weights(pressure)
    weights = learner.weights(pressure)
    expert_rows: dict[Any, dict[str, float]] = {}
    combined: dict[Any, float] = {}
    blame: dict[Any, dict[str, float]] = {}
    tiers: dict[Any, int] = {}
    for candidate in candidates:
        protection = compile_candidate_protection(
            access_count=candidate.access_count,
            reuse_count=candidate.reuse_count,
            token_start=candidate.token_start,
            token_count=candidate.token_count,
            shared_prefix_degree=candidate.shared_prefix_degree,
            dependent_count=candidate.dependent_count,
            is_complete=candidate.is_complete,
            position_known=candidate.position_known,
        )
        expert_tiers = (
            min(PACE_TIER_MAX, max(0, candidate.age_steps).bit_length()),
            PACE_TIER_MAX - protection.reuse_tier,
            PACE_TIER_MAX - protection.frontier_tier,
        )
        scores = {
            expert: expert_tiers[index] / PACE_TIER_MAX
            for index, expert in enumerate(PACE_EXPERTS)
        }
        expert_rows[candidate.key] = scores
        tier = pace_evictability_tier(
            expert_tiers[0],
            protection.reuse_tier,
            protection.frontier_tier,
            compiled,
        )
        tiers[candidate.key] = tier
        combined[candidate.key] = tier / PACE_TIER_MAX
        blame_values = pace_expert_blame(
            expert_tiers[0],
            protection.reuse_tier,
            protection.frontier_tier,
            compiled,
        )
        blame[candidate.key] = dict(zip(PACE_EXPERTS, blame_values, strict=True))
    return PACERanking(
        _finite_unit(pressure),
        weights,
        expert_rows,
        combined,
        blame,
        tiers,
    )


def select_required(
    candidates: Sequence[PACECandidate],
    ranking: PACERanking,
    *,
    required_free_bytes: int,
) -> list[Any]:
    """Diagnostic exact-byte wrapper using constant-count integer buckets."""

    if required_free_bytes <= 0:
        return []
    buckets: list[list[PACECandidate]] = [
        [] for _tier in range(PACE_TIER_MAX + 1)
    ]
    available = 0
    for candidate in candidates:
        if candidate.logical_bytes <= 0:
            raise ValueError("PACE candidate bytes must be positive")
        try:
            tier = ranking.evictability_tier[candidate.key]
        except KeyError as exc:
            raise ValueError("PACE ranking is incomplete") from exc
        buckets[_strict_tier(tier, "evictability_tier")].append(candidate)
        available += candidate.logical_bytes
    if available < required_free_bytes:
        raise ValueError("PACE candidates cannot free the required bytes")
    selected: list[Any] = []
    released = 0
    for tier in range(PACE_TIER_MAX, -1, -1):
        for candidate in buckets[tier]:
            selected.append(candidate.key)
            released += candidate.logical_bytes
            if released >= required_free_bytes:
                return selected
    return selected


__all__ = [
    "PACE_EXPERTS",
    "PACE_COMPILED_STATE_CONTRACT",
    "PACE_PRESSURE_BINS",
    "PACE_LRU_BYPASS_PRESSURE",
    "PACE_TIER_MAX",
    "PACE_WEIGHT_SCALE",
    "PACECandidate",
    "PACECompiledWeights",
    "PACEGhostTracker",
    "PACEProtection",
    "PACERanking",
    "PressureAdaptiveExpertWeights",
    "PACE_MISS_EWMA_ALPHA",
    "PACE_SCORING_CONTRACT",
    "compile_candidate_protection",
    "compile_recency_tier",
    "pace_effective_pressure",
    "pace_evictability_tier",
    "pace_expert_blame",
    "rank_candidates",
    "select_required",
]
