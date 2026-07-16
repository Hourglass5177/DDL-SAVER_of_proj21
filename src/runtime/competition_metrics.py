"""Search and aggregation primitives for the four competition metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Generic, TypeVar


T = TypeVar("T", int, float)


@dataclass(frozen=True)
class ProbeRecord(Generic[T]):
    value: T
    attempt: int
    passed: bool
    reason: str = ""


@dataclass(frozen=True)
class BoundaryResult(Generic[T]):
    max_passing: T | None
    first_failing: T | None
    confirmed: bool
    records: tuple[ProbeRecord[T], ...]

    def to_dict(self) -> dict:
        return {
            "max_passing": self.max_passing,
            "first_failing": self.first_failing,
            "confirmed": self.confirmed,
            "records": [asdict(record) for record in self.records],
        }


Probe = Callable[[T, int], tuple[bool, str]]


def search_integer_boundary(
    probe: Probe[int],
    *,
    start: int,
    maximum: int,
    resolution: int = 1,
    confirmations: int = 3,
) -> BoundaryResult[int]:
    """Find a monotonic pass/fail boundary with exponential bracketing.

    Exploratory points run once. Only the final candidate is repeated, which
    keeps expensive model-server restarts concentrated at the boundary.
    """
    if start <= 0 or maximum < start or resolution <= 0 or confirmations <= 0:
        raise ValueError("invalid integer boundary search parameters")

    records: list[ProbeRecord[int]] = []

    def run(value: int, attempt: int = 1) -> bool:
        passed, reason = probe(value, attempt)
        records.append(ProbeRecord(value, attempt, bool(passed), reason))
        return bool(passed)

    candidate = start
    low: int | None = None
    high: int | None = None
    while candidate <= maximum:
        if run(candidate):
            low = candidate
            if candidate == maximum:
                break
            candidate = min(maximum, candidate * 2)
            if candidate == low:
                break
        else:
            high = candidate
            break

    if low is None:
        return BoundaryResult(None, high or start, False, tuple(records))

    if high is None and low < maximum:
        if run(maximum):
            low = maximum
        else:
            high = maximum

    if high is not None:
        while high - low > resolution:
            midpoint = low + ((high - low) // (2 * resolution)) * resolution
            if midpoint <= low:
                midpoint = low + resolution
            if run(midpoint):
                low = midpoint
            else:
                high = midpoint

    confirmed = False
    candidate_low = low
    while True:
        # The exploratory probe that selected candidate_low is already one
        # valid observation. Confirm to the requested total, not N extra runs.
        confirmation_passes = 1
        for attempt in range(2, confirmations + 1):
            if run(candidate_low, attempt):
                confirmation_passes += 1
            else:
                high = candidate_low if high is None else min(high, candidate_low)
                break
        if confirmation_passes == confirmations:
            low = candidate_low
            confirmed = True
            break
        fallback = sorted({
            record.value
            for record in records
            if record.passed and record.value < candidate_low
        })
        if not fallback:
            break
        candidate_low = fallback[-1]
    return BoundaryResult(
        max_passing=low if confirmed else None,
        first_failing=high,
        confirmed=confirmed,
        records=tuple(records),
    )


def search_sustainable_rate(
    probe: Probe[float],
    *,
    start_rps: float,
    max_rps: float,
    relative_precision: float = 0.10,
    confirmations: int = 2,
) -> BoundaryResult[float]:
    """Find maximum offered RPS satisfying correctness and latency SLOs."""
    if (
        start_rps <= 0
        or max_rps < start_rps
        or not 0 < relative_precision < 1
        or confirmations <= 0
    ):
        raise ValueError("invalid sustainable-rate search parameters")

    records: list[ProbeRecord[float]] = []

    def run(value: float, attempt: int = 1) -> bool:
        rounded = round(value, 6)
        passed, reason = probe(rounded, attempt)
        records.append(ProbeRecord(rounded, attempt, bool(passed), reason))
        return bool(passed)

    low: float | None = None
    high: float | None = None
    candidate = start_rps
    while candidate <= max_rps:
        if run(candidate):
            low = candidate
            if candidate == max_rps:
                break
            candidate = min(max_rps, candidate * 2.0)
            if candidate == low:
                break
        else:
            high = candidate
            break

    if low is None:
        return BoundaryResult(None, high or start_rps, False, tuple(records))

    if high is None and low < max_rps:
        if run(max_rps):
            low = max_rps
        else:
            high = max_rps

    if high is not None:
        while (high - low) / max(low, 1e-12) > relative_precision:
            midpoint = (low + high) / 2.0
            if run(midpoint):
                low = midpoint
            else:
                high = midpoint

    confirmed = False
    candidate_low = low
    while True:
        confirmation_passes = 1
        for attempt in range(2, confirmations + 1):
            if run(candidate_low, attempt):
                confirmation_passes += 1
            else:
                high = candidate_low if high is None else min(high, candidate_low)
                break
        if confirmation_passes == confirmations:
            low = candidate_low
            confirmed = True
            break
        fallback = sorted({
            record.value
            for record in records
            if record.passed and record.value < candidate_low
        })
        if not fallback:
            break
        candidate_low = fallback[-1]
    return BoundaryResult(
        max_passing=round(low, 6) if confirmed else None,
        first_failing=round(high, 6) if high is not None else None,
        confirmed=confirmed,
        records=tuple(records),
    )


def relative_improvement(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline <= 0:
        return None
    return value / baseline - 1.0
