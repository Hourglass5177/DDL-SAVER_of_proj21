"""Lightweight boundary searches and scorecards for native competition runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Generic, TypeVar


T = TypeVar("T", int, float)
Probe = Callable[[T, int], tuple[bool, str]]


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


def _confirm(
    probe: Probe[T],
    records: list[ProbeRecord[T]],
    candidate: T,
    confirmations: int,
) -> bool:
    for attempt in range(2, confirmations + 1):
        passed, reason = probe(candidate, attempt)
        records.append(ProbeRecord(candidate, attempt, bool(passed), reason))
        if not passed:
            return False
    return True


def search_integer_boundary(
    probe: Probe[int],
    *,
    start: int,
    maximum: int,
    resolution: int = 1,
    confirmations: int = 2,
) -> BoundaryResult[int]:
    """Find the greatest passing integer with exponential then binary search."""
    if start <= 0 or maximum < start or resolution <= 0 or confirmations <= 0:
        raise ValueError("invalid integer boundary search parameters")
    records: list[ProbeRecord[int]] = []

    def run(value: int) -> bool:
        passed, reason = probe(value, 1)
        records.append(ProbeRecord(value, 1, bool(passed), reason))
        return bool(passed)

    low: int | None = None
    high: int | None = None
    value = start
    while True:
        if run(value):
            low = value
            if value == maximum:
                break
            value = min(maximum, value * 2)
        else:
            high = value
            break

    if low is None:
        return BoundaryResult(None, high, False, tuple(records))
    while high is not None and high - low > resolution:
        midpoint = low + ((high - low) // (2 * resolution)) * resolution
        midpoint = max(low + resolution, midpoint)
        if run(midpoint):
            low = midpoint
        else:
            high = midpoint
    confirmed = _confirm(probe, records, low, confirmations)
    return BoundaryResult(low if confirmed else None, high, confirmed, tuple(records))


def search_sustainable_rate(
    probe: Probe[float],
    *,
    start_rps: float,
    max_rps: float,
    relative_precision: float = 0.10,
    confirmations: int = 2,
) -> BoundaryResult[float]:
    """Find the greatest offered RPS that meets the supplied SLO probe."""
    if (
        start_rps <= 0
        or max_rps < start_rps
        or not 0 < relative_precision < 1
        or confirmations <= 0
    ):
        raise ValueError("invalid sustainable-rate search parameters")
    records: list[ProbeRecord[float]] = []

    def run(value: float) -> bool:
        value = round(value, 6)
        passed, reason = probe(value, 1)
        records.append(ProbeRecord(value, 1, bool(passed), reason))
        return bool(passed)

    low: float | None = None
    high: float | None = None
    value = start_rps
    while True:
        if run(value):
            low = value
            if value == max_rps:
                break
            value = min(max_rps, value * 2.0)
        else:
            high = value
            break
    if low is None:
        return BoundaryResult(None, high, False, tuple(records))
    while high is not None and (high - low) / low > relative_precision:
        midpoint = (low + high) / 2.0
        if run(midpoint):
            low = midpoint
        else:
            high = midpoint
    low = round(low, 6)
    confirmed = _confirm(probe, records, low, confirmations)
    return BoundaryResult(
        low if confirmed else None,
        round(high, 6) if high is not None else None,
        confirmed,
        tuple(records),
    )


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def evaluate_slo(
    result: dict,
    request_rows: list[dict],
    *,
    offered_rps: float,
    ttft_p95_s: float,
    e2e_p95_s: float,
    minimum_goodput_ratio: float = 0.95,
) -> dict:
    """Evaluate correctness, latency and request goodput for one native run."""
    duration = float(result["requests"]["duration_s"])
    eligible = [
        row
        for row in request_rows
        if row.get("success")
        and float(row.get("ttft_s", math.inf)) <= ttft_p95_s
        and float(row.get("e2e_s", math.inf)) <= e2e_p95_s
    ]
    ttft = [float(row["ttft_s"]) for row in request_rows if row.get("success")]
    e2e = [float(row["e2e_s"]) for row in request_rows if row.get("success")]
    goodput = len(eligible) / duration
    p95_ttft = _percentile(ttft, 0.95)
    p95_e2e = _percentile(e2e, 0.95)
    output_match = result.get("output_comparison", {}).get("all_match")
    failures = []
    if int(result["requests"]["failed"]):
        failures.append("request_failure")
    if output_match is False:
        failures.append("output_mismatch")
    if p95_ttft is None or p95_ttft > ttft_p95_s:
        failures.append("ttft_p95")
    if p95_e2e is None or p95_e2e > e2e_p95_s:
        failures.append("e2e_p95")
    if goodput < offered_rps * minimum_goodput_ratio:
        failures.append("request_goodput")
    return {
        "passed": not failures,
        "failures": failures,
        "offered_rps": offered_rps,
        "request_goodput": goodput,
        "ttft_p95_s": p95_ttft,
        "e2e_p95_s": p95_e2e,
        "total_token_throughput": float(result["requests"]["total_token_throughput"]),
    }


def fixed_point_summary(lru: dict, chain: dict) -> dict:
    """Summarize one same-boundary LRU/chain native comparison."""
    lru_prefix = lru["physical_prefix_reuse"]
    chain_prefix = chain["physical_prefix_reuse"]

    def delta(field: str, section: str = "requests") -> dict:
        baseline = float(lru[section][field])
        candidate = float(chain[section][field])
        return {
            "lru": baseline,
            "chain": candidate,
            "delta": candidate - baseline,
            "relative": candidate / baseline - 1.0 if baseline else None,
        }

    def physical_delta(field: str) -> dict:
        baseline = lru_prefix.get(field)
        candidate = chain_prefix.get(field)
        return {
            "lru": baseline,
            "chain": candidate,
            "delta": (
                candidate - baseline
                if isinstance(baseline, (int, float))
                and isinstance(candidate, (int, float))
                else None
            ),
        }

    def resource_delta(section: str, field: str) -> dict:
        baseline = lru.get("resources", {}).get(section, {}).get(field)
        candidate = chain.get("resources", {}).get(section, {}).get(field)
        return {
            "lru": baseline,
            "chain": candidate,
            "delta": (
                candidate - baseline
                if isinstance(baseline, (int, float))
                and isinstance(candidate, (int, float))
                else None
            ),
        }

    outputs_match = chain.get("output_comparison", {}).get("all_match")
    physical_valid = bool(lru_prefix.get("valid")) and bool(chain_prefix.get("valid"))
    passed = (
        int(lru["requests"].get("failed", 0)) == 0
        and int(chain["requests"].get("failed", 0)) == 0
        and physical_valid
        and outputs_match is True
    )
    return {
        "passed": passed,
        "request_throughput": delta("request_throughput"),
        "total_token_throughput": delta("total_token_throughput"),
        "physical_prefix_valid": physical_valid,
        "continuous_reused_tokens": physical_delta("continuous_reused_tokens"),
        "continuous_reuse_rate": physical_delta("continuous_reuse_rate"),
        "resources": {
            "cpu_time_s": resource_delta("process_tree", "cpu_time_s"),
            "cpu_cores_mean": resource_delta("process_tree", "cpu_cores_mean"),
            "rss_peak_bytes": resource_delta("process_tree", "rss_peak_bytes"),
            "read_bytes": resource_delta("process_tree", "read_bytes"),
            "write_bytes": resource_delta("process_tree", "write_bytes"),
            "gpu_memory_peak_bytes": resource_delta(
                "gpu_process_memory", "memory_peak_bytes"
            ),
        },
        "outputs_match": outputs_match,
    }


def build_competition_scorecard(
    *,
    fixed_point: dict | None = None,
    capacity: dict[str, BoundaryResult[int]] | None = None,
    throughput: dict[str, BoundaryResult[float]] | None = None,
) -> dict:
    """Combine absolute boundaries and relative competition improvements."""
    capacity = capacity or {}
    throughput = throughput or {}
    lru_capacity = capacity.get("lru")
    chain_capacity = capacity.get("chain")
    lru_rate = throughput.get("lru")
    chain_rate = throughput.get("chain")

    def factor(candidate: float | int | None, baseline: float | int | None):
        return candidate / baseline if candidate is not None and baseline else None

    return {
        "schema_version": "saver.competition-scorecard.v2",
        "fixed_point": fixed_point,
        "capacity": {mode: result.to_dict() for mode, result in capacity.items()},
        "throughput": {mode: result.to_dict() for mode, result in throughput.items()},
        "effective_context_extension_factor": factor(
            chain_capacity.max_passing if chain_capacity else None,
            lru_capacity.max_passing if lru_capacity else None,
        ),
        "sustainable_rps_factor": factor(
            chain_rate.max_passing if chain_rate else None,
            lru_rate.max_passing if lru_rate else None,
        ),
    }


__all__ = [
    "BoundaryResult",
    "ProbeRecord",
    "build_competition_scorecard",
    "evaluate_slo",
    "fixed_point_summary",
    "search_integer_boundary",
    "search_sustainable_rate",
]
