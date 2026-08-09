"""Lightweight boundary searches and scorecards for native competition runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Generic, TypeVar


T = TypeVar("T", int, float)
Probe = Callable[[T, int], tuple[bool, str]]


FROZEN_TTFT_SLO_S = 0.34678862728178506
FROZEN_E2E_SLO_S = 0.7422570882365108
CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE = 0.60
CAPACITY_MINIMUM_GOODPUT_RATIO = 0.95
CAPACITY_MINIMUM_CHAIN_TOKEN_THROUGHPUT_RATIO = 0.95
MAX_REUSE_RATE_REGRESSION = 0.0025
GPU_APC_HOOK_EVENTS = (
    "gpu_apc_access_completed",
    "gpu_apc_admission_decision",
    "gpu_apc_victim_decision",
    "gpu_apc_victim_applied",
    "gpu_apc_native_victim_applied",
)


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


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_request_performance(
    result: dict,
    request_rows: list[dict],
    *,
    offered_rps: float | None = None,
    ttft_slo_s: float = FROZEN_TTFT_SLO_S,
    e2e_slo_s: float = FROZEN_E2E_SLO_S,
) -> dict:
    """Summarize one run against the frozen fixed-point latency SLO."""
    if offered_rps is None:
        offered_rps = float(result["requests"]["request_rate"])
    successful = [row for row in request_rows if row.get("success")]
    ttft = [float(row["ttft_s"]) for row in successful]
    e2e = [float(row["e2e_s"]) for row in successful]
    dispatch_lag = [float(row["dispatch_lag_ms"]) for row in request_rows]
    slo = evaluate_slo(
        result,
        request_rows,
        offered_rps=offered_rps,
        ttft_p95_s=ttft_slo_s,
        e2e_p95_s=e2e_slo_s,
    )
    return {
        "slo": {"ttft_s": ttft_slo_s, "e2e_s": e2e_slo_s},
        "passed": slo["passed"],
        "failures": slo["failures"],
        "offered_rps": offered_rps,
        "request_goodput": slo["request_goodput"],
        "ttft_s": {"mean": _mean(ttft), "p95": _percentile(ttft, 0.95)},
        "e2e_s": {"mean": _mean(e2e), "p95": _percentile(e2e, 0.95)},
        "dispatch_lag_ms": {
            "p95": _percentile(dispatch_lag, 0.95),
            "p99": _percentile(dispatch_lag, 0.99),
        },
    }


def summarize_gpu_apc_hooks(result: dict) -> dict:
    """Select the competition-facing counters for the three GPU APC hooks."""
    saver = result.get("saver", {})
    counts = saver.get("event_counts", {})
    blocks = saver.get("event_blocks", {})
    latency = saver.get("latency_us", {})
    funnel = saver.get("gpu_apc_funnel", {})
    return {
        event: {
            "count": int(counts.get(event, 0) or 0),
            "blocks": int(blocks.get(event, 0) or 0),
            "latency_us": latency.get(event),
            "funnel": funnel.get(event, {"totals": {}, "reasons": {}}),
        }
        for event in GPU_APC_HOOK_EVENTS
    }


def _fallback_count(result: dict) -> int:
    return sum(
        int(count)
        for event, count in result.get("saver", {}).get("event_counts", {}).items()
        if "fallback" in event
    )


def _output_qualified(result: dict) -> bool:
    qualification = result.get("output_qualification")
    return bool(
        isinstance(qualification, dict)
        and qualification.get("required") is True
        and qualification.get("valid") is True
    )


def _score_phase_reuse(
    result: dict,
    score_phases: tuple[str, ...] | list[str],
) -> dict:
    physical = result["physical_prefix_reuse"]
    selected_phases = tuple(score_phases)
    if not selected_phases:
        return {
            "valid": physical.get("valid") is True,
            "eligible_tokens": physical.get("eligible_tokens"),
            "continuous_reused_tokens": physical.get("continuous_reused_tokens"),
            "continuous_reuse_rate": physical.get("continuous_reuse_rate"),
        }
    selected = [
        physical.get("by_phase", {}).get(phase, {}) for phase in selected_phases
    ]
    eligible_tokens = sum(
        int(item.get("eligible_tokens", 0) or 0) for item in selected
    )
    reused_tokens = sum(
        int(item.get("continuous_reused_tokens", 0) or 0) for item in selected
    )
    return {
        "valid": all(item.get("valid") is True for item in selected),
        "eligible_tokens": eligible_tokens,
        "continuous_reused_tokens": reused_tokens,
        "continuous_reuse_rate": (
            reused_tokens / eligible_tokens if eligible_tokens else None
        ),
    }


def evaluate_capacity_point(
    result: dict,
    request_rows: list[dict],
    *,
    policy: str,
    offered_rps: float,
    lru_reference: dict | None = None,
    minimum_reuse_rate: float = CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    score_phases: tuple[str, ...] | list[str] = (),
) -> dict:
    """Evaluate capacity using scored reuse phases and raw service throughput."""
    selected_phases = tuple(score_phases)
    scored_reuse = _score_phase_reuse(result, selected_phases)
    physical_valid = scored_reuse["valid"]
    reuse_rate = scored_reuse["continuous_reuse_rate"]
    request_performance = summarize_request_performance(
        result,
        request_rows,
        offered_rps=offered_rps,
    )
    request_goodput = float(result["requests"]["request_throughput"])
    fallback_count = _fallback_count(result)
    reference_fallback_count = (
        _fallback_count(lru_reference) if lru_reference is not None else 0
    )
    checks = {
        "output_correct": (
            int(result["requests"]["failed"]) == 0
            and _output_qualified(result)
        ),
        "physical_reuse": (
            physical_valid
            and isinstance(reuse_rate, (int, float))
            and float(reuse_rate) >= minimum_reuse_rate
        ),
        "goodput": (
            request_goodput >= offered_rps * CAPACITY_MINIMUM_GOODPUT_RATIO
        ),
        "data_plane_fallback_non_regression": policy == "lru"
        or fallback_count <= reference_fallback_count,
        "chain_token_throughput": (
            policy != "chain"
            or (
                lru_reference is not None
                and float(result["requests"]["total_token_throughput"])
                >= float(lru_reference["requests"]["total_token_throughput"])
                * CAPACITY_MINIMUM_CHAIN_TOKEN_THROUGHPUT_RATIO
            )
        ),
    }
    return {
        "passed": all(checks.values()),
        "failures": [name for name, passed in checks.items() if not passed],
        "checks": checks,
        "score_phases": list(selected_phases),
        "continuous_reuse_rate": reuse_rate,
        "eligible_tokens": scored_reuse["eligible_tokens"],
        "continuous_reused_tokens": scored_reuse["continuous_reused_tokens"],
        "request_goodput": request_goodput,
        "ttft_s": request_performance["ttft_s"],
        "e2e_s": request_performance["e2e_s"],
        "data_plane_fallback_count": fallback_count,
        "offered_rps": offered_rps,
        "total_token_throughput": result["requests"]["total_token_throughput"],
    }


def assess_capacity_candidate(
    candidate: dict,
    candidate_rows: list[dict],
    reference: dict,
    *,
    score_phases: tuple[str, ...] | list[str],
    minimum_reuse_rate: float = CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE,
    minimum_throughput_ratio: float = 0.95,
    minimum_cpu_blocks: int | None = None,
    minimum_ssd_blocks: int | None = None,
    maximum_logical_block_bytes: int | None = None,
) -> dict:
    """Assess one existing capacity candidate against an existing reference."""
    assessment = evaluate_capacity_point(
        candidate,
        candidate_rows,
        policy="chain",
        offered_rps=float(candidate["requests"]["request_rate"]),
        lru_reference=reference,
        minimum_reuse_rate=minimum_reuse_rate,
        score_phases=score_phases,
    )
    candidate_reuse = _score_phase_reuse(candidate, score_phases)
    reference_reuse = _score_phase_reuse(reference, score_phases)
    candidate_requests = float(candidate["requests"]["request_throughput"])
    reference_requests = float(reference["requests"]["request_throughput"])
    candidate_tokens = float(candidate["requests"]["total_token_throughput"])
    reference_tokens = float(reference["requests"]["total_token_throughput"])
    checks = dict(assessment["checks"])
    checks.pop("goodput")
    checks.update(
        {
            "continuous_reuse_non_regression": (
                candidate_reuse["valid"] is True
                and reference_reuse["valid"] is True
                and isinstance(
                    candidate_reuse["continuous_reuse_rate"], (int, float)
                )
                and isinstance(
                    reference_reuse["continuous_reuse_rate"], (int, float)
                )
                and float(candidate_reuse["continuous_reuse_rate"])
                >= float(reference_reuse["continuous_reuse_rate"])
            ),
            "request_throughput": (
                candidate_requests
                >= reference_requests * minimum_throughput_ratio
            ),
            "token_throughput": (
                candidate_tokens >= reference_tokens * minimum_throughput_ratio
            ),
            "reference_run_complete": int(reference["requests"]["failed"]) == 0,
            "reference_physical_valid": reference_reuse["valid"] is True,
        }
    )
    geometry = candidate.get("saver", {}).get("cache_geometry", {})
    if minimum_cpu_blocks is not None:
        checks["minimum_cpu_blocks"] = (
            geometry.get("valid") is True
            and int(geometry.get("cpu_logical_blocks", 0) or 0)
            >= minimum_cpu_blocks
        )
    if minimum_ssd_blocks is not None:
        checks["minimum_ssd_blocks"] = (
            geometry.get("valid") is True
            and int(geometry.get("ssd_logical_blocks", 0) or 0)
            >= minimum_ssd_blocks
        )
    if maximum_logical_block_bytes is not None:
        checks["maximum_logical_block_bytes"] = (
            geometry.get("valid") is True
            and int(geometry.get("logical_block_bytes", 0) or 0)
            <= maximum_logical_block_bytes
        )
    return {
        **assessment,
        "passed": all(checks.values()),
        "failures": [name for name, passed in checks.items() if not passed],
        "checks": checks,
        "minimum_throughput_ratio": minimum_throughput_ratio,
        "comparison": {
            "continuous_reuse": {
                "candidate": candidate_reuse,
                "reference": reference_reuse,
            },
            "request_throughput": {
                "candidate": candidate_requests,
                "reference": reference_requests,
            },
            "total_token_throughput": {
                "candidate": candidate_tokens,
                "reference": reference_tokens,
            },
            "output_qualified": {
                "candidate": _output_qualified(candidate),
                "reference": _output_qualified(reference),
            },
            "data_plane_fallback_count": {
                "candidate": _fallback_count(candidate),
                "reference": _fallback_count(reference),
            },
            "cache_geometry": geometry,
        },
    }


def assess_exclusive_staging_candidate(
    candidate: dict,
    candidate_rows: list[dict],
    reference: dict,
    measurement_ssd_load_events: list[dict],
    *,
    score_phases: tuple[str, ...] | list[str],
) -> dict:
    """Apply the written phase-M contract to existing native artifacts."""
    assessment = assess_capacity_candidate(
        candidate,
        candidate_rows,
        reference,
        score_phases=score_phases,
        minimum_reuse_rate=0.60,
        minimum_throughput_ratio=1.0,
    )
    checks = dict(assessment["checks"])
    candidate_contract = dict(candidate.get("run_contract", {}))
    reference_contract = dict(reference.get("run_contract", {}))
    candidate_enabled = bool(
        candidate_contract.pop("ssd_exclusive_staging", False)
    )
    reference_enabled = bool(
        reference_contract.pop("ssd_exclusive_staging", False)
    )
    candidate_geometry = candidate.get("saver", {}).get("cache_geometry", {})
    reference_geometry = reference.get("saver", {}).get("cache_geometry", {})
    geometry_fields = (
        "gpu_logical_blocks",
        "cpu_logical_blocks",
        "ssd_logical_blocks",
        "cpu_bytes",
        "ssd_bytes",
    )
    saver = candidate.get("saver", {})
    event_counts = saver.get("event_counts", {})
    event_successes = saver.get("event_successes", {})
    event_blocks = saver.get("event_blocks", {})
    output = candidate.get("output_qualification", {})
    ssd_load_keys = {
        str(key_id)
        for event in measurement_ssd_load_events
        for key_id in event.get("completed_key_ids", ())
    }
    promoted_keys = {
        str(source["key_id"])
        for signature in saver.get("external_gpu_loads", {}).get(
            "completed_request_signatures", ()
        )
        for source in signature.get("key_sources", ())
        if isinstance(source, dict)
        and source.get("source") == "ssd_promotion"
    }
    expected_ssd_load_events = int(
        event_successes.get("ssd_load_complete", 0) or 0
    )
    checks.update(
        {
            "fallback_zero": _fallback_count(candidate) == 0,
            "output_ssd_promotion": (
                output.get("valid") is True
                and "ssd_promotion" in output.get("observed_target_sources", ())
            ),
            "run_contract": candidate_contract == reference_contract,
            "policy_lru": (
                candidate.get("policy") == reference.get("policy") == "lru"
            ),
            "exclusive_staging_flag": candidate_enabled and not reference_enabled,
            "cache_geometry": all(
                field in candidate_geometry
                and field in reference_geometry
                and candidate_geometry[field] == reference_geometry[field]
                for field in geometry_fields
            ),
            "release_action": (
                int(
                    event_counts.get("ssd_exclusive_staging_release", 0) or 0
                )
                > 0
                and int(
                    event_blocks.get("ssd_exclusive_staging_release", 0) or 0
                )
                > 0
            ),
            "write_around_action": (
                int(event_counts.get("ssd_exclusive_write_around", 0) or 0)
                > 0
                and int(event_blocks.get("ssd_exclusive_write_around", 0) or 0)
                > 0
            ),
            "ssd_gpu_key_closure": (
                expected_ssd_load_events == len(measurement_ssd_load_events)
                and bool(ssd_load_keys)
                and ssd_load_keys == promoted_keys
            ),
        }
    )
    return {
        **assessment,
        "passed": all(checks.values()),
        "failures": [name for name, passed in checks.items() if not passed],
        "checks": checks,
        "measurement_ssd_load_event_count": len(measurement_ssd_load_events),
        "ssd_load_completed_key_ids": sorted(ssd_load_keys),
        "ssd_promotion_gpu_load_key_ids": sorted(promoted_keys),
    }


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
        and float(row.get("slo_ttft_s", math.inf)) <= ttft_p95_s
        and float(row.get("slo_e2e_s", math.inf)) <= e2e_p95_s
    ]
    ttft = [
        float(row["slo_ttft_s"])
        for row in request_rows
        if row.get("success") and isinstance(row.get("slo_ttft_s"), (int, float))
    ]
    e2e = [
        float(row["slo_e2e_s"])
        for row in request_rows
        if row.get("success") and isinstance(row.get("slo_e2e_s"), (int, float))
    ]
    goodput = len(eligible) / duration
    p95_ttft = _percentile(ttft, 0.95)
    p95_e2e = _percentile(e2e, 0.95)
    failures = []
    if len(ttft) != len(request_rows) or len(e2e) != len(request_rows):
        failures.append("request_slo_data_missing")
    if int(result["requests"]["failed"]):
        failures.append("request_failure")
    if result.get("physical_prefix_reuse", {}).get("valid") is not True:
        failures.append("physical_prefix_invalid")
    if not _output_qualified(result):
        failures.append("output_qualification")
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


def fixed_point_summary(
    lru: dict,
    chain: dict,
    lru_request_rows: list[dict] | None = None,
    chain_request_rows: list[dict] | None = None,
    *,
    role: str = "adaptability",
    score_phases: tuple[str, ...] | list[str] = (),
) -> dict:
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

    def physical_source_delta(field: str) -> dict:
        baseline = sum(
            int(row.get(field, 0) or 0)
            for row in lru_prefix.get("per_request", ())
        )
        candidate = sum(
            int(row.get(field, 0) or 0)
            for row in chain_prefix.get("per_request", ())
        )
        return value_delta(baseline, candidate)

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

    def value_delta(baseline: float | int | None, candidate: float | int | None) -> dict:
        return {
            "lru": baseline,
            "chain": candidate,
            "delta": (
                candidate - baseline
                if isinstance(baseline, (int, float))
                and isinstance(candidate, (int, float))
                else None
            ),
            "relative": (
                candidate / baseline - 1.0
                if isinstance(baseline, (int, float))
                and isinstance(candidate, (int, float))
                and baseline
                else None
            ),
        }

    def request_performance(result: dict, rows: list[dict] | None) -> dict:
        if rows is not None:
            return summarize_request_performance(result, rows)
        return result.get("request_performance", {})

    lru_performance = request_performance(lru, lru_request_rows)
    chain_performance = request_performance(chain, chain_request_rows)
    lru_hooks = summarize_gpu_apc_hooks(lru)
    chain_hooks = summarize_gpu_apc_hooks(chain)

    outputs_match = chain.get("output_comparison", {}).get("all_match")
    physical_valid = bool(lru_prefix.get("valid")) and bool(chain_prefix.get("valid"))
    lru_reused = lru_prefix.get("continuous_reused_tokens")
    chain_reused = chain_prefix.get("continuous_reused_tokens")
    aggregate_prefix_strictly_improved = (
        isinstance(lru_reused, (int, float))
        and isinstance(chain_reused, (int, float))
        and chain_reused > lru_reused
    )
    selected_phases = tuple(score_phases)
    phase_names = selected_phases or tuple(
        sorted(set(lru_prefix.get("by_phase", {})) | set(chain_prefix.get("by_phase", {})))
    )
    phase_deltas: dict[str, dict] = {}
    phase_non_regression = True
    phase_lru_total = 0
    phase_chain_total = 0
    for phase in phase_names:
        lru_phase = lru_prefix.get("by_phase", {}).get(phase, {})
        chain_phase = chain_prefix.get("by_phase", {}).get(phase, {})
        lru_tokens = lru_phase.get("continuous_reused_tokens")
        chain_tokens = chain_phase.get("continuous_reused_tokens")
        lru_rate = lru_phase.get("continuous_reuse_rate")
        chain_rate = chain_phase.get("continuous_reuse_rate")
        available = all(
            isinstance(value, (int, float))
            for value in (lru_tokens, chain_tokens, lru_rate, chain_rate)
        )
        if available:
            phase_lru_total += int(lru_tokens)
            phase_chain_total += int(chain_tokens)
            preserved = float(chain_rate) >= float(lru_rate) - MAX_REUSE_RATE_REGRESSION
        else:
            preserved = False
        phase_non_regression = phase_non_regression and preserved
        phase_deltas[phase] = {
            "lru": lru_tokens,
            "chain": chain_tokens,
            "delta": chain_tokens - lru_tokens if available else None,
            "reuse_rate_preserved": preserved,
        }
    score_prefix_strictly_improved = (
        phase_chain_total > phase_lru_total
        if selected_phases
        else aggregate_prefix_strictly_improved
    )
    prefix_requirement_met = (
        phase_non_regression
        and (role == "guardrail" or score_prefix_strictly_improved)
    )
    lru_goodput = lru_performance.get("request_goodput")
    chain_goodput = chain_performance.get("request_goodput")
    service_metrics_available = (
        isinstance(lru_goodput, (int, float))
        and isinstance(chain_goodput, (int, float))
        and isinstance(lru_performance.get("passed"), bool)
        and isinstance(chain_performance.get("passed"), bool)
    )
    service_preserved = (
        service_metrics_available
        and (
            chain_goodput >= lru_goodput
            and lru_performance.get("passed") is True
            and chain_performance.get("passed") is True
        )
    )
    slo_complete = bool(lru["requests"].get("slo_observations_complete")) and bool(
        chain["requests"].get("slo_observations_complete")
    )
    performance_non_regression = (
        float(chain["requests"].get("request_throughput", 0))
        >= float(lru["requests"].get("request_throughput", 0))
        and float(chain["requests"].get("total_token_throughput", 0))
        >= float(lru["requests"].get("total_token_throughput", 0))
        and service_preserved
    )
    output_qualified = _output_qualified(lru) and _output_qualified(chain)
    lru_fallback = _fallback_count(lru)
    chain_fallback = _fallback_count(chain)
    fallback_non_regression = chain_fallback <= lru_fallback
    tier_required = (
        "tier_pressure_qualification" in lru
        or "tier_pressure_qualification" in chain
    )
    tier_qualified = not tier_required or (
        lru.get("tier_pressure_qualification", {}).get("valid") is True
        and chain.get("tier_pressure_qualification", {}).get("valid") is True
    )
    role_qualified = role in {"adaptability", "guardrail"}
    passed = (
        int(lru["requests"].get("failed", 0)) == 0
        and int(chain["requests"].get("failed", 0)) == 0
        and physical_valid
        and output_qualified
        and slo_complete
        and prefix_requirement_met
        and phase_non_regression
        and performance_non_regression
        and fallback_non_regression
        and tier_qualified
        and role_qualified
    )
    return {
        "passed": passed,
        "request_throughput": delta("request_throughput"),
        "total_token_throughput": delta("total_token_throughput"),
        "frozen_slo": {
            "ttft_s": FROZEN_TTFT_SLO_S,
            "e2e_s": FROZEN_E2E_SLO_S,
        },
        "request_goodput": value_delta(
            lru_performance.get("request_goodput"),
            chain_performance.get("request_goodput"),
        ),
        "ttft_s": {
            field: value_delta(
                lru_performance.get("ttft_s", {}).get(field),
                chain_performance.get("ttft_s", {}).get(field),
            )
            for field in ("mean", "p95")
        },
        "e2e_s": {
            field: value_delta(
                lru_performance.get("e2e_s", {}).get(field),
                chain_performance.get("e2e_s", {}).get(field),
            )
            for field in ("mean", "p95")
        },
        "dispatch_lag_ms": {
            field: value_delta(
                lru_performance.get("dispatch_lag_ms", {}).get(field),
                chain_performance.get("dispatch_lag_ms", {}).get(field),
            )
            for field in ("p95", "p99")
        },
        "gpu_apc_hooks": {
            event: {
                "count": value_delta(
                    lru_hooks[event]["count"], chain_hooks[event]["count"]
                ),
                "blocks": value_delta(
                    lru_hooks[event]["blocks"], chain_hooks[event]["blocks"]
                ),
                "latency_us": {
                    "lru": lru_hooks[event]["latency_us"],
                    "chain": chain_hooks[event]["latency_us"],
                },
                "funnel": {
                    "lru": lru_hooks[event]["funnel"],
                    "chain": chain_hooks[event]["funnel"],
                },
            }
            for event in GPU_APC_HOOK_EVENTS
        },
        "physical_prefix_valid": physical_valid,
        "slo_observations_complete": slo_complete,
        "role": role,
        "score_phases": list(selected_phases),
        "role_qualified": role_qualified,
        "prefix_strictly_improved": score_prefix_strictly_improved,
        "prefix_requirement_met": prefix_requirement_met,
        "phase_non_regression": phase_non_regression,
        "performance_non_regression": performance_non_regression,
        "continuous_reused_tokens": physical_delta("continuous_reused_tokens"),
        "continuous_reuse_rate": physical_delta("continuous_reuse_rate"),
        "gpu_local_prefix_tokens": physical_source_delta(
            "gpu_local_prefix_tokens"
        ),
        "external_prefix_tokens": physical_source_delta("external_tokens"),
        "continuous_reused_tokens_by_phase": phase_deltas,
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
        "cross_run_text_diagnostic_only": True,
        "output_qualified": output_qualified,
        "fallback": value_delta(lru_fallback, chain_fallback),
        "fallback_non_regression": fallback_non_regression,
        "tier_qualified": tier_qualified,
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

    def confirmed_factor(
        candidate_result: BoundaryResult | None,
        baseline_result: BoundaryResult | None,
    ):
        if (
            candidate_result is None
            or baseline_result is None
            or not candidate_result.confirmed
            or not baseline_result.confirmed
            or candidate_result.max_passing is None
            or not baseline_result.max_passing
        ):
            return None
        return candidate_result.max_passing / baseline_result.max_passing

    return {
        "schema_version": "saver.competition-scorecard.v2",
        "fixed_point": fixed_point,
        "capacity": {mode: result.to_dict() for mode, result in capacity.items()},
        "throughput": {mode: result.to_dict() for mode, result in throughput.items()},
        "effective_context_extension_factor": confirmed_factor(
            chain_capacity, lru_capacity
        ),
        "sustainable_rps_factor": confirmed_factor(chain_rate, lru_rate),
    }


__all__ = [
    "BoundaryResult",
    "CAPACITY_MINIMUM_CHAIN_TOKEN_THROUGHPUT_RATIO",
    "CAPACITY_MINIMUM_GOODPUT_RATIO",
    "CAPACITY_MINIMUM_PHYSICAL_REUSE_RATE",
    "FROZEN_E2E_SLO_S",
    "FROZEN_TTFT_SLO_S",
    "GPU_APC_HOOK_EVENTS",
    "ProbeRecord",
    "assess_capacity_candidate",
    "assess_exclusive_staging_candidate",
    "build_competition_scorecard",
    "evaluate_capacity_point",
    "evaluate_slo",
    "fixed_point_summary",
    "search_integer_boundary",
    "search_sustainable_rate",
    "summarize_gpu_apc_hooks",
    "summarize_request_performance",
]
