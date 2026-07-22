"""Search and aggregation primitives for the four competition metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
from typing import Any, Callable, Generic, TypeVar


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


def _scorecard_metric(
    value: Any,
    *,
    unit: str,
    source: str,
    valid: bool,
    unavailable_reason: str = "",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    valid = bool(valid and value is not None)
    return {
        "value": value if valid else None,
        "unit": unit,
        "source": source,
        "valid": valid,
        "unavailable_reason": "" if valid else (unavailable_reason or "evidence unavailable"),
        **({"details": details} if details is not None else {}),
    }


def _boundary_points_for_mode(report: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    throughput = report.get("throughput", {})
    summary = throughput.get("modes", {}).get(mode, {})
    rate = summary.get("max_sustainable_rps")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return []
    return [
        point
        for point in throughput.get("points", {}).get(mode, [])
        if point.get("passed") is True
        and isinstance(point.get("offered_rps"), (int, float))
        and abs(float(point["offered_rps"]) - float(rate)) < 1e-6
    ]


def _median_numeric(values: list[Any]) -> float | None:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return statistics.median(numeric) if numeric else None


_PHYSICAL_HIT_SOURCES = {
    "saver-offload": {
        "saver_run_scoped_external_hit_tokens",
        "saver_external_hit_tokens",
    },
    "lmcache-cpu": {
        "lmcache_run_scoped_physical_hit_tokens",
        "lmcache_physical_retrieved_tokens",
    },
    "apc": {
        "vllm_detailed_cached_tokens_array",
        "api_cached_tokens",
    },
    "native": {
        "vllm_detailed_cached_tokens_array_native_no_apc",
        "api_cached_tokens",
    },
}


def _physical_hit_source_allowed(mode: str, source: Any) -> bool:
    return isinstance(source, str) and source in _PHYSICAL_HIT_SOURCES.get(mode, set())


def _kv_hit_metric(
    report: dict[str, Any], mode: str, points: list[dict[str, Any]]
) -> dict[str, Any]:
    if points:
        aggregates = [
            point.get("trace", {}).get("reuse_ledger", {}).get("aggregate", {})
            for point in points
        ]
        all_valid = bool(aggregates) and all(
            aggregate.get("physical_hit_tokens_valid") is True
            and aggregate.get("denominator_compatible") is True
            for aggregate in aggregates
        )
        rates = [aggregate.get("physical_hit_rate") for aggregate in aggregates]
        tokens = [aggregate.get("physical_hit_tokens") for aggregate in aggregates]
        denominators = [aggregate.get("eligible_tokens") for aggregate in aggregates]
        sources = {aggregate.get("physical_hit_source") for aggregate in aggregates}
        denominator_consistent = len(set(denominators)) == 1
        source_consistent = len(sources) == 1 and None not in sources
        source_allowed = bool(
            source_consistent
            and _physical_hit_source_allowed(mode, next(iter(sources)))
        )
        value = _median_numeric(rates) if all_valid else None
        return _scorecard_metric(
            value,
            unit="fraction",
            source=f"throughput.confirmed_boundary.{mode}.reuse_ledger",
            valid=(
                all_valid
                and denominator_consistent
                and source_consistent
                and source_allowed
            ),
            unavailable_reason=(
                "confirmed throughput boundary lacks a compatible physical-token "
                "counter and eligible-token denominator"
            ),
            details={
                "physical_hit_tokens_median": _median_numeric(tokens),
                "eligible_tokens": denominators[0] if denominator_consistent and denominators else None,
                "physical_hit_source": next(iter(sources)) if source_consistent else None,
                "confirmed_point_count": len(points),
                "per_request_physical_attribution_available": all(
                    aggregate.get("per_request_physical_attribution_available") is True
                    for aggregate in aggregates
                ),
            },
        )

    gate = report.get("gates", {}).get(mode, {}).get("kv_cache_hit", {})
    tokens = gate.get("tokens")
    eligible = gate.get("eligible_tokens")
    supplied_rate = gate.get("rate")
    compatible = bool(
        gate.get("valid") is True
        and isinstance(tokens, (int, float))
        and not isinstance(tokens, bool)
        and isinstance(eligible, (int, float))
        and not isinstance(eligible, bool)
        and eligible > 0
        and 0 <= tokens <= eligible
        and gate.get("verified") is True
        and _physical_hit_source_allowed(mode, gate.get("source"))
    )
    computed = float(tokens) / float(eligible) if compatible else None
    rate_consistent = bool(
        computed is not None
        and isinstance(supplied_rate, (int, float))
        and not isinstance(supplied_rate, bool)
        and abs(float(supplied_rate) - computed) <= 1e-9
    )
    return _scorecard_metric(
        computed,
        unit="fraction",
        source=f"gates.{mode}.kv_cache_hit",
        valid=compatible and rate_consistent,
        unavailable_reason=(
            "no same-trace boundary ledger is available and the qualification gate "
            "does not contain a self-consistent physical-token ratio"
        ),
        details={
            "physical_hit_tokens": tokens if compatible else None,
            "eligible_tokens": eligible if compatible else None,
            "physical_hit_source": gate.get("source"),
            "evidence_scope": "mode qualification gate; not a cross-mode performance point",
        },
    )


_MIGRATION_EVENTS = {
    "gpu_to_cpu": "gpu_to_cpu_complete",
    "cpu_to_ssd": "ssd_store_complete",
    "ssd_to_cpu": "ssd_load_complete",
    "cpu_to_gpu": "cpu_to_gpu_complete",
}


def _migration_latency_metrics(
    report: dict[str, Any], mode: str, points: list[dict[str, Any]]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for stage, event in _MIGRATION_EVENTS.items():
        distributions = [
            point.get("saver", {}).get("tier_latency_us", {}).get(event, {})
            for point in points
        ]
        distributions = [item for item in distributions if isinstance(item, dict)]
        means = [item.get("mean") for item in distributions]
        counts = [item.get("count") for item in distributions]
        value = _median_numeric(means)
        source = f"throughput.confirmed_boundary.{mode}.saver.tier_latency_us.{event}"
        if value is None and not points:
            gate_latency = report.get("gates", {}).get(mode, {}).get(
                "access_latency", {}
            )
            distribution = gate_latency.get("tier_latency_us", {}).get(event, {})
            if isinstance(distribution, dict):
                value = _median_numeric([distribution.get("mean")])
                distributions = [distribution]
                counts = [distribution.get("count")]
                source = f"gates.{mode}.access_latency.tier_latency_us.{event}"
            if mode == "lmcache-cpu" and stage == "cpu_to_gpu":
                lmcache_value = gate_latency.get(
                    "lmcache_retrieve_to_gpu_mean_latency_us"
                )
                if isinstance(lmcache_value, (int, float)):
                    value = float(lmcache_value)
                    source = (
                        f"gates.{mode}.access_latency."
                        "lmcache_retrieve_to_gpu_mean_latency_us"
                    )
        result[stage] = _scorecard_metric(
            value,
            unit="us/successful_task",
            source=source,
            valid=value is not None,
            unavailable_reason=(
                f"{mode} exposes no successful {stage} migration latency samples"
            ),
            details={
                "sample_count": (
                    int(
                        sum(
                            float(count)
                            for count in counts
                            if isinstance(count, (int, float))
                            and not isinstance(count, bool)
                        )
                    )
                    if value is not None
                    else None
                ),
                "confirmed_point_count": len(points),
                "distributions": distributions,
            },
        )
    return result


def _access_latency_metric(
    report: dict[str, Any], mode: str, points: list[dict[str, Any]]
) -> dict[str, Any]:
    ttft_summaries = [point.get("trace", {}).get("latency", {}).get("ttft_ms", {}) for point in points]
    e2e_summaries = [point.get("trace", {}).get("latency", {}).get("e2e_ms", {}) for point in points]
    ttft_mean = _median_numeric([summary.get("mean") for summary in ttft_summaries])
    e2e_mean = _median_numeric([summary.get("mean") for summary in e2e_summaries])
    source = f"throughput.confirmed_boundary.{mode}.trace.latency"
    evidence_scope = "same-trace confirmed throughput boundary"
    if not points:
        gate = report.get("gates", {}).get(mode, {}).get("access_latency", {})
        ttft_mean = _median_numeric([gate.get("recovery_ttft_ms")])
        e2e_mean = _median_numeric([gate.get("recovery_e2e_ms")])
        ttft_summaries = [
            {
                "count": None,
                "mean": ttft_mean,
                "p50": None,
                "p95": None,
                "p99": None,
            }
        ]
        e2e_summaries = [
            {
                "count": None,
                "mean": e2e_mean,
                "p50": None,
                "p95": None,
                "p99": None,
            }
        ]
        source = f"gates.{mode}.access_latency.recovery_ttft_ms"
        evidence_scope = "mode qualification gate; not a cross-mode performance point"
    valid = ttft_mean is not None and e2e_mean is not None
    return _scorecard_metric(
        ttft_mean,
        unit="ms/request",
        source=source,
        valid=valid,
        unavailable_reason="no measured TTFT/E2E latency evidence is available",
        details={
            "definition": "mean user-visible TTFT; E2E and migration stages are retained alongside it",
            "evidence_scope": evidence_scope,
            "ttft_ms": {
                "mean": ttft_mean,
                "confirmed_point_summaries": ttft_summaries,
            },
            "e2e_ms": {
                "mean": e2e_mean,
                "confirmed_point_summaries": e2e_summaries,
            },
            "migration_latency": _migration_latency_metrics(report, mode, points),
        },
    )


def _context_extension_metric(
    report: dict[str, Any], mode: str, baseline_mode: str
) -> dict[str, Any]:
    effective = report.get("effective_context", {})
    summary = effective.get("modes", {}).get(mode)
    if not isinstance(summary, dict):
        reason = effective.get("unavailable", {}).get(
            mode, "no confirmed effective-context boundary is available"
        )
        return _scorecard_metric(
            None,
            unit="x",
            source=f"effective_context.modes.{mode}",
            valid=False,
            unavailable_reason=str(reason),
            details={"baseline_mode": baseline_mode},
        )
    tokens = summary.get("effective_context_tokens")
    factor = summary.get("context_extension_factor")
    valid = bool(
        summary.get("boundary_censored") is False
        and isinstance(tokens, (int, float))
        and tokens > 0
        and isinstance(factor, (int, float))
        and factor > 0
    )
    return _scorecard_metric(
        float(factor) if valid else None,
        unit="x",
        source=f"effective_context.modes.{mode}.context_extension_factor",
        valid=valid,
        unavailable_reason=(
            "capacity boundary is missing, unconfirmed, or right-censored"
        ),
        details={
            "baseline_mode": baseline_mode,
            "effective_context_tokens": tokens if valid else None,
            "effective_context_tokens_lower_bound": summary.get(
                "effective_context_tokens_lower_bound"
            ),
            "boundary_censored": summary.get("boundary_censored"),
            "semantic_scope": summary.get("semantic_scope"),
        },
    )


def _throughput_improvement_metric(
    report: dict[str, Any], mode: str, baseline_mode: str
) -> dict[str, Any]:
    summaries = report.get("throughput", {}).get("modes", {})
    summary = summaries.get(mode, {})
    baseline = summaries.get(baseline_mode, {})
    value = summary.get("request_goodput_rps")
    baseline_value = baseline.get("request_goodput_rps")
    evidence_valid = bool(
        summary.get("evidence_valid") is True
        and baseline.get("evidence_valid") is True
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isinstance(baseline_value, (int, float))
        and not isinstance(baseline_value, bool)
        and baseline_value > 0
    )
    improvement = relative_improvement(
        float(value) if evidence_valid else None,
        float(baseline_value) if evidence_valid else None,
    )
    return _scorecard_metric(
        improvement * 100.0 if improvement is not None else None,
        unit="percent",
        source=(
            f"throughput.modes.{mode}.request_goodput_rps_vs_"
            f"{baseline_mode}.request_goodput_rps"
        ),
        valid=evidence_valid and improvement is not None,
        unavailable_reason=(
            "candidate and explicit baseline do not both have valid confirmed "
            "request-goodput boundaries"
        ),
        details={
            "baseline_mode": baseline_mode,
            "request_goodput_rps": value if evidence_valid else None,
            "baseline_request_goodput_rps": (
                baseline_value if evidence_valid else None
            ),
            "max_sustainable_rps": summary.get("max_sustainable_rps"),
        },
    )


def _overhead_metric(
    report: dict[str, Any], mode: str, points: list[dict[str, Any]]
) -> dict[str, Any]:
    definitions = {
        "cpu_core_seconds_per_request": (
            "system_overhead",
            "cpu_core_seconds_per_request",
            "core_s/request",
        ),
        "cpu_quota_utilization": (
            "resource",
            "cpu_pct_normalized",
            "percent_of_quota",
        ),
        "extra_cpu_memory": ("resource", "cpu_rss_delta_mb", "MiB"),
        "extra_gpu_memory": ("resource", "gpu_mem_delta_mb", "MiB"),
        "process_read_bytes_per_request": (
            "system_overhead",
            "process_read_bytes_per_request",
            "bytes/request",
        ),
        "process_write_bytes_per_request": (
            "system_overhead",
            "process_write_bytes_per_request",
            "bytes/request",
        ),
        "physical_movement_bytes_per_request": (
            "system_overhead",
            "physical_movement_bytes_per_request",
            "bytes/request",
        ),
        "sampler_duty_fraction": ("resource", "sampler_duty_fraction", "fraction"),
        "server_startup": ("resource", "startup_s", "s"),
    }
    metrics: dict[str, Any] = {}
    resource_points_valid = bool(points) and all(
        point.get("resource", {}).get("valid") is True for point in points
    )
    for name, (section, field, unit) in definitions.items():
        value = _median_numeric(
            [point.get(section, {}).get(field) for point in points]
        )
        requires_resource = section == "resource" or field in {
            "cpu_core_seconds_per_request",
            "process_read_bytes_per_request",
            "process_write_bytes_per_request",
        }
        valid = value is not None and (resource_points_valid or not requires_resource)
        metrics[name] = _scorecard_metric(
            value,
            unit=unit,
            source=f"throughput.confirmed_boundary.{mode}.{section}.{field}",
            valid=valid,
            unavailable_reason=(
                "confirmed boundary lacks valid process-tree resource attribution"
                if requires_resource
                else f"{mode} does not expose this movement metric"
            ),
        )
    core_names = ("cpu_core_seconds_per_request", "extra_cpu_memory", "extra_gpu_memory")
    valid = all(metrics[name]["valid"] for name in core_names)
    values = {name: metric["value"] for name, metric in metrics.items()}
    return _scorecard_metric(
        values,
        unit="mixed; see metrics",
        source=f"throughput.confirmed_boundary.{mode}",
        valid=valid,
        unavailable_reason="no valid confirmed-boundary system-overhead evidence",
        details={"metrics": metrics, "confirmed_point_count": len(points)},
    )


def build_competition_scorecard(
    report: dict[str, Any],
    *,
    modes: list[str],
    throughput_baseline: str,
    capacity_baseline: str,
) -> dict[str, Any]:
    """Materialize direct, source-labelled competition metrics for every baseline."""
    canonical_modes = ["saver-offload", "lmcache-cpu", "apc", "native"]
    ordered_modes = list(dict.fromkeys([*canonical_modes, *modes]))
    scorecard_modes: dict[str, Any] = {}
    for mode in ordered_modes:
        points = _boundary_points_for_mode(report, mode)
        scorecard_modes[mode] = {
            "kv_cache_hit_rate": _kv_hit_metric(report, mode, points),
            "average_access_latency": _access_latency_metric(report, mode, points),
            "effective_context_extension_factor": _context_extension_metric(
                report, mode, capacity_baseline
            ),
            "throughput_improvement": _throughput_improvement_metric(
                report, mode, throughput_baseline
            ),
            "system_overhead": _overhead_metric(report, mode, points),
        }
    return {
        "schema_version": "saver.competition-scorecard.v1",
        "throughput_baseline": throughput_baseline,
        "effective_context_baseline": capacity_baseline,
        "mode_order": ordered_modes,
        "modes": scorecard_modes,
        "interpretation": (
            "No composite score is computed. Compare absolute values, evidence scope, "
            "SLO validity, and resource costs together."
        ),
    }
